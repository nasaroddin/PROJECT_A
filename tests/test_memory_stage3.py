import asyncio
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi.testclient import TestClient

import src.app.memory.database as db_mod
from src.app.main import app
from src.app.memory.memory_service import memory_service
from src.app.services.llm_service import llm_service


def _fake_http_response(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = json.dumps(payload)
    resp.raise_for_status = MagicMock()
    return resp


class _FakeStreamResponse:
    def __init__(self, lines: list[str], status_code: int = 200):
        self._lines = lines
        self.status_code = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self):
        return b""


class TestStage3Integration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self._tmpdir.name) / "stage3_test.db"
        shutil.copy2(db_mod.DB_PATH, self.temp_db)

        self._orig_db_path = db_mod.DB_PATH
        self._orig_svc_path = memory_service.db_path
        orig_conn = sqlite3.connect(str(self._orig_db_path))
        self.baseline_msgs = orig_conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        cols = {r[1] for r in orig_conn.execute("PRAGMA table_info(conversations)").fetchall()}
        if "session_id" in cols:
            self.baseline_legacy_msgs = orig_conn.execute(
                "SELECT COUNT(*) FROM conversations WHERE session_id = 'legacy-session'"
            ).fetchone()[0]
        else:
            self.baseline_legacy_msgs = self.baseline_msgs
        self.baseline_uv = orig_conn.execute("PRAGMA user_version").fetchone()[0]
        self.baseline_facts = orig_conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0]
        orig_conn.close()
        db_mod.DB_PATH = self.temp_db
        memory_service.db_path = self.temp_db

    def tearDown(self) -> None:
        db_mod.DB_PATH = self._orig_db_path
        memory_service.db_path = self._orig_svc_path
        self._tmpdir.cleanup()

    def test_legacy_79_messages_preserved_and_isolated_from_new_sessions(self) -> None:
        with TestClient(app) as client:
            sessions_res = client.get("/memory/sessions")
            self.assertEqual(sessions_res.status_code, 200)
            sessions = sessions_res.json()["sessions"]
            legacy = next((s for s in sessions if s["id"] == "legacy-session"), None)
            self.assertIsNotNone(legacy)
            self.assertGreaterEqual(legacy["message_count"], 79)
            self.assertEqual(legacy["message_count"], self.baseline_legacy_msgs)

            hist_res = client.get("/memory/history?session_id=legacy-session&limit=500")
            self.assertEqual(hist_res.status_code, 200)
            self.assertEqual(len(hist_res.json()["messages"]), self.baseline_legacy_msgs)

            new_sess = client.post("/memory/session", json={"title": "Fresh Thread"})
            self.assertEqual(new_sess.status_code, 200)
            sid = new_sess.json()["session"]["id"]
            self.assertTrue(sid.startswith("chat-"))

            new_hist = client.get(f"/memory/history?session_id={sid}")
            self.assertEqual(new_hist.status_code, 200)
            self.assertEqual(new_hist.json()["messages"], [])

    def test_rest_and_ws_session_isolation(self) -> None:
        captured_payloads = []

        async def fake_post(self_client, url, json=None, headers=None, **kwargs):
            captured_payloads.append((url, json))
            if "generateContent" in url and json and "memory curation module" not in str(json.get("systemInstruction", "")).lower():
                return _fake_http_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "Acknowledged, Nasaroddin."}]}}]},
                )
            return _fake_http_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": '{"operations": []}'}]}}]},
            )

        def fake_stream(self_client, method, url, json=None, params=None, headers=None, **kwargs):
            captured_payloads.append((url, json))
            sse_lines = [
                'data: {"candidates":[{"content":{"parts":[{"text":"Stream "}]}}]}',
                'data: {"candidates":[{"content":{"parts":[{"text":"reply."}]}}]}',
            ]
            return _FakeStreamResponse(sse_lines)

        with patch.object(httpx.AsyncClient, "post", new=fake_post), patch.object(
            httpx.AsyncClient, "stream", new=fake_stream
        ):
            with TestClient(app) as client:
                s1 = client.post("/memory/session").json()["session"]["id"]
                s2 = client.post("/memory/session").json()["session"]["id"]

                r1 = client.post("/chat", json={"prompt": "Secret code apple in session 1", "session_id": s1})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["session_id"], s1)

                r2 = client.post("/chat", json={"prompt": "Hello in session 2", "session_id": s2})
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["session_id"], s2)

                # Verify session 2 payload never received session 1 text
                s2_chat_payload = [p for u, p in captured_payloads if "generateContent" in u and "Hello in session 2" in str(p)][-1]
                self.assertNotIn("Secret code apple", str(s2_chat_payload))

                # WebSocket isolation
                with client.websocket_connect("/ws/chat") as ws:
                    hello = ws.receive_json()
                    self.assertEqual(hello["type"], "connected")
                    ws.send_json({"type": "chat", "prompt": "WS prompt in s2", "session_id": s2})
                    while True:
                        ev = ws.receive_json()
                        if ev["type"] == "complete":
                            self.assertEqual(ev["session_id"], s2)
                            break

                s1_hist = client.get(f"/memory/history?session_id={s1}").json()["messages"]
                s2_hist = client.get(f"/memory/history?session_id={s2}").json()["messages"]
                self.assertEqual(len(s1_hist), 2)
                self.assertEqual(len(s2_hist), 4)
                self.assertNotIn("WS prompt in s2", str(s1_hist))

    def test_relevant_memory_injection_and_limit_in_payload(self) -> None:
        db_mod.init_db(self.temp_db)
        memory_service.upsert_fact("user_name", "Nasaroddin", importance=5, category="fact")
        memory_service.upsert_fact("sqlite_storage", "Uses SQLite WAL mode for FastAPI memory", importance=3, category="project")
        for i in range(13):
            memory_service.upsert_fact(f"unrelated_hobby_{i}", f"Random trivia number {i} about gardening", importance=1, category="general")

        payload = llm_service._build_chat_payload("How should I tune SQLite in FastAPI?", session_id="s-rel")
        sys_text = payload["systemInstruction"]["parts"][0]["text"]

        self.assertIn("sqlite_storage", sys_text)
        self.assertIn("user_name", sys_text)
        # Ensure all 15 memories were NOT injected (limit is 10)
        injected_lines = [ln for ln in sys_text.splitlines() if ln.startswith("- [")]
        self.assertLessEqual(len(injected_lines), 10)

    def test_automatic_extraction_conflicts_privacy_and_failure_isolation(self) -> None:
        db_mod.init_db(self.temp_db)
        memory_service.upsert_fact("editor", "Atom", importance=3, category="preference")

        extraction_json = {
            "operations": [
                {
                    "action": "upsert",
                    "key": "editor",
                    "value": "VS Code",
                    "category": "preference",
                    "importance": 4,
                },
                {
                    "action": "upsert",
                    "key": "goal_alfred",
                    "value": "Build autonomous assistant Alfred",
                    "category": "goal",
                    "importance": 5,
                },
                {
                    "action": "upsert",
                    "key": "leaked_secret",
                    "value": "AIzaSyD1234567890ABCDEFGHIJKLMNOPQRSTU",
                    "category": "fact",
                    "importance": 5,
                },
            ]
        }

        async def mock_extract_post(self_client, url, json=None, headers=None, **kwargs):
            return _fake_http_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps(extraction_json)}]}}]},
            )

        with patch.object(httpx.AsyncClient, "post", new=mock_extract_post):
            summary = asyncio.run(llm_service.extract_memories("I switched to VS Code.", "Noted, Nasaroddin."))

        self.assertEqual(summary["upserted"], 2)
        self.assertEqual(summary["blocked"], 1)
        facts = memory_service.recall_facts()
        self.assertEqual(facts["editor"], "VS Code")
        self.assertEqual(facts["goal_alfred"], "Build autonomous assistant Alfred")
        self.assertNotIn("leaked_secret", facts)

        # Verify extraction failure never breaks chat
        async def chat_ok_extract_fail(self_client, url, json=None, headers=None, **kwargs):
            if json and "memory curation module" in str(json.get("systemInstruction", "")):
                raise httpx.ReadTimeout("extraction timed out")
            return _fake_http_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Chat still succeeds."}]}}]},
            )

        with patch.object(httpx.AsyncClient, "post", new=chat_ok_extract_fail):
            with TestClient(app) as client:
                res = client.post("/chat", json={"prompt": "Hello Alfred", "session_id": "s-fail-safe"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["response"], "Chat still succeeds.")

    def test_rest_memory_crud_conflict_409_and_purge_confirmation(self) -> None:
        with TestClient(app) as client:
            # Privacy Guard HTTP 400
            bad = client.post("/memory/fact", json={"key": "api_key", "value": "AIzaSyD1234567890ABCDEFGHIJKLMNOPQRSTU"})
            self.assertEqual(bad.status_code, 400)

            # Create two facts & test PATCH 409 conflict
            f1 = client.post("/memory/fact", json={"key": "city", "value": "Mumbai", "category": "fact", "importance": 3})
            f2 = client.post("/memory/fact", json={"key": "home_town", "value": "Pune", "category": "fact", "importance": 3})
            self.assertEqual(f1.status_code, 200)
            self.assertEqual(f2.status_code, 200)
            id2 = f2.json()["fact"]["id"]

            conflict = client.patch(f"/memory/{id2}", json={"key": "city"})
            self.assertEqual(conflict.status_code, 409)

            updated = client.patch(f"/memory/{id2}", json={"value": "Pune, India", "importance": 4})
            self.assertEqual(updated.status_code, 200)
            self.assertEqual(updated.json()["fact"]["value"], "Pune, India")

            listed = client.get("/memory/list?category=fact&q=India")
            self.assertEqual(listed.status_code, 200)
            self.assertEqual(len(listed.json()["facts"]), 1)

            deleted = client.delete(f"/memory/{id2}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(client.delete(f"/memory/{id2}").status_code, 404)

            # Purge confirmation required
            no_confirm = client.post("/memory/purge")
            self.assertEqual(no_confirm.status_code, 400)
            self.assertGreater(client.get("/memory/stats").json()["messages"], 0)

            yes_confirm = client.post("/memory/purge?confirm=true")
            self.assertEqual(yes_confirm.status_code, 200)
            stats_after = client.get("/memory/stats").json()
            self.assertEqual(stats_after["messages"], 0)
            self.assertEqual(stats_after["facts"], 0)

    def test_original_database_remains_untouched(self) -> None:
        orig = sqlite3.connect(str(self._orig_db_path))
        uv = orig.execute("PRAGMA user_version").fetchone()[0]
        msgs = orig.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        facts = orig.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0]
        orig.close()
        self.assertEqual(uv, self.baseline_uv)
        self.assertEqual(msgs, self.baseline_msgs)
        self.assertEqual(facts, self.baseline_facts)


if __name__ == "__main__":
    unittest.main()
