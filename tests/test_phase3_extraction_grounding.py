import asyncio
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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


class TestPhase3ExtractionAndGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self._tmpdir.name) / "phase3_test.db"
        self._orig_db_path = db_mod.DB_PATH
        self._orig_svc_path = memory_service.db_path
        db_mod.DB_PATH = self.temp_db
        memory_service.db_path = self.temp_db
        db_mod.init_db(self.temp_db)
        llm_service._pending_user_provenance.clear()

    def tearDown(self) -> None:
        llm_service._pending_user_provenance.clear()
        db_mod.DB_PATH = self._orig_db_path
        memory_service.db_path = self._orig_svc_path
        self._tmpdir.cleanup()

    def _mock_extract_response(self, operations: list[dict]):
        async def _post(self_client, url, json=None, headers=None, **kwargs):
            return _fake_http_response(
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": __import__("json").dumps({"operations": operations})}]}}
                    ]
                },
            )

        return _post

    def test_1_and_6_real_user_message_exact_quote_creates_verified_memory(self) -> None:
        user_msg = memory_service.add_message("user", "My main laptop has 8 GB RAM and Windows 11.", session_id="s-p3-1")
        memory_service.add_message("model", "Noted, Nasaroddin.", session_id="s-p3-1")

        ops = [
            {
                "action": "upsert",
                "key": "laptop_ram",
                "value": "8 GB RAM",
                "category": "fact",
                "memory_type": "explicit_user_fact",
                "speaker": "USER",
                "evidence_quote": "My main laptop has 8 GB RAM",
                "change_type": "new",
                "confidence": 0.94,
                "importance": 4,
            }
        ]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(ops)):
            summary = asyncio.run(
                llm_service.extract_memories(
                    "My main laptop has 8 GB RAM and Windows 11.",
                    "Noted, Nasaroddin.",
                    session_id="s-p3-1",
                    user_message=user_msg,
                )
            )

        self.assertEqual(summary["upserted"], 1)
        items = memory_service.list_memory_items(query="8 GB RAM")
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["verification_status"], "verified_conversation")
        self.assertEqual(item["primary_message_id"], user_msg["message_id"])
        self.assertEqual(item["primary_session_id"], "s-p3-1")
        self.assertEqual(item["evidence_timestamp"], user_msg["timestamp"])
        self.assertEqual(item["confidence"], 0.94)
        ev = memory_service.get_memory_evidence(item["id"])
        self.assertEqual(len(ev["evidence"]), 1)
        self.assertEqual(ev["evidence"][0]["speaker"], "USER")

    def test_2_assistant_message_or_speaker_cannot_become_user_memory(self) -> None:
        u_msg = memory_service.add_message("user", "Tell me a story.", session_id="s-p3-asst")
        a_msg = memory_service.add_message("model", "I imagined you drinking Earl Grey tea in the Batcave.", session_id="s-p3-asst")

        # Assistant speaker tagged -> rejected
        ops_speaker = [
            {
                "action": "upsert",
                "key": "tea_pref",
                "value": "Drinks Earl Grey tea",
                "category": "preference",
                "memory_type": "user_preference",
                "speaker": "ASSISTANT",
                "evidence_quote": "drinking Earl Grey tea",
                "confidence": 0.99,
            },
            {
                "action": "upsert",
                "key": "batcave_loc",
                "value": "Batcave",
                "category": "fact",
                "memory_type": "assistant_statement",
                "speaker": "USER",
                "evidence_quote": "Batcave",
            },
        ]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(ops_speaker)):
            s1 = asyncio.run(
                llm_service.extract_memories(
                    "Tell me a story.",
                    "I imagined you drinking Earl Grey tea in the Batcave.",
                    session_id="s-p3-asst",
                    user_message=u_msg,
                )
            )
        self.assertEqual(s1["upserted"], 0)
        self.assertEqual(s1["rejected"], 2)

        # Assistant message_id passed directly -> rejected by deterministic gate
        ops_valid_looking = [
            {
                "action": "upsert",
                "key": "tea_pref",
                "value": "Earl Grey tea",
                "category": "preference",
                "memory_type": "user_preference",
                "speaker": "USER",
                "evidence_quote": "drinking Earl Grey tea",
                "confidence": 1.0,
            }
        ]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(ops_valid_looking)):
            s2 = asyncio.run(
                llm_service.extract_memories(
                    "I imagined you drinking Earl Grey tea in the Batcave.",
                    "Okay",
                    session_id="s-p3-asst",
                    user_message=a_msg,
                )
            )
        self.assertEqual(s2["upserted"], 0)
        self.assertEqual(s2["rejected"], 1)
        self.assertEqual(memory_service.list_memory_items(), [])

    def test_3_and_4_invalid_message_id_session_or_timestamp_rejected(self) -> None:
        u_msg = memory_service.add_message("user", "I prefer Python and FastAPI.", session_id="s-p3-inv")
        ops = [
            {
                "action": "upsert",
                "key": "framework",
                "value": "FastAPI",
                "category": "preference",
                "memory_type": "user_preference",
                "speaker": "USER",
                "evidence_quote": "I prefer Python and FastAPI",
                "confidence": 0.99,
            }
        ]

        bad_provenances = [
            {"message_id": 999999, "session_id": "s-p3-inv", "role": "user", "timestamp": u_msg["timestamp"]},
            {"message_id": u_msg["message_id"], "session_id": "wrong-session", "role": "user", "timestamp": u_msg["timestamp"]},
            {"message_id": u_msg["message_id"], "session_id": "s-p3-inv", "role": "user", "timestamp": "1999-01-01 00:00:00"},
        ]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(ops)):
            for bad_prov in bad_provenances:
                res = asyncio.run(
                    llm_service.extract_memories(
                        "I prefer Python and FastAPI.",
                        "Understood.",
                        session_id="s-p3-inv",
                        user_message=bad_prov,
                    )
                )
                self.assertEqual(res["upserted"], 0)
                self.assertEqual(res["rejected"], 1)

        self.assertEqual(memory_service.list_memory_items(), [])

    def test_5_and_7_hallucinated_quote_rejected_and_paraphrase_stays_unverified(self) -> None:
        u_msg = memory_service.add_message("user", "I use VS Code on Windows 11.", session_id="s-p3-q")

        # Quote and value fabricated (not in USER message at all) -> rejected, NOT stored
        hallucinated = [
            {
                "action": "upsert",
                "key": "spaceship",
                "value": "Owns a purple spaceship",
                "category": "fact",
                "memory_type": "explicit_user_fact",
                "speaker": "USER",
                "evidence_quote": "I own a purple spaceship",
                "confidence": 0.99,
            }
        ]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(hallucinated)):
            r1 = asyncio.run(
                llm_service.extract_memories(
                    "I use VS Code on Windows 11.",
                    "Great.",
                    session_id="s-p3-q",
                    user_message=u_msg,
                )
            )
        self.assertEqual(r1["upserted"], 0)
        self.assertEqual(r1["rejected"], 1)

        # Paraphrase quote (fails exact substring while tokens align) -> remains unverified_paraphrase, NEVER verified
        paraphrase = [
            {
                "action": "upsert",
                "key": "dev_env",
                "value": "VS Code on Windows 11",
                "category": "preference",
                "memory_type": "user_preference",
                "speaker": "USER",
                "evidence_quote": "User develops inside VS Code running on Windows 11",
                "confidence": 0.95,
            }
        ]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(paraphrase)):
            r2 = asyncio.run(
                llm_service.extract_memories(
                    "I use VS Code on Windows 11.",
                    "Great.",
                    session_id="s-p3-q",
                    user_message=u_msg,
                )
            )
        self.assertEqual(r2["upserted"], 1)
        stored = memory_service.list_memory_items(query="VS Code")[0]
        self.assertEqual(stored["verification_status"], "unverified_paraphrase")
        self.assertIsNone(stored["evidence_quote"])
        self.assertEqual(stored["evidence_count"], 0)

    def test_8_9_10_corroboration_correction_and_conflict_preservation(self) -> None:
        m1 = memory_service.add_message("user", "My laptop has 8 GB RAM.", session_id="s-evolve")
        m2 = memory_service.add_message("user", "As I mentioned, my laptop has 8 GB RAM.", session_id="s-evolve")
        m3 = memory_service.add_message("user", "Actually I upgraded to 16 GB RAM, not 8.", session_id="s-evolve")
        m4 = memory_service.add_message("user", "I prefer Python for backend.", session_id="s-evolve")
        m5 = memory_service.add_message("user", "I prefer Go for backend.", session_id="s-evolve")

        # Repeated fact corroborates
        op_ram_1 = [{"action": "upsert", "key": "laptop_ram", "value": "8 GB RAM", "category": "fact", "memory_type": "explicit_user_fact", "speaker": "USER", "evidence_quote": "My laptop has 8 GB RAM", "change_type": "new"}]
        op_ram_2 = [{"action": "upsert", "key": "laptop_ram", "value": "8 GB RAM", "category": "fact", "memory_type": "explicit_user_fact", "speaker": "USER", "evidence_quote": "my laptop has 8 GB RAM", "change_type": "corroborate"}]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(op_ram_1)):
            asyncio.run(llm_service.extract_memories("My laptop has 8 GB RAM.", "Ok", session_id="s-evolve", user_message=m1))
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(op_ram_2)):
            asyncio.run(llm_service.extract_memories("As I mentioned, my laptop has 8 GB RAM.", "Ok", session_id="s-evolve", user_message=m2))

        ram_items = memory_service.list_memory_items(query="8 GB RAM")
        self.assertEqual(len(ram_items), 1)
        first_id = ram_items[0]["id"]
        self.assertEqual(ram_items[0]["evidence_count"], 2)

        # Correction supersedes while keeping previous memory and both prior evidence rows
        op_corr = [{"action": "upsert", "key": "laptop_ram", "value": "16 GB RAM", "category": "fact", "memory_type": "explicit_user_fact", "speaker": "USER", "evidence_quote": "Actually I upgraded to 16 GB RAM", "change_type": "correction"}]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(op_corr)):
            asyncio.run(llm_service.extract_memories("Actually I upgraded to 16 GB RAM, not 8.", "Ok", session_id="s-evolve", user_message=m3))

        old_ev = memory_service.get_memory_evidence(first_id)
        self.assertEqual(old_ev["memory"]["state"], "superseded")
        self.assertEqual(len(old_ev["evidence"]), 2)
        active_ram = memory_service.list_memory_items(query="16 GB RAM")
        self.assertEqual(len(active_ram), 1)
        self.assertEqual(old_ev["memory"]["superseded_by"], active_ram[0]["id"])

        # Ambiguous contradiction preserves both conflicted items
        op_py = [{"action": "upsert", "key": "backend_lang", "value": "Python", "category": "preference", "memory_type": "user_preference", "speaker": "USER", "evidence_quote": "I prefer Python for backend", "change_type": "new"}]
        op_go = [{"action": "upsert", "key": "backend_lang", "value": "Go", "category": "preference", "memory_type": "user_preference", "speaker": "USER", "evidence_quote": "I prefer Go for backend", "change_type": "new"}]
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(op_py)):
            asyncio.run(llm_service.extract_memories("I prefer Python for backend.", "Ok", session_id="s-evolve", user_message=m4))
        with patch.object(httpx.AsyncClient, "post", new=self._mock_extract_response(op_go)):
            asyncio.run(llm_service.extract_memories("I prefer Go for backend.", "Ok", session_id="s-evolve", user_message=m5))

        conflicts = memory_service.list_memory_items(include_conflicted=True, state="conflicted")
        self.assertEqual(len(conflicts), 2)
        self.assertEqual({c["value"] for c in conflicts}, {"Python", "Go"})

    def test_11_and_12_streaming_and_rest_preserve_user_provenance_and_isolate_failures(self) -> None:
        extraction_ops = [
            {
                "action": "upsert",
                "key": "rest_editor",
                "value": "VS Code",
                "category": "preference",
                "memory_type": "user_preference",
                "speaker": "USER",
                "evidence_quote": "I always code in VS Code",
                "confidence": 0.9,
            }
        ]
        ws_ops = [
            {
                "action": "upsert",
                "key": "ws_os",
                "value": "Windows 11",
                "category": "fact",
                "memory_type": "explicit_user_fact",
                "speaker": "USER",
                "evidence_quote": "My OS is Windows 11",
                "confidence": 0.92,
            }
        ]

        async def mock_post(self_client, url, json=None, headers=None, **kwargs):
            sys_str = str((json or {}).get("systemInstruction", ""))
            if "memory curation module" in sys_str.lower():
                prompt_text = str(json["contents"][0]["parts"][0]["text"])
                ops = ws_ops if "Windows 11" in prompt_text else extraction_ops
                return _fake_http_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps({"operations": ops})}]}}]},
                )
            return _fake_http_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Noted, Nasaroddin."}]}}]},
            )

        def mock_stream(self_client, method, url, json=None, params=None, headers=None, **kwargs):
            return _FakeStreamResponse(
                ['data: {"candidates":[{"content":{"parts":[{"text":"Streamed reply."}]}}]}']
            )

        with patch.object(httpx.AsyncClient, "post", new=mock_post), patch.object(
            httpx.AsyncClient, "stream", new=mock_stream
        ):
            with TestClient(app) as client:
                r = client.post("/chat", json={"prompt": "I always code in VS Code.", "session_id": "s-rest-prov"})
                self.assertEqual(r.status_code, 200)

                with client.websocket_connect("/ws/chat") as ws:
                    ws.receive_json()
                    ws.send_json({"type": "chat", "prompt": "My OS is Windows 11.", "session_id": "s-ws-prov"})
                    while True:
                        ev = ws.receive_json()
                        if ev["type"] == "complete":
                            break

                async def _drain():
                    if llm_service._background_tasks:
                        await asyncio.gather(*list(llm_service._background_tasks), return_exceptions=True)

                asyncio.run(_drain())

        with db_mod.get_connection(self.temp_db) as conn:
            m_rest = memory_service.list_memory_items(query="VS Code")[0]
            m_ws = memory_service.list_memory_items(query="Windows 11")[0]

            self.assertEqual(m_rest["verification_status"], "verified_conversation")
            self.assertEqual(m_rest["primary_session_id"], "s-rest-prov")
            row_rest = conn.execute("SELECT role, content FROM conversations WHERE id = ?", (m_rest["primary_message_id"],)).fetchone()
            self.assertEqual(row_rest["role"], "user")
            self.assertIn("VS Code", row_rest["content"])

            self.assertEqual(m_ws["verification_status"], "verified_conversation")
            self.assertEqual(m_ws["primary_session_id"], "s-ws-prov")
            row_ws = conn.execute("SELECT role, content FROM conversations WHERE id = ?", (m_ws["primary_message_id"],)).fetchone()
            self.assertEqual(row_ws["role"], "user")
            self.assertIn("Windows 11", row_ws["content"])

        # Extraction failure isolation (REST + WS still succeed if extraction raises)
        async def post_extract_boom(self_client, url, json=None, headers=None, **kwargs):
            if json and "memory curation module" in str(json.get("systemInstruction", "")).lower():
                raise RuntimeError("Simulated Gemini failure")
            return _fake_http_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Chat survived failure."}]}}]},
            )

        with patch.object(httpx.AsyncClient, "post", new=post_extract_boom), patch.object(
            httpx.AsyncClient, "stream", new=mock_stream
        ):
            with TestClient(app) as client:
                r_fail = client.post("/chat", json={"prompt": "Hello despite extraction error", "session_id": "s-fail"})
                self.assertEqual(r_fail.status_code, 200)
                self.assertEqual(r_fail.json()["response"], "Chat survived failure.")

    def test_13_grounding_report_distinguishes_all_provenance_statuses(self) -> None:
        m_user = memory_service.add_message("user", "I live in Mumbai and ask about black holes.", session_id="s-rep")

        # 1. Verified conversation
        memory_service.upsert_memory_item(
            key="user_city",
            value="Mumbai",
            category="fact",
            memory_type="explicit_user_fact",
            evidence={
                "message_id": m_user["message_id"],
                "session_id": m_user["session_id"],
                "timestamp": m_user["timestamp"],
                "speaker": "USER",
                "quote": "I live in Mumbai",
            },
        )
        # 2. Manual assertion
        memory_service.upsert_memory_item(
            key="user_name",
            value="Nasaroddin",
            category="fact",
            memory_type="manual_user_assertion",
        )
        # 3. Corroborated manual assertion
        man_cor = memory_service.upsert_memory_item(
            key="primary_lang",
            value="Python",
            category="preference",
            memory_type="manual_user_assertion",
        )
        m_py = memory_service.add_message("user", "I mostly use Python here.", session_id="s-rep")
        memory_service.upsert_memory_item(
            key="primary_lang",
            value="Python",
            category="preference",
            memory_type="user_preference",
            evidence={
                "message_id": m_py["message_id"],
                "session_id": m_py["session_id"],
                "timestamp": m_py["timestamp"],
                "speaker": "USER",
                "quote": "mostly use Python",
            },
        )
        # 4. Inferred topic
        memory_service.upsert_memory_item(
            key="astro_interest",
            value="black holes",
            category="general",
            memory_type="inference",
            evidence={
                "message_id": m_user["message_id"],
                "session_id": m_user["session_id"],
                "timestamp": m_user["timestamp"],
                "speaker": "USER",
                "quote": "black holes",
            },
        )
        # 5. Conflicted pair
        mc1 = memory_service.add_message("user", "I drink coffee.", session_id="s-rep")
        mc2 = memory_service.add_message("user", "I avoid coffee.", session_id="s-rep")
        memory_service.upsert_memory_item(
            key="coffee_habit",
            value="Drinks coffee",
            memory_type="user_preference",
            evidence={"message_id": mc1["message_id"], "session_id": "s-rep", "timestamp": mc1["timestamp"], "speaker": "USER", "quote": "I drink coffee"},
        )
        memory_service.upsert_memory_item(
            key="coffee_habit",
            value="Avoids coffee",
            memory_type="user_preference",
            evidence={"message_id": mc2["message_id"], "session_id": "s-rep", "timestamp": mc2["timestamp"], "speaker": "USER", "quote": "I avoid coffee"},
        )

        payload = llm_service._build_chat_payload("What do you know about me?", session_id="s-curr-rep")
        sys_text = payload["systemInstruction"]["parts"][0]["text"]

        self.assertIn("VERIFIED CONVERSATION", sys_text)
        self.assertIn("VERIFIED CORROBORATED", sys_text)
        self.assertIn("MANUAL ASSERTION (not chat-verified)", sys_text)
        self.assertIn("INFERENCE", sys_text)
        self.assertIn("CONFLICTED", sys_text)
        self.assertIn("Drinks coffee", sys_text)
        self.assertIn("Avoids coffee", sys_text)
        self.assertIn("NEVER treat an absent memory as proof", sys_text)


if __name__ == "__main__":
    unittest.main()
