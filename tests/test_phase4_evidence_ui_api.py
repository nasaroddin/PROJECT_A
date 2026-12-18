import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import src.app.memory.database as db_mod
from src.app.main import app
from src.app.memory.memory_service import memory_service


class TestPhase4EvidenceAPIAndUI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self._tmpdir.name) / "phase4_test.db"
        self._orig_db_path = db_mod.DB_PATH
        self._orig_svc_path = memory_service.db_path
        db_mod.DB_PATH = self.temp_db
        memory_service.db_path = self.temp_db
        db_mod.init_db(self.temp_db)

    def tearDown(self) -> None:
        db_mod.DB_PATH = self._orig_db_path
        memory_service.db_path = self._orig_svc_path
        self._tmpdir.cleanup()

    def test_evidence_endpoint_success_missing_ids_and_privacy(self) -> None:
        m_prev = memory_service.add_message("model", "How may I help with your workstation?", session_id="s-ev-1")
        m_user = memory_service.add_message("user", "My laptop uses Windows 11 and an AMD Ryzen CPU.", session_id="s-ev-1")
        m_next = memory_service.add_message("model", "Noted, Nasaroddin.", session_id="s-ev-1")
        memory_service.add_message("user", "Private secret draft in another session.", session_id="s-unrelated")

        mem = memory_service.upsert_memory_item(
            key="workstation_os",
            value="Windows 11 with AMD Ryzen CPU",
            category="fact",
            importance=5,
            memory_type="explicit_user_fact",
            evidence={
                "message_id": m_user["message_id"],
                "session_id": "s-ev-1",
                "timestamp": m_user["timestamp"],
                "speaker": "USER",
                "quote": "laptop uses Windows 11",
            },
        )

        with TestClient(app) as client:
            res = client.get(f"/memory/{mem['id']}/evidence?context_window=1")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["has_evidence"])
            self.assertTrue(body["is_ai_summary"])
            self.assertEqual(body["evidence_status"], "verified_conversation")
            self.assertEqual(len(body["evidence"]), 1)

            ev = body["evidence"][0]
            self.assertEqual(ev["speaker"], "USER")
            self.assertEqual(ev["session_id"], "s-ev-1")
            self.assertEqual(ev["timestamp"], m_user["timestamp"])
            self.assertEqual(ev["quote_excerpt"], "laptop uses Windows 11")
            self.assertEqual(ev["original_message"], "My laptop uses Windows 11 and an AMD Ryzen CPU.")
            turn_ids = [t["message_id"] for t in ev["surrounding_turns"]]
            self.assertEqual(turn_ids, [m_prev["message_id"], m_next["message_id"]])
            self.assertNotIn("Private secret draft", str(body))

            # Invalid / missing IDs & oversized context_window
            self.assertEqual(client.get("/memory/999999/evidence").status_code, 404)
            self.assertEqual(client.get("/memory/0/evidence").status_code, 400)
            self.assertEqual(client.get(f"/memory/{mem['id']}/evidence?context_window=10").status_code, 422)

            # Deleted source message -> no original message or quote leaked
            memory_service.delete_conversation_message(m_user["message_id"], erase_dependent_memories=False)
            res_after = client.get(f"/memory/{mem['id']}/evidence")
            self.assertEqual(res_after.status_code, 200)
            after_body = res_after.json()
            self.assertFalse(after_body["has_evidence"])
            self.assertEqual(after_body["evidence_status"], "evidence_deleted")
            self.assertEqual(after_body["evidence"], [])

    def test_correction_retraction_and_conflict_resolution_apis(self) -> None:
        m1 = memory_service.add_message("user", "I prefer Python for backend APIs.", session_id="s-act")
        m2 = memory_service.add_message("user", "I prefer Rust for backend APIs.", session_id="s-act")

        c1 = memory_service.upsert_memory_item(
            key="backend_lang",
            value="Python",
            category="preference",
            memory_type="user_preference",
            evidence={
                "message_id": m1["message_id"],
                "session_id": "s-act",
                "timestamp": m1["timestamp"],
                "speaker": "USER",
                "quote": "I prefer Python",
            },
        )
        c2 = memory_service.upsert_memory_item(
            key="backend_lang",
            value="Rust",
            category="preference",
            memory_type="user_preference",
            evidence={
                "message_id": m2["message_id"],
                "session_id": "s-act",
                "timestamp": m2["timestamp"],
                "speaker": "USER",
                "quote": "I prefer Rust",
            },
        )

        with TestClient(app) as client:
            # Conflicts visible via /memory/list?include_conflicted=true
            listed = client.get("/memory/list?include_conflicted=true&state=conflicted").json()["facts"]
            self.assertEqual(len(listed), 2)

            # Privacy Guard blocks secret in correction
            bad_corr = client.post(
                f"/memory/{c2['id']}/correct",
                json={"value": "AIzaSyD1234567890ABCDEFGHIJKLMNOPQRSTU"},
            )
            self.assertEqual(bad_corr.status_code, 400)

            # Correct c2 -> creates new active memory, supersedes both conflicted items, preserves original evidence
            corr = client.post(
                f"/memory/{c2['id']}/correct",
                json={"key": "backend_lang", "value": "Python (preferred for Project A)", "importance": 5},
            )
            self.assertEqual(corr.status_code, 200)
            new_fact = corr.json()["fact"]
            self.assertEqual(new_fact["verification_status"], "manual_assertion")
            self.assertEqual(new_fact["state"], "active")

            # Conflicts list is now cleared, while original evidence on c1 and c2 remains preserved
            self.assertEqual(client.get("/memory/list?include_conflicted=true&state=conflicted").json()["facts"], [])
            ev_c1 = client.get(f"/memory/{c1['id']}/evidence").json()
            ev_c2 = client.get(f"/memory/{c2['id']}/evidence").json()
            self.assertEqual(ev_c1["memory"]["state"], "superseded")
            self.assertEqual(ev_c2["memory"]["state"], "superseded")
            self.assertTrue(ev_c1["has_evidence"])
            self.assertTrue(ev_c2["has_evidence"])

            # Retract requires confirm=true
            self.assertEqual(client.post(f"/memory/{new_fact['id']}/retract").status_code, 400)
            ret = client.post(f"/memory/{new_fact['id']}/retract?confirm=true")
            self.assertEqual(ret.status_code, 200)
            self.assertEqual(ret.json()["fact"]["state"], "retracted")
            self.assertEqual(ret.json()["fact"]["verification_status"], "retracted")
            self.assertEqual(client.get("/memory/facts").json()["facts"], {})

    def test_frontend_exposes_evidence_transparency_controls_without_fake_actions(self) -> None:
        with TestClient(app) as client:
            html = client.get("/").text
            css = client.get("/static/css/simple.css").text

            for marker in [
                'id="memory-conflict-banner"',
                'id="memory-status-filters"',
                'id="memory-evidence-modal"',
                'id="memory-form-note"',
                'openEvidenceModal(',
                'highlightEvidenceQuote(',
                'openMemoryCorrect(',
                'retractMemory(',
                'getVerificationDisplay(',
                '/evidence?context_window=1',
                '/retract?confirm=true',
                'Permanently delete this stored memory',
            ]:
                self.assertIn(marker, html, f"Missing Phase 4 UI hook {marker}")

            for css_cls in [
                '.status-verified',
                '.status-manual',
                '.status-inferred',
                '.status-conflicted',
                '.status-retracted',
                '.evidence-highlight',
                '.evidence-modal',
                '.memory-conflict-banner',
            ]:
                self.assertIn(css_cls, css, f"Missing Phase 4 CSS class {css_cls}")


if __name__ == "__main__":
    unittest.main()
