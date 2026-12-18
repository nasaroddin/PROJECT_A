import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.app.memory.database import DB_PATH, get_connection, init_db
from src.app.memory.memory_service import MemoryService
from src.app.memory.privacy import PrivacyViolationError, check_memory_privacy


class TestStage2PrivacyAndMemory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_memory.db"
        init_db(self.db_path)
        self.service = MemoryService(db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_privacy_blocks_secrets_and_credentials(self) -> None:
        blocked_cases = [
            ("google_key", "AIzaSyD1234567890ABCDEFGHIJKLMNOPQRSTU"),
            ("auth_key", "AQ.Ab8RN6I1234567890abcdefghijklmnopqrstuvwxyz123456"),
            ("openai", "sk-proj-1234567890abcdefghijklmnopqrstuvwxyz"),
            ("github", "ghp_1234567890abcdefghijklmnopqrstuvwxyz"),
            ("aws", "AKIAIOSFODNN7EXAMPLE"),
            ("jwt", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
            ("pem", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA"),
            ("db_uri", "postgresql://admin:supersecret@localhost:5432/prod"),
            ("user_note", "My password is MySecretPassword123!"),
            ("note", "pin code: 4829"),
            ("password", "anything_here"),
            ("api_key", "some_value_here"),
            ("card", "My visa card 4111 1111 1111 1111"),
        ]
        for key, value in blocked_cases:
            with self.subTest(key=key):
                allowed, reason = check_memory_privacy(key, value)
                self.assertFalse(allowed, f"Expected secret to be blocked for {key}")
                self.assertIsNotNone(reason)
                with self.assertRaises(PrivacyViolationError):
                    self.service.upsert_fact(key, value)
                with self.assertRaises(PrivacyViolationError):
                    self.service.store_fact(key, value)

        # Ensure update_fact also enforces Privacy Guard
        item = self.service.upsert_fact("project_framework", "FastAPI", importance=3, category="project")
        with self.assertRaises(PrivacyViolationError):
            self.service.update_fact(item["id"], value="AIzaSyD1234567890ABCDEFGHIJKLMNOPQRSTU")

        # Verify nothing blocked was written
        self.assertEqual(len(self.service.list_facts()), 1)

    def test_privacy_avoids_false_positives(self) -> None:
        safe_cases = [
            ("backend_framework", "Prefers FastAPI with WebSockets and SQLite", "preference"),
            ("project_a_architecture", "Project A API uses REST and WebSocket endpoints", "project"),
            ("auth_task", "Goal is to design password reset flow documentation", "goal"),
            ("ui_design", "Key design tokens use obsidian and antique gold", "decision"),
            ("hardware_spec", "Laptop has AMD Ryzen CPU and 8 GB RAM", "fact"),
            ("coding_language", "Primary backend language is Python 3.13", "preference"),
        ]
        for key, value, category in safe_cases:
            with self.subTest(key=key):
                stored = self.service.upsert_fact(key, value, importance=3, category=category)
                self.assertEqual(stored["value"], value)

        self.assertEqual(len(self.service.list_facts()), len(safe_cases))

    def test_duplicate_facts_update_instead_of_duplicating(self) -> None:
        first = self.service.upsert_fact("User City", "Mumbai", importance=2, category="fact")
        second = self.service.store_fact("user_city", "Pune", importance=4, category="fact", source="extracted")
        third = self.service.upsert_fact("user-city", "Bengaluru", importance=5, category="fact")

        all_items = self.service.list_facts()
        self.assertEqual(len(all_items), 1)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["id"], third["id"])
        self.assertEqual(third["canonical_key"], "user_city")
        self.assertEqual(third["value"], "Bengaluru")
        self.assertEqual(third["importance"], 5)

    def test_crud_and_recall_facts_backward_compatibility(self) -> None:
        a = self.service.upsert_fact("editor", "VS Code", importance=3, category="preference")
        b = self.service.upsert_fact("goal_2026", "Build Alfred autonomous assistant", importance=5, category="goal")

        # recall_facts backward compatibility
        recalled = self.service.recall_facts()
        self.assertIsInstance(recalled, dict)
        self.assertEqual(recalled["editor"], "VS Code")
        self.assertEqual(recalled["goal_2026"], "Build Alfred autonomous assistant")

        # list_facts filtering
        goals = self.service.list_facts(category="goal")
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0]["id"], b["id"])

        searched = self.service.list_facts(query="VS Code")
        self.assertEqual(len(searched), 1)
        self.assertEqual(searched[0]["id"], a["id"])

        # update_fact
        updated = self.service.update_fact(a["id"], value="VS Code on Windows 11", importance=4)
        self.assertIsNotNone(updated)
        self.assertEqual(updated["value"], "VS Code on Windows 11")
        self.assertEqual(updated["importance"], 4)

        # get_stats
        self.service.add_message("user", "Hello Alfred", session_id="s1")
        stats = self.service.get_stats(session_id="s1")
        self.assertEqual(stats["facts"], 2)
        self.assertEqual(stats["messages"], 1)
        self.assertEqual(stats["session_messages"], 1)

        # delete_fact
        self.assertTrue(self.service.delete_fact(a["id"]))
        self.assertFalse(self.service.delete_fact(a["id"]))
        self.assertEqual(len(self.service.list_facts()), 1)

    def test_relevance_ranking_keyword_importance_and_recency(self) -> None:
        self.service.upsert_fact("hobby", "Enjoys evening tea and chess", importance=3, category="preference")
        self.service.upsert_fact("sqlite_db", "Uses SQLite WAL mode for FastAPI memory storage", importance=3, category="project")
        self.service.upsert_fact("ram_limit", "Laptop has 8 GB RAM constraint", importance=5, category="fact")
        old_item = self.service.upsert_fact("old_fastapi_note", "FastAPI endpoint planning notes", importance=2, category="project")
        new_item = self.service.upsert_fact("new_fastapi_note", "FastAPI endpoint streaming notes", importance=2, category="project")

        # Age old_fastapi_note by 45 days to test recency weighting
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE long_term_memory SET updated_at = datetime('now', '-45 days') WHERE id = ?",
                (old_item["id"],),
            )

        results = self.service.retrieve_relevant_facts("How to optimize FastAPI SQLite storage?", limit=3)
        keys = [r["canonical_key"] for r in results]
        self.assertEqual(len(results), 3)
        self.assertEqual(keys[0], "sqlite_db")
        self.assertNotIn("hobby", keys)

        # Verify recency ranks newer matching item ahead of older matching item
        fastapi_results = self.service.retrieve_relevant_facts("FastAPI endpoint notes", limit=5, touch_access=False)
        fastapi_keys = [r["canonical_key"] for r in fastapi_results]
        self.assertLess(fastapi_keys.index("new_fastapi_note"), fastapi_keys.index("old_fastapi_note"))

        # Verify access tracking updated on retrieved items
        refreshed = {r["canonical_key"]: r for r in self.service.list_facts()}
        self.assertGreaterEqual(refreshed["sqlite_db"]["access_count"], 1)
        self.assertIsNotNone(refreshed["sqlite_db"]["last_accessed"])

    def test_database_rollback_and_copy_migration_compatibility(self) -> None:
        # Verify rollback on failed transaction
        try:
            with get_connection(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO long_term_memory (key, canonical_key, value) VALUES (?, ?, ?)",
                    ("RollbackTest", "rollbacktest", "should_not_exist"),
                )
                raise RuntimeError("Force rollback")
        except RuntimeError:
            pass

        self.assertEqual(self.service.list_facts(query="should_not_exist"), [])

        # Verify on a separate copy of original DB that all existing rows stay intact
        orig_before = sqlite3.connect(str(DB_PATH))
        orig_ver_before = orig_before.execute("PRAGMA user_version").fetchone()[0]
        orig_msgs_before = orig_before.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        orig_facts_before = orig_before.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0]
        orig_before.close()
        self.assertGreaterEqual(orig_msgs_before, 79)

        copy_db = Path(self._tmpdir.name) / "copy_orig.db"
        shutil.copy2(DB_PATH, copy_db)
        init_db(copy_db)
        copy_service = MemoryService(db_path=copy_db)
        copy_service.upsert_fact("assistant_name", "Alfred", importance=5, category="fact")
        stats = copy_service.get_stats()
        self.assertEqual(stats["messages"], orig_msgs_before)
        self.assertEqual(stats["facts"], orig_facts_before + 1)

        # Verify original DB was never modified by this test
        orig = sqlite3.connect(str(DB_PATH))
        orig_ver = orig.execute("PRAGMA user_version").fetchone()[0]
        orig_msgs = orig.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        orig_facts = orig.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0]
        orig.close()
        self.assertEqual(orig_ver, orig_ver_before)
        self.assertEqual(orig_msgs, orig_msgs_before)
        self.assertEqual(orig_facts, orig_facts_before)


if __name__ == "__main__":
    unittest.main()
