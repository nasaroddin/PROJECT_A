import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import src.app.memory.database as db_mod
from src.app.memory.memory_service import MemoryService


class TestDatabaseV3Phase1(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmpdir.name)
        self.orig_db_path = db_mod.DB_PATH

    def tearDown(self) -> None:
        db_mod.DB_PATH = self.orig_db_path
        self._tmpdir.cleanup()

    def test_fts5_availability_and_insert_update_delete_triggers(self) -> None:
        self.assertTrue(db_mod.is_fts5_available())

        test_db = self.tmp_dir / "fts_triggers.db"
        version = db_mod.init_db(test_db)
        self.assertEqual(version, db_mod.CURRENT_SCHEMA_VERSION)

        svc = MemoryService(db_path=test_db)
        svc.add_message("user", "Black holes bend spacetime curvature.", session_id="s-fts")
        svc.add_message("model", "Gravitational pull remains finite at the horizon.", session_id="s-fts")

        with db_mod.get_connection(test_db) as conn:
            hits = conn.execute(
                "SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH 'spacetime'"
            ).fetchall()
            self.assertEqual(len(hits), 1)
            target_id = hits[0]["rowid"]

            # UPDATE trigger synchronization
            conn.execute(
                "UPDATE conversations SET content = 'Quantum mechanics involves superposition.' WHERE id = ?",
                (target_id,),
            )
            old_hits = conn.execute(
                "SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH 'spacetime'"
            ).fetchall()
            new_hits = conn.execute(
                "SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH 'superposition'"
            ).fetchall()
            self.assertEqual(old_hits, [])
            self.assertEqual([r["rowid"] for r in new_hits], [target_id])

            # DELETE trigger synchronization
            conn.execute("DELETE FROM conversations WHERE id = ?", (target_id,))
            after_del = conn.execute(
                "SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH 'superposition'"
            ).fetchall()
            self.assertEqual(after_del, [])

            integ = conn.execute(
                "INSERT INTO conversations_fts(conversations_fts) VALUES('integrity-check')"
            ).fetchall()
            self.assertEqual(integ, [])

    def test_non_destructive_v2_to_v3_copy_migration_and_idempotency(self) -> None:
        # Copy the existing database without touching the original
        copied_db = self.tmp_dir / "live_copy_v3.db"
        shutil.copy2(self.orig_db_path, copied_db)

        pre_conn = sqlite3.connect(str(copied_db))
        pre_sessions = pre_conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        pre_conv = pre_conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        pre_legacy = pre_conn.execute(
            "SELECT COUNT(*) FROM conversations WHERE session_id = ?",
            (db_mod.LEGACY_SESSION_ID,),
        ).fetchone()[0]
        pre_ltm = pre_conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0]
        has_pre_mi = bool(
            pre_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_items'"
            ).fetchone()
        )
        pre_mi = (
            pre_conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0]
            if has_pre_mi
            else pre_ltm
        )
        pre_rows = pre_conn.execute(
            "SELECT id, timestamp, role, content, session_id FROM conversations ORDER BY id ASC"
        ).fetchall()
        pre_conn.close()

        # Run migration on the isolated copy
        final_ver = db_mod.init_db(copied_db)
        self.assertEqual(final_ver, db_mod.CURRENT_SCHEMA_VERSION)

        # Idempotent re-run must succeed cleanly
        repeat_ver = db_mod.init_db(copied_db)
        self.assertEqual(repeat_ver, db_mod.CURRENT_SCHEMA_VERSION)

        with db_mod.get_connection(copied_db) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], db_mod.CURRENT_SCHEMA_VERSION)
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])

            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], pre_sessions)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0], pre_conv)
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) FROM conversations WHERE session_id = ?",
                    (db_mod.LEGACY_SESSION_ID,),
                ).fetchone()[0],
                pre_legacy,
            )
            # Backward-compatible long_term_memory is preserved (not dropped)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0], pre_ltm)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0], pre_mi)

            post_rows = [
                tuple(r)
                for r in conn.execute(
                    "SELECT id, timestamp, role, content, session_id FROM conversations ORDER BY id ASC"
                ).fetchall()
            ]
            self.assertEqual(post_rows, pre_rows)

            # FTS5 index matches all conversations and passes integrity-check
            self.assertEqual(
                conn.execute("INSERT INTO conversations_fts(conversations_fts) VALUES('integrity-check')").fetchall(),
                [],
            )

    def test_legacy_memory_migration_preserves_rows_without_invented_provenance(self) -> None:
        v2_db = self.tmp_dir / "legacy_v2.db"
        with db_mod.get_connection(v2_db) as conn:
            db_mod._ensure_base_tables(conn)
            db_mod._migrate_to_v1(conn)
            db_mod._migrate_to_v2(conn)
            conn.execute(
                "INSERT INTO sessions (id, title) VALUES ('s-old', 'Old Session')"
            )
            conn.execute(
                "INSERT INTO conversations (role, content, session_id) VALUES ('user', 'Hello Alfred', 's-old')"
            )
            conn.execute(
                """
                INSERT INTO long_term_memory (key, canonical_key, value, importance, category, source)
                VALUES ('user_ram', 'user_ram', '8 GB RAM', 4, 'fact', 'manual')
                """
            )
            conn.execute(
                """
                INSERT INTO long_term_memory (key, canonical_key, value, importance, category, source)
                VALUES ('coding_lang', 'coding_lang', 'Prefers Python', 3, 'preference', 'extracted')
                """
            )

        ver = db_mod.init_db(v2_db)
        self.assertEqual(ver, db_mod.CURRENT_SCHEMA_VERSION)

        with db_mod.get_connection(v2_db) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0], 2)
            rows = {
                r["canonical_key"]: dict(r)
                for r in conn.execute("SELECT * FROM memory_items").fetchall()
            }
            self.assertEqual(len(rows), 2)

            manual_row = rows["user_ram"]
            self.assertEqual(manual_row["memory_type"], "manual_user_assertion")
            self.assertEqual(manual_row["verification_status"], "manual_assertion")
            self.assertEqual(manual_row["extraction_method"], "manual_ui")
            self.assertIsNone(manual_row["primary_message_id"])
            self.assertIsNone(manual_row["primary_session_id"])
            self.assertIsNone(manual_row["evidence_quote"])
            self.assertIsNone(manual_row["evidence_timestamp"])
            self.assertIsNone(manual_row["confidence"])

            ext_row = rows["coding_lang"]
            self.assertEqual(ext_row["memory_type"], "user_preference")
            self.assertEqual(ext_row["verification_status"], "unverified_legacy")
            self.assertEqual(ext_row["extraction_method"], "legacy_migration")
            self.assertIsNone(ext_row["primary_message_id"])
            self.assertIsNone(ext_row["evidence_quote"])
            self.assertIsNone(ext_row["evidence_timestamp"])
            self.assertEqual(ext_row["confidence"], 0.5)

    def test_schema_constraints_and_backup_rollback(self) -> None:
        db_path = self.tmp_dir / "constraints.db"
        db_mod.init_db(db_path)

        with db_mod.get_connection(db_path) as conn:
            # Speaker CHECK blocks assistant claims from entering memory_items
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO memory_items (
                        canonical_key, key, value, category, memory_type, speaker, verification_status
                    ) VALUES ('batcave_tea', 'batcave_tea', 'Earl Grey', 'fact', 'explicit_user_fact', 'ASSISTANT', 'verified_conversation')
                    """
                )

        with db_mod.get_connection(db_path) as conn:
            # Partial unique index allows conflicted claims for the same canonical_key, but blocks duplicate active resolved claims
            conn.execute(
                """
                INSERT INTO memory_items (
                    canonical_key, key, value, category, memory_type, speaker, verification_status, state
                ) VALUES ('user_editor', 'user_editor', 'VS Code', 'preference', 'user_preference', 'USER', 'verified_conversation', 'active')
                """
            )
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO memory_items (
                        canonical_key, key, value, category, memory_type, speaker, verification_status, state
                    ) VALUES ('user_editor', 'user_editor', 'Neovim', 'preference', 'user_preference', 'USER', 'verified_conversation', 'active')
                    """
                )

            conn.execute(
                """
                INSERT INTO memory_items (
                    canonical_key, key, value, category, memory_type, speaker, verification_status, state, conflict_group_id
                ) VALUES ('fav_drink', 'fav_drink', 'Coffee', 'preference', 'user_preference', 'USER', 'conflicted', 'conflicted', 'cg-1')
                """
            )
            conn.execute(
                """
                INSERT INTO memory_items (
                    canonical_key, key, value, category, memory_type, speaker, verification_status, state, conflict_group_id
                ) VALUES ('fav_drink', 'fav_drink', 'Tea', 'preference', 'user_preference', 'USER', 'conflicted', 'conflicted', 'cg-1')
                """
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM memory_items WHERE canonical_key = 'fav_drink'").fetchone()[0],
                2,
            )

        # Backup & restore verification via sqlite backup API
        backup_path = db_mod.backup_database(src_path=db_path, backup_dir=self.tmp_dir / "backups", prefix="unit")
        self.assertTrue(backup_path.exists())

        # Simulate destructive corruption on working copy then restore backup
        with db_mod.get_connection(db_path) as conn:
            conn.execute("DELETE FROM memory_items")
        shutil.copy2(backup_path, db_path)

        with db_mod.get_connection(db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0], 3)

    def test_multilingual_fts5_fuzzy_fallback_and_cross_script_limitation(self) -> None:
        db_path = self.tmp_dir / "multilingual_v3.db"
        db_mod.init_db(db_path)
        svc = MemoryService(db_path=db_path)

        svc.add_message("user", "समय का फैलाव क्या होता है? आसान भाषा में समझाओ।", session_id="s-hi")
        svc.add_message("user", "Explain time dilation simply.", session_id="s-en")
        # Decomposed nukta form (फ + \u093c) to test NFC normalization
        svc.add_message("user", "ब्लैक होल और फ\u093cैलाव ke baare mein batao.", session_id="s-mix")

        # 1. Hindi Devanagari recall finds Devanagari records via FTS5 + Unicode tokenization
        hi_res = svc.search_conversations("क्या मैंने समय के फैलाव के बारे में पूछा था?", exclude_session_id="s-curr")
        self.assertGreater(len(hi_res["matches"]), 0)
        self.assertIn("समय", hi_res["matches"][0]["content"])

        # 2. Hinglish misspelled query still resolves via preserved fuzzy fallback
        fuzzy_res = svc.search_conversations("time dialation", exclude_session_id="s-curr")
        self.assertGreater(len(fuzzy_res["matches"]), 0)
        self.assertIn("dilation", fuzzy_res["matches"][0]["content"].lower())

        # 3. English exact query matches via FTS5
        en_res = svc.search_conversations("time dilation", exclude_session_id="s-curr")
        self.assertGreater(len(en_res["matches"]), 0)

        # 4. Documented limitation: cross-script Roman Hinglish ('samay') against Devanagari-only ('समय') returns empty without transliteration
        cross_res = svc.search_conversations("samay", exclude_session_id="s-curr")
        self.assertEqual(cross_res["matches"], [])


if __name__ == "__main__":
    unittest.main()
