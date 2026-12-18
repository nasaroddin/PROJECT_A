import sqlite3
import tempfile
import unittest
from pathlib import Path

import src.app.memory.database as db_mod
from src.app.memory.memory_service import (
    EvidenceValidationError,
    MemoryService,
    VALID_VERIFICATION_STATUSES,
)
from src.app.memory.privacy import PrivacyViolationError


class TestPhase2EvidenceMemory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "phase2_test.db"
        db_mod.init_db(self.db_path)
        self.svc = MemoryService(db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _ev(self, msg_info: dict, quote: str, speaker: str = "USER") -> dict:
        return {
            "message_id": msg_info["message_id"],
            "session_id": msg_info["session_id"],
            "timestamp": msg_info["timestamp"],
            "speaker": speaker,
            "quote": quote,
        }

    def test_add_message_returns_exact_provenance_matching_db(self) -> None:
        m1 = self.svc.add_message("user", "My laptop has an AMD Ryzen CPU and 8 GB RAM.", session_id="s-prov")
        m2 = self.svc.add_message("model", "Noted, sir.", session_id="s-prov")

        self.assertIsInstance(m1, dict)
        self.assertEqual(set(m1.keys()), {"message_id", "session_id", "role", "timestamp"})
        self.assertEqual(m1["session_id"], "s-prov")
        self.assertEqual(m1["role"], "user")
        self.assertGreater(m2["message_id"], m1["message_id"])

        with db_mod.get_connection(self.db_path) as conn:
            row1 = conn.execute("SELECT * FROM conversations WHERE id = ?", (m1["message_id"],)).fetchone()
            self.assertIsNotNone(row1)
            self.assertEqual(row1["session_id"], m1["session_id"])
            self.assertEqual(row1["role"], m1["role"])
            self.assertEqual(row1["timestamp"], m1["timestamp"])

    def test_evidence_validation_rejects_invalid_missing_and_assistant_sources(self) -> None:
        u_msg = self.svc.add_message("user", "I develop Project A in Python on Windows 11.", session_id="s-val")
        a_msg = self.svc.add_message("model", "I keep Earl Grey tea warm in the Batcave.", session_id="s-val")

        # 1. Missing message_id -> rejected even with confidence=1.0
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="bad_missing",
                value="Uses Python",
                memory_type="explicit_user_fact",
                confidence=1.0,
                evidence={"session_id": "s-val", "timestamp": u_msg["timestamp"], "quote": "Python"},
            )

        # 2. Non-existent message_id -> rejected
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="bad_id",
                value="Uses Python",
                memory_type="explicit_user_fact",
                confidence=0.99,
                evidence={"message_id": 99999, "session_id": "s-val", "timestamp": u_msg["timestamp"], "quote": "Python"},
            )

        # 3. Mismatched session_id -> rejected
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="bad_sess",
                value="Uses Python",
                memory_type="explicit_user_fact",
                evidence={"message_id": u_msg["message_id"], "session_id": "wrong-sess", "timestamp": u_msg["timestamp"], "quote": "Python"},
            )

        # 4. Mismatched timestamp -> rejected
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="bad_ts",
                value="Uses Python",
                memory_type="explicit_user_fact",
                evidence={"message_id": u_msg["message_id"], "session_id": "s-val", "timestamp": "2020-01-01 00:00:00", "quote": "Python"},
            )

        # 5. Assistant message role rejected even if quote exists in model reply
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="assistant_claim",
                value="Drinks Earl Grey tea in the Batcave",
                memory_type="explicit_user_fact",
                confidence=0.99,
                evidence=self._ev(a_msg, "Earl Grey tea"),
            )

        # 6. Claimed speaker ASSISTANT rejected
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="assistant_speaker",
                value="Uses Python",
                memory_type="explicit_user_fact",
                evidence=self._ev(u_msg, "Python", speaker="ASSISTANT"),
            )

        # 7. memory_type='assistant_statement' rejected
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="assistant_type",
                value="Earl Grey remark",
                memory_type="assistant_statement",
                evidence=self._ev(u_msg, "Python"),
            )

    def test_exact_quote_validation_and_paraphrase_downgrade(self) -> None:
        # Extra whitespace + NFC normalization must match exact contiguous quote
        u_msg = self.svc.add_message("user", "My laptop   has an AMD Ryzen processor and 8 GB RAM.", session_id="s-q")

        verified = self.svc.upsert_memory_item(
            key="laptop_cpu",
            value="AMD Ryzen processor with 8 GB RAM",
            category="fact",
            importance=5,
            memory_type="explicit_user_fact",
            confidence=0.95,
            evidence=self._ev(u_msg, "My laptop has an AMD Ryzen processor"),
        )
        self.assertEqual(verified["verification_status"], "verified_conversation")
        self.assertEqual(verified["primary_message_id"], u_msg["message_id"])
        self.assertEqual(verified["evidence_count"], 1)

        # Non-substring paraphrase fails strict exact check
        with self.assertRaises(EvidenceValidationError):
            self.svc.upsert_memory_item(
                key="laptop_memory_strict",
                value="8 GB RAM AMD Ryzen laptop",
                memory_type="explicit_user_fact",
                evidence=self._ev(u_msg, "User owns an 8GB Ryzen machine"),
            )

        # With allow_paraphrase_downgrade=True, stores as unverified_paraphrase with evidence_quote=None
        paraphrased = self.svc.upsert_memory_item(
            key="laptop_paraphrase",
            value="AMD Ryzen laptop processor",
            memory_type="explicit_user_fact",
            confidence=0.99,
            evidence=self._ev(u_msg, "User owns a Ryzen laptop"),
            allow_paraphrase_downgrade=True,
        )
        self.assertEqual(paraphrased["verification_status"], "unverified_paraphrase")
        self.assertIsNone(paraphrased["evidence_quote"])
        self.assertEqual(paraphrased["evidence_count"], 0)

    def test_manual_vs_verified_separation_and_corroboration_upgrade(self) -> None:
        manual = self.svc.upsert_memory_item(
            key="preferred_editor",
            value="VS Code",
            category="preference",
            importance=4,
            memory_type="manual_user_assertion",
        )
        self.assertEqual(manual["verification_status"], "manual_assertion")
        self.assertEqual(manual["memory_type"], "manual_user_assertion")
        self.assertIsNone(manual["primary_message_id"])
        self.assertIsNone(manual["evidence_timestamp"])
        self.assertIsNone(manual["confidence"])

        # Cannot manually flip unlinked assertion to verified_conversation
        with self.assertRaises(EvidenceValidationError):
            self.svc.update_memory_item(manual["id"], verification_status="verified_conversation")

        # User later confirms in chat -> corroborates & upgrades status to verified_corroborated
        u_msg = self.svc.add_message("user", "For coding I primarily use VS Code on Windows.", session_id="s-corr")
        corroborated = self.svc.upsert_memory_item(
            key="preferred_editor",
            value="VS Code",
            category="preference",
            memory_type="user_preference",
            evidence=self._ev(u_msg, "primarily use VS Code"),
        )
        self.assertEqual(corroborated["id"], manual["id"])
        self.assertEqual(corroborated["verification_status"], "verified_corroborated")
        self.assertEqual(corroborated["primary_message_id"], u_msg["message_id"])
        self.assertEqual(corroborated["evidence_count"], 1)

        # Manual edit of verified value revokes conversation-verified proof back to manual_assertion
        edited = self.svc.update_memory_item(corroborated["id"], value="VS Code Insiders")
        self.assertEqual(edited["verification_status"], "manual_assertion")
        self.assertEqual(edited["memory_type"], "manual_user_assertion")
        self.assertIsNone(edited["primary_message_id"])

    def test_updates_corrections_retractions_temporary_and_conflicts(self) -> None:
        m1 = self.svc.add_message("user", "My laptop currently has 8 GB RAM.", session_id="s-evo")
        v1 = self.svc.upsert_memory_item(
            key="user_ram",
            value="8 GB RAM",
            category="fact",
            memory_type="explicit_user_fact",
            evidence=self._ev(m1, "My laptop currently has 8 GB RAM"),
        )
        self.assertEqual(v1["state"], "active")

        # 1. Temporary context must NOT overwrite durable facts
        m_temp = self.svc.add_message("user", "I am using a borrowed 32 GB desktop today.", session_id="s-evo")
        temp_res = self.svc.upsert_memory_item(
            key="user_ram",
            value="32 GB desktop",
            category="fact",
            memory_type="explicit_user_fact",
            change_type="temporary",
            evidence=self._ev(m_temp, "borrowed 32 GB desktop today"),
        )
        self.assertIsNone(temp_res)
        still_active = self.svc.list_memory_items(query="8 GB RAM")
        self.assertEqual(len(still_active), 1)
        self.assertEqual(still_active[0]["id"], v1["id"])

        # 2. Explicit update -> supersedes old record, preserves v1 & its evidence, creates v2
        m2 = self.svc.add_message("user", "I upgraded my laptop to 16 GB RAM.", session_id="s-evo")
        v2 = self.svc.upsert_memory_item(
            key="user_ram",
            value="16 GB RAM",
            category="fact",
            memory_type="explicit_user_fact",
            change_type="update",
            evidence=self._ev(m2, "upgraded my laptop to 16 GB RAM"),
        )
        self.assertNotEqual(v2["id"], v1["id"])
        self.assertEqual(v2["state"], "active")
        self.assertEqual(v2["verification_status"], "verified_conversation")

        old_ev = self.svc.get_memory_evidence(v1["id"])
        self.assertEqual(old_ev["memory"]["state"], "superseded")
        self.assertEqual(old_ev["memory"]["superseded_by"], v2["id"])
        self.assertEqual(len(old_ev["evidence"]), 1)

        # 3. Explicit correction -> preserves v2 + evidence, supersedes with v3
        m3 = self.svc.add_message("user", "Actually it is 24 GB RAM, not 16.", session_id="s-evo")
        v3 = self.svc.upsert_memory_item(
            key="user_ram",
            value="24 GB RAM",
            category="fact",
            memory_type="explicit_user_fact",
            change_type="correction",
            evidence=self._ev(m3, "Actually it is 24 GB RAM"),
        )
        self.assertEqual(v3["state"], "active")
        self.assertEqual(self.svc.get_memory_evidence(v2["id"])["memory"]["state"], "superseded")

        # 4. Explicit retraction -> marks state & verification_status retracted, preserves evidence
        m4 = self.svc.add_message("user", "Forget my RAM specs from memory.", session_id="s-evo")
        v3_retracted = self.svc.upsert_memory_item(
            key="user_ram",
            value="24 GB RAM",
            category="fact",
            memory_type="explicit_user_fact",
            change_type="retraction",
            evidence=self._ev(m4, "Forget my RAM specs"),
        )
        self.assertEqual(v3_retracted["state"], "retracted")
        self.assertEqual(v3_retracted["verification_status"], "retracted")
        ev_after_retract = self.svc.get_memory_evidence(v3["id"])
        self.assertEqual(len(ev_after_retract["evidence"]), 2)
        self.assertEqual(ev_after_retract["evidence"][1]["relation_type"], "retracts")

        # 5. Ambiguous contradiction -> preserves BOTH records with state='conflicted'
        mc1 = self.svc.add_message("user", "I prefer Python for backend APIs.", session_id="s-conf")
        mc2 = self.svc.add_message("user", "I prefer Rust for backend APIs.", session_id="s-conf")
        c1 = self.svc.upsert_memory_item(
            key="backend_lang",
            value="Python",
            category="preference",
            memory_type="user_preference",
            evidence=self._ev(mc1, "I prefer Python for backend APIs"),
        )
        c2 = self.svc.upsert_memory_item(
            key="backend_lang",
            value="Rust",
            category="preference",
            memory_type="user_preference",
            change_type="auto",
            evidence=self._ev(mc2, "I prefer Rust for backend APIs"),
        )
        self.assertEqual(c2["state"], "conflicted")
        self.assertEqual(c2["verification_status"], "conflicted")
        conflicted = self.svc.list_memory_items(include_conflicted=True, state="conflicted")
        self.assertEqual(len(conflicted), 2)
        self.assertEqual(conflicted[0]["conflict_group_id"], conflicted[1]["conflict_group_id"])
        self.assertNotEqual(c1["id"], c2["id"])

    def test_get_memory_evidence_includes_surrounding_turns_and_metadata(self) -> None:
        m_prev = self.svc.add_message("model", "How can I assist with your setup, sir?", session_id="s-ctx")
        m_user = self.svc.add_message("user", "I live in Mumbai and build Project A.", session_id="s-ctx")
        m_next = self.svc.add_message("model", "Splendid, Nasaroddin. Noted your location.", session_id="s-ctx")

        item = self.svc.upsert_memory_item(
            key="user_city",
            value="Mumbai",
            category="fact",
            memory_type="explicit_user_fact",
            evidence=self._ev(m_user, "I live in Mumbai"),
        )

        ev_bundle = self.svc.get_memory_evidence(item["id"], context_window=1)
        self.assertIsNotNone(ev_bundle)
        self.assertTrue(ev_bundle["has_evidence"])
        self.assertEqual(len(ev_bundle["evidence"]), 1)

        ev = ev_bundle["evidence"][0]
        self.assertEqual(ev["message_id"], m_user["message_id"])
        self.assertEqual(ev["speaker"], "USER")
        self.assertEqual(ev["session_id"], "s-ctx")
        self.assertEqual(ev["timestamp"], m_user["timestamp"])
        self.assertEqual(ev["quote_excerpt"], "I live in Mumbai")
        self.assertEqual(ev["original_message"], "I live in Mumbai and build Project A.")

        turn_ids = [t["message_id"] for t in ev["surrounding_turns"]]
        self.assertEqual(turn_ids, [m_prev["message_id"], m_next["message_id"]])

    def test_classification_types_retrieval_and_privacy_deletion(self) -> None:
        m1 = self.svc.add_message("user", "Explain quantum tunneling and time dilation please.", session_id="s-cls")
        topic = self.svc.upsert_memory_item(
            key="topic_quantum",
            value="quantum tunneling",
            memory_type="discussed_topic",
            evidence=self._ev(m1, "quantum tunneling"),
        )
        inf = self.svc.upsert_memory_item(
            key="interest_physics",
            value="physics concepts",
            memory_type="inference",
            importance=4,
            evidence=self._ev(m1, "time dilation"),
        )
        self.assertEqual(topic["verification_status"], "inferred")
        self.assertEqual(inf["verification_status"], "inferred")

        # retrieve_memory_items respects include_inferred=False and updates access_count
        only_verified = self.svc.retrieve_memory_items("quantum physics", include_inferred=False)
        self.assertEqual(only_verified, [])

        with_inferred = self.svc.retrieve_memory_items("quantum physics", include_inferred=True)
        self.assertEqual(len(with_inferred), 2)

        # Privacy Guard still enforced across canonical CRUD
        with self.assertRaises(PrivacyViolationError):
            self.svc.upsert_memory_item(
                key="secret_tok",
                value="ghp_1234567890abcdefghijklmnopqrstuvwxyz",
                memory_type="explicit_user_fact",
                evidence=self._ev(m1, "quantum tunneling"),
            )

        # Privacy-aware deletion of conversation message removes FTS, quotes, and dependent memories
        del_res = self.svc.delete_conversation_message(m1["message_id"], erase_dependent_memories=True)
        self.assertEqual(del_res["deleted_messages"], 1)
        self.assertEqual(del_res["deleted_evidence"], 2)
        self.assertEqual(del_res["deleted_memories"], 2)

        with db_mod.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_evidence").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0], 0)
            fts_left = conn.execute(
                "SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH 'tunneling'"
            ).fetchall()
            self.assertEqual(fts_left, [])

    def test_backward_compatibility_syncs_long_term_memory_mirror(self) -> None:
        stored = self.svc.upsert_fact("laptop_ram", "8 GB RAM", importance=5, category="fact", source="manual")
        self.assertEqual(stored["verification_status"], "manual_assertion")
        self.assertEqual(self.svc.recall_facts()["laptop_ram"], "8 GB RAM")
        self.assertEqual(self.svc.get_stats()["facts"], 1)

        with db_mod.get_connection(self.db_path) as conn:
            ltm = conn.execute("SELECT * FROM long_term_memory WHERE canonical_key = 'laptop_ram'").fetchone()
            self.assertIsNotNone(ltm)
            self.assertEqual(ltm["value"], "8 GB RAM")

        self.svc.update_fact(stored["id"], value="16 GB RAM")
        self.assertEqual(self.svc.recall_facts()["laptop_ram"], "16 GB RAM")
        self.assertTrue(self.svc.delete_fact(stored["id"]))

        with db_mod.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0], 0)

    def test_all_verification_statuses_accepted_by_db_check_constraint(self) -> None:
        m = self.svc.add_message("user", "My OS is Windows 11 and IDE is VS Code.", session_id="s-stat")
        with db_mod.get_connection(self.db_path) as conn:
            for idx, status in enumerate(sorted(VALID_VERIFICATION_STATUSES), start=1):
                row_state = (
                    "conflicted"
                    if status == "conflicted"
                    else ("retracted" if status == "retracted" else "active")
                )
                conn.execute(
                    """
                    INSERT INTO memory_items (
                        canonical_key, key, value, category, memory_type, speaker,
                        primary_message_id, primary_session_id, evidence_quote, evidence_timestamp,
                        importance, extraction_method, verification_status, state
                    )
                    VALUES (?, ?, ?, 'fact', 'explicit_user_fact', 'USER', ?, ?, ?, ?, 3, 'test_check', ?, ?)
                    """,
                    (
                        f"status_key_{idx}",
                        f"status_key_{idx}",
                        f"val_{status}",
                        m["message_id"] if status not in ("manual_assertion", "unverified_legacy", "evidence_deleted") else None,
                        m["session_id"] if status not in ("manual_assertion", "unverified_legacy", "evidence_deleted") else None,
                        "Windows 11" if status in ("verified_conversation", "verified_corroborated", "inferred") else None,
                        m["timestamp"] if status not in ("manual_assertion", "unverified_legacy", "evidence_deleted") else None,
                        status,
                        row_state,
                    ),
                )
            stored_statuses = {
                r["verification_status"]
                for r in conn.execute("SELECT verification_status FROM memory_items").fetchall()
            }
            self.assertEqual(stored_statuses, VALID_VERIFICATION_STATUSES)

    def test_privacy_evidence_deletion_preserves_unrelated_records_and_purge_clears_fts(self) -> None:
        m_priv = self.svc.add_message("user", "My private codephrase is ObsidianFalcon99.", session_id="s-priv")
        m_keep = self.svc.add_message("user", "I also enjoy astrophysics lectures.", session_id="s-keep")

        mem_priv = self.svc.upsert_memory_item(
            key="private_codephrase",
            value="ObsidianFalcon99",
            category="fact",
            memory_type="explicit_user_fact",
            evidence=self._ev(m_priv, "My private codephrase is ObsidianFalcon99"),
        )
        mem_keep = self.svc.upsert_memory_item(
            key="interest_astro",
            value="astrophysics lectures",
            category="preference",
            memory_type="user_preference",
            evidence=self._ev(m_keep, "enjoy astrophysics lectures"),
        )

        # Downgrade mode: source message deleted, dependent memory kept with evidence stripped
        downgrade_res = self.svc.delete_conversation_message(m_priv["message_id"], erase_dependent_memories=False)
        self.assertEqual(downgrade_res["deleted_messages"], 1)
        self.assertEqual(downgrade_res["deleted_evidence"], 1)
        self.assertEqual(downgrade_res["downgraded_memories"], 1)

        ev_after = self.svc.get_memory_evidence(mem_priv["id"])
        self.assertFalse(ev_after["has_evidence"])
        self.assertEqual(ev_after["evidence"], [])
        self.assertEqual(ev_after["memory"]["verification_status"], "evidence_deleted")
        self.assertIsNone(ev_after["memory"]["primary_message_id"])
        self.assertIsNone(ev_after["memory"]["evidence_quote"])
        self.assertEqual(self.svc.list_memory_items(query="My private codephrase"), [])
        self.assertEqual(self.svc.search_conversations("ObsidianFalcon99")["matches"], [])

        # Unrelated conversation and unrelated memory remain completely untouched
        self.assertEqual(len(self.svc.search_conversations("astrophysics")["matches"]), 1)
        keep_ev = self.svc.get_memory_evidence(mem_keep["id"])
        self.assertTrue(keep_ev["has_evidence"])
        self.assertEqual(keep_ev["memory"]["verification_status"], "verified_conversation")

        # Deleting a memory item directly removes its evidence rows and preserves source conversation
        self.assertTrue(self.svc.delete_memory_item(mem_keep["id"]))
        with db_mod.get_connection(self.db_path) as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?", (mem_keep["id"],)).fetchone()[0],
                0,
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM conversations WHERE id = ?", (m_keep["message_id"],)).fetchone()[0],
                1,
            )

        # purge_all(confirm=True) clears conversations, memory_items, memory_evidence, long_term_memory, AND FTS index
        self.assertTrue(self.svc.purge_all(confirm=True))
        with db_mod.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_evidence").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0], 0)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM conversations_fts WHERE conversations_fts MATCH 'astrophysics'").fetchone()[0],
                0,
            )
            self.assertEqual(
                conn.execute("INSERT INTO conversations_fts(conversations_fts) VALUES('integrity-check')").fetchall(),
                [],
            )

    def test_legacy_ltm_excludes_inactive_conflicted_and_cross_interface_mutations_stay_synced(self) -> None:
        m1 = self.svc.add_message("user", "My main OS is Windows 11.", session_id="s-sync")
        m2 = self.svc.add_message("user", "I switched my main OS to Linux Mint.", session_id="s-sync")
        m3 = self.svc.add_message("user", "I use JetBrains Rider.", session_id="s-sync")
        m4 = self.svc.add_message("user", "I use Emacs.", session_id="s-sync")

        # Update -> old record becomes superseded; only Linux Mint stays in active facts / legacy LTM
        os_old = self.svc.upsert_memory_item(
            key="main_os",
            value="Windows 11",
            category="fact",
            memory_type="explicit_user_fact",
            evidence=self._ev(m1, "My main OS is Windows 11"),
        )
        os_new = self.svc.upsert_memory_item(
            key="main_os",
            value="Linux Mint",
            category="fact",
            memory_type="explicit_user_fact",
            change_type="update",
            evidence=self._ev(m2, "switched my main OS to Linux Mint"),
        )
        self.assertEqual(self.svc.recall_facts(), {"main_os": "Linux Mint"})

        # Retracted item disappears from active facts & LTM mirror while keeping evidence in memory_items
        self.svc.upsert_memory_item(
            key="main_os",
            value="Linux Mint",
            category="fact",
            memory_type="explicit_user_fact",
            change_type="retraction",
            evidence=self._ev(m2, "switched my main OS to Linux Mint"),
        )
        self.assertEqual(self.svc.recall_facts(), {})

        # Conflicted items do NOT appear as active facts or inside long_term_memory
        self.svc.upsert_memory_item(
            key="ide_choice",
            value="JetBrains Rider",
            category="preference",
            memory_type="user_preference",
            evidence=self._ev(m3, "I use JetBrains Rider"),
        )
        self.svc.upsert_memory_item(
            key="ide_choice",
            value="Emacs",
            category="preference",
            memory_type="user_preference",
            change_type="auto",
            evidence=self._ev(m4, "I use Emacs"),
        )
        self.assertEqual(self.svc.recall_facts(), {})
        self.assertEqual(self.svc.list_facts(), [])
        self.assertEqual(self.svc.retrieve_relevant_facts("Emacs"), [])
        self.assertEqual(self.svc.get_stats()["facts"], 0)

        # Cross-interface update_fact & delete_fact keep memory_items + long_term_memory consistent
        m5 = self.svc.add_message("user", "My laptop screen is 15 inches.", session_id="s-sync")
        canonical = self.svc.upsert_memory_item(
            key="laptop_screen",
            value="15 inches",
            category="fact",
            memory_type="explicit_user_fact",
            evidence=self._ev(m5, "My laptop screen is 15 inches"),
        )
        updated_via_legacy = self.svc.update_fact(canonical["id"], value="16 inches")
        self.assertEqual(updated_via_legacy["verification_status"], "manual_assertion")
        self.assertEqual(self.svc.get_memory_evidence(canonical["id"])["evidence"], [])

        with db_mod.get_connection(self.db_path) as conn:
            ltm_rows = conn.execute("SELECT key, value FROM long_term_memory").fetchall()
            self.assertEqual([(r["key"], r["value"]) for r in ltm_rows], [("laptop_screen", "16 inches")])

        self.assertTrue(self.svc.delete_fact(canonical["id"]))
        with db_mod.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items WHERE state = 'active'").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items WHERE id = ?", (os_old["id"],)).fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memory_items WHERE id = ?", (os_new["id"],)).fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
