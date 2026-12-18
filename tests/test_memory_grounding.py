import shutil
import tempfile
import unittest
from pathlib import Path

import src.app.memory.database as db_mod
from src.app.memory.memory_service import MemoryService, get_connection
from src.app.services.llm_service import ALFRED_SYSTEM_INSTRUCTION, is_recall_query, llm_service


class TestMemoryGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self._tmpdir.name) / "grounding_test.db"
        shutil.copy2(db_mod.DB_PATH, self.temp_db)

        self._orig_db_path = db_mod.DB_PATH
        self._orig_svc_path = llm_service_db_ref() if False else None
        self._orig_mem_path = db_mod_ref_set(self.temp_db)
        db_mod.init_db(self.temp_db)

    def tearDown(self) -> None:
        from src.app.memory.memory_service import memory_service
        db_mod.DB_PATH = self._orig_db_path
        memory_service.db_path = self._orig_mem_path
        self._tmpdir.cleanup()

    def test_exact_historical_question_retrieval_with_context_and_timestamps(self) -> None:
        svc = MemoryService(db_path=self.temp_db)
        res = svc.search_conversations("Did I ever ask about time dilation?", exclude_session_id="chat-new", limit=5)

        self.assertGreater(len(res["matches"]), 0)
        user_matches = [m for m in res["matches"] if m["role"] == "user"]
        self.assertGreater(len(user_matches), 0)
        self.assertIn("legacy-session", {m["session_id"] for m in res["matches"]})
        for m in res["matches"]:
            self.assertIn("timestamp", m)
            self.assertTrue(bool(m["timestamp"]))
            self.assertTrue(bool(m["session_id"]))
            self.assertIn(m["speaker"], ("USER", "ASSISTANT"))
        # Verify surrounding context is attached when adjacent rows exist in same session
        has_context = any(len(m["context"]) > 0 for m in res["matches"])
        self.assertTrue(has_context)

    def test_misspelled_hinglish_query_time_dialation(self) -> None:
        prompt = "kya maine kabhi tumse time dialation ke baare me puchha tha?"
        self.assertTrue(is_recall_query(prompt))

        payload = llm_service._build_chat_payload(prompt, session_id="chat-new-session")
        sys_text = payload["systemInstruction"]["parts"][0]["text"]

        self.assertIn("MEMORY GROUNDING REPORT", sys_text)
        self.assertIn("VERIFIED PAST CONVERSATION MATCHES", sys_text)
        self.assertIn("time dilation", sys_text.lower())
        self.assertIn("2026-12-13", sys_text)
        self.assertIn("session=legacy-session", sys_text)

    def test_distinguishes_user_questions_from_assistant_explanations(self) -> None:
        fresh_db = Path(self._tmpdir.name) / "speaker_test.db"
        db_mod.init_db(fresh_db)
        svc = MemoryService(db_path=fresh_db)

        svc.add_message("user", "Can you explain black holes briefly?", session_id="s-old")
        svc.add_message(
            "model",
            "Certainly. Black holes emit Hawking radiation near their event horizon.",
            session_id="s-old",
        )

        res = svc.search_conversations("Did I mention Hawking radiation?", exclude_session_id="s-new", limit=5)
        self.assertEqual(len(res["matches"]), 1)
        hit = res["matches"][0]
        self.assertEqual(hit["role"], "model")
        self.assertEqual(hit["speaker"], "ASSISTANT")
        self.assertEqual(len(hit["context"]), 1)
        self.assertEqual(hit["context"][0]["speaker"], "USER")
        self.assertIn("black holes", hit["context"][0]["content"].lower())

        # get_recent_user_topics must only return USER messages, never ASSISTANT text
        topics = svc.get_recent_user_topics(exclude_session_id="s-new")
        self.assertEqual(len(topics["items"]), 1)
        self.assertEqual(topics["items"][0]["speaker"], "USER")
        self.assertNotIn("Hawking", topics["items"][0]["content"])

    def test_no_matching_historical_record_and_partial_scan_caveat(self) -> None:
        prompt = "Did we ever discuss ceramic unicorn origami?"
        self.assertTrue(is_recall_query(prompt))

        payload = llm_service._build_chat_payload(prompt, session_id="chat-new-session")
        sys_text = payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("NO MATCHING RECORDS FOUND", sys_text)

        # Verify partial_db_scan caveat when max_scan < total_in_db
        svc = MemoryService(db_path=self.temp_db)
        partial = svc.search_conversations("time dilation", max_scan=5)
        self.assertTrue(partial["partial_db_scan"])
        report = llm_service._format_grounding_report([], partial, None, recall_requested=True)
        self.assertIn("SEARCH COVERAGE LIMITATION", report)

    def test_anti_fabrication_rules_present_in_system_instruction(self) -> None:
        self.assertIn("VERIFIED MEMORY", ALFRED_SYSTEM_INSTRUCTION)
        self.assertIn("PARTIAL MEMORY", ALFRED_SYSTEM_INSTRUCTION)
        self.assertIn("NO RECORD FOUND", ALFRED_SYSTEM_INSTRUCTION)
        self.assertIn("NEVER fabricate personal experiences", ALFRED_SYSTEM_INSTRUCTION)
        self.assertNotIn("Never mention you are an AI, a language model, or that you have limitations", ALFRED_SYSTEM_INSTRUCTION)

    def test_non_recall_chat_keeps_strict_cross_session_isolation(self) -> None:
        svc = MemoryService(db_path=self.temp_db)
        svc.add_message("user", "My secret draft topic is Project Xylon", session_id="s-other")

        normal_prompt = "Write a 2-line Python function to add two numbers."
        self.assertFalse(is_recall_query(normal_prompt))

        payload = llm_service._build_chat_payload(normal_prompt, session_id="s-isolated")
        sys_text = payload["systemInstruction"]["parts"][0]["text"]
        contents_text = str(payload["contents"])

        self.assertNotIn("Project Xylon", sys_text)
        self.assertNotIn("Project Xylon", contents_text)
        self.assertNotIn("VERIFIED PAST CONVERSATION MATCHES", sys_text)
        self.assertNotIn("time dilation", sys_text.lower())

    def test_regression_hinglish_science_topics_recall_and_project_a_scope(self) -> None:
        """Issue 1 regression: Hinglish topic-list recall must trigger grounding with Project A scope."""
        hinglish_q = "Maine tumse pehle kaun-kaun se science topics discuss kiye hain?"
        english_q = "What science topics have I discussed before?"

        self.assertTrue(
            is_recall_query(hinglish_q),
            "Hinglish topic-list recall query failed to trigger is_recall_query()",
        )
        self.assertTrue(is_recall_query(english_q))

        for prompt in (hinglish_q, english_q):
            payload = llm_service._build_chat_payload(prompt, session_id="chat-scope-check")
            sys_text = payload["systemInstruction"]["parts"][0]["text"]
            self.assertIn("MEMORY GROUNDING REPORT", sys_text)
            self.assertIn("MEMORY SCOPE:", sys_text)
            self.assertIn("Project A's SQLite database", sys_text)
            self.assertIn("not external ChatGPT", sys_text)
            self.assertIn("not an exhaustive history", sys_text)
            self.assertIn("SAMPLED USER QUESTIONS", sys_text)

    def test_normal_english_and_hinglish_chat_skips_cross_session_search(self) -> None:
        for normal in (
            "Explain time dilation in simple language.",
            "Mujhe Python FastAPI ke baare mein batao.",
        ):
            self.assertFalse(is_recall_query(normal))
            payload = llm_service._build_chat_payload(normal, session_id="chat-normal-check")
            sys_text = payload["systemInstruction"]["parts"][0]["text"]
            self.assertNotIn("VERIFIED PAST CONVERSATION MATCHES", sys_text)
            self.assertNotIn("MEMORY SCOPE:", sys_text)

    def test_regression_hinglish_connectors_excluded_and_scope_rule_present(self) -> None:
        """Issue 2 regression: Hinglish connectors must not pollute topic tokens and paraphrasing must stay strict."""
        svc = MemoryService(db_path=self.temp_db)
        res = svc.search_conversations(
            "Kya maine Earl Grey tea aur Batcave ke baare mein kabhi bataya tha?",
            exclude_session_id="chat-check",
            limit=5,
        )
        for noisy in ("aur", "ke", "mein"):
            self.assertNotIn(noisy, res["topic_tokens"])
        self.assertIn("do not embellish", ALFRED_SYSTEM_INSTRUCTION.lower())

    def test_generic_previous_conversation_recall_selects_latest_prior_user_message(self) -> None:
        """Generic previous-session recall phrases must retrieve the latest prior USER question, not assistant text."""
        fresh_db = Path(self._tmpdir.name) / "prev_session_test.db"
        db_mod.init_db(fresh_db)
        orig_svc_path = db_mod_ref_set(fresh_db)
        try:
            svc = MemoryService(db_path=fresh_db)
            svc.add_message("user", "Older question about SQLite", session_id="s-older")
            svc.add_message("model", "Older assistant reply about SQLite.", session_id="s-older")

            svc.add_message("user", "Explain gravity waves simply", session_id="s-latest-prior")
            svc.add_message(
                "model",
                "Gravity waves are ripples in spacetime fabric.",
                session_id="s-latest-prior",
            )

            # Active session also has a message that must be excluded from prior-session recall
            svc.add_message("user", "hii", session_id="s-active")

            prompts = [
                "Maine pichli baar kya poocha tha?",
                "Last time maine kya question poocha tha?",
                "Humari previous conversation mein kya baat hui thi?",
                "Maine tumse pehle kya poocha tha?",
            ]
            for q in prompts:
                with self.subTest(prompt=q):
                    self.assertTrue(is_recall_query(q))
                    payload = llm_service._build_chat_payload(q, session_id="s-active")
                    sys_text = payload["systemInstruction"]["parts"][0]["text"]
                    self.assertIn("LATEST PRIOR USER QUESTION", sys_text)
                    self.assertIn("Explain gravity waves simply", sys_text)
                    self.assertIn("session=s-latest-prior", sys_text)
                    self.assertNotIn("NO MATCHING RECORDS FOUND", sys_text)
                    self.assertNotIn("session=s-active", sys_text)

            # Empty prior sessions case
            empty_db = Path(self._tmpdir.name) / "empty_prior.db"
            db_mod.init_db(empty_db)
            db_mod_ref_set(empty_db)
            empty_payload = llm_service._build_chat_payload("Maine pichli baar kya poocha tha?", session_id="s-only")
            self.assertIn("NO PRIOR CONVERSATION RECORDS FOUND", empty_payload["systemInstruction"]["parts"][0]["text"])
        finally:
            db_mod_ref_set(self.temp_db)
            from src.app.memory.memory_service import memory_service
            memory_service.db_path = orig_svc_path


def db_mod_ref_set(temp_db: Path):
    from src.app.memory.memory_service import memory_service
    orig = memory_service.db_path
    db_mod.DB_PATH = temp_db
    memory_service.db_path = temp_db
    return orig


if __name__ == "__main__":
    unittest.main()
