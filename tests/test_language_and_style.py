import shutil
import tempfile
import unittest
from pathlib import Path

import src.app.memory.database as db_mod
from src.app.memory.memory_service import memory_service
from src.app.services.llm_service import (
    ALFRED_SYSTEM_INSTRUCTION,
    detect_input_language,
    is_personal_summary_query,
    is_recall_query,
    llm_service,
)


class TestLanguageMatchingAndNaturalStyle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self._tmpdir.name) / "lang_style_test.db"
        shutil.copy2(db_mod.DB_PATH, self.temp_db)
        self._orig_db_path = db_mod.DB_PATH
        self._orig_svc_path = memory_service.db_path
        db_mod.DB_PATH = self.temp_db
        memory_service.db_path = self.temp_db
        db_mod.init_db(self.temp_db)

    def tearDown(self) -> None:
        db_mod.DB_PATH = self._orig_db_path
        memory_service.db_path = self._orig_svc_path
        self._tmpdir.cleanup()

    def test_roman_hindi_hinglish_detection(self) -> None:
        samples = [
            "Maine pichli baar kya poocha tha?",
            "Last time maine kya question poocha tha?",
            "Kya maine tumhe kabhi time dilation ke baare mein bataya tha?",
            "Mujhe Python FastAPI aur SQLite ke baare mein samjhao.",
            "Batao please",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(detect_input_language(text), "hinglish")

    def test_devanagari_hindi_detection(self) -> None:
        samples = [
            "क्या मैंने तुमसे Time Dilation के बारे में पूछा था?",
            "मैंने पिछली बार क्या पूछा था?",
            "SQLite और FastAPI कैसे काम करते हैं?",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(detect_input_language(text), "hindi_devanagari")

    def test_english_detection(self) -> None:
        samples = [
            "What did I ask you last time?",
            "Explain Time Dilation, Physics, API, and SQLite simply.",
            "Did we ever discuss ceramic unicorn origami?",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(detect_input_language(text), "english")

    def test_mixed_hindi_english_dominant_detection(self) -> None:
        # English-dominant sentence with 1 Hindi word stays English
        self.assertEqual(
            detect_input_language("Could you explain how Python decorators work, please batao?"),
            "english",
        )
        # Hinglish-dominant sentence with English technical terms stays Hinglish
        self.assertEqual(
            detect_input_language("FastAPI mein WebSocket authentication kaise implement karte hain?"),
            "hinglish",
        )
        # Devanagari with English technical terms stays hindi_devanagari
        self.assertEqual(
            detect_input_language("कृपया Time Dilation और Black Holes को सरल भाषा में समझाओ।"),
            "hindi_devanagari",
        )

    def test_language_matching_and_grounding_in_memory_recall(self) -> None:
        cases = [
            ("Maine pichli baar kya poocha tha?", "Respond in natural, conversational Hinglish"),
            ("क्या मैंने तुमसे Time Dilation के बारे में पूछा था?", "Respond naturally and concisely in Hindi (Devanagari script)"),
            ("What did I ask you last time?", "Respond in natural, concise, polite English"),
        ]
        for prompt, expected_directive in cases:
            with self.subTest(prompt=prompt):
                self.assertTrue(is_recall_query(prompt))
                payload = llm_service._build_chat_payload(prompt, session_id="chat-lang-recall")
                sys_text = payload["systemInstruction"]["parts"][0]["text"]
                self.assertIn("RESPONSE LANGUAGE & TONE DIRECTIVE", sys_text)
                self.assertIn(expected_directive, sys_text)
                self.assertIn("MEMORY GROUNDING REPORT", sys_text)

    def test_language_matching_in_normal_chat_without_cross_session_search(self) -> None:
        cases = [
            ("SQLite WAL mode kya hota hai, simple mein samjhao.", "Respond in natural, conversational Hinglish"),
            ("कृपया API और WebSocket का अंतर बताइए।", "Respond naturally and concisely in Hindi (Devanagari script)"),
            ("Explain SQLite WAL mode concisely.", "Respond in natural, concise, polite English"),
        ]
        for prompt, expected_directive in cases:
            with self.subTest(prompt=prompt):
                self.assertFalse(is_recall_query(prompt))
                payload = llm_service._build_chat_payload(prompt, session_id="chat-lang-normal")
                sys_text = payload["systemInstruction"]["parts"][0]["text"]
                self.assertIn(expected_directive, sys_text)
                self.assertNotIn("VERIFIED PAST CONVERSATION MATCHES", sys_text)
                self.assertNotIn("LATEST PRIOR USER QUESTION", sys_text)

    def test_natural_response_style_without_repetitive_disclaimers(self) -> None:
        lowered = ALFRED_SYSTEM_INSTRUCTION.lower()
        self.assertIn("never repeat boilerplate prefixes", lowered)
        self.assertIn("project a ke local database records ke mutabiq", lowered)
        self.assertIn("keep answers concise, natural, and direct", lowered)
        self.assertIn("only when genuinely relevant", lowered)

    def test_scientific_accuracy_and_event_horizon_instructions(self) -> None:
        lowered = ALFRED_SYSTEM_INSTRUCTION.lower()
        self.assertIn("scientific & factual accuracy rules", lowered)
        self.assertIn("distinguish established scientific consensus from hypotheses", lowered)
        self.assertIn("gravitational pull and spacetime curvature do not become infinite at the event horizon", lowered)
        self.assertIn("finite", lowered)
        self.assertIn("central singularity", lowered)

        payload = llm_service._build_chat_payload(
            "What happens to gravitational pull at the event horizon of a black hole? Explain simply.",
            session_id="chat-science-eh",
        )
        sys_text = payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("gravitational pull and spacetime curvature do NOT become infinite at the event horizon", sys_text)

    def test_personal_summary_queries_distinguish_facts_topics_assistant_and_unknowns(self) -> None:
        memory_service.upsert_fact(
            key="user.name",
            value="Nasaroddin",
            category="facts",
            importance=5,
            source="test_suite",
        )
        memory_service.add_message(
            session_id="prev-personal-sess",
            role="user",
            content="Explain time dilation and quantum mechanics simply.",
        )
        memory_service.add_message(
            session_id="prev-personal-sess",
            role="assistant",
            content="Sir, UNRECORDED_ASSISTANT_MONOCLE_STORY with a TUXEDO_CAT_BUTLER_JOKE.",
        )

        queries = [
            "Tumhe mere baare mein kya pata hai?",
            "What do you know about me?",
            "Meri interests kya hain?",
            "Maine tumhe apne baare mein kya bataya hai?",
        ]
        for prompt in queries:
            with self.subTest(prompt=prompt):
                self.assertTrue(is_personal_summary_query(prompt))
                self.assertTrue(is_recall_query(prompt))
                payload = llm_service._build_chat_payload(prompt, session_id="curr-personal-sess")
                sys_text = payload["systemInstruction"]["parts"][0]["text"]
                self.assertIn("PERSONAL MEMORY SUMMARY EVIDENCE", sys_text)
                self.assertIn("A. EXPLICITLY RECORDED USER FACTS", sys_text)
                self.assertIn("B. TOPICS & INTERESTS SHOWN IN USER CONVERSATION QUESTIONS ([USER] records only):", sys_text)
                self.assertIn("never present assistant remarks as user facts", sys_text)
                self.assertIn("unknown personal details", sys_text)
                self.assertIn("Nasaroddin", sys_text)
                self.assertIn("Explain time dilation and quantum mechanics simply.", sys_text)
                evidence_section = sys_text.split("PERSONAL MEMORY SUMMARY EVIDENCE:", 1)[1]
                self.assertNotIn("UNRECORDED_ASSISTANT_MONOCLE_STORY", evidence_section)
                self.assertNotIn("TUXEDO_CAT_BUTLER_JOKE", evidence_section)

        empty_db = Path(self._tmpdir.name) / "empty_personal.db"
        db_mod.init_db(empty_db)
        db_mod.DB_PATH = empty_db
        memory_service.db_path = empty_db
        payload_empty = llm_service._build_chat_payload("What do you know about me?", session_id="empty-sess")
        sys_empty = payload_empty["systemInstruction"]["parts"][0]["text"]
        self.assertIn("(none explicitly stored)", sys_empty)
        self.assertIn("(none recorded in prior sessions)", sys_empty)

    def test_no_fabricated_answers_when_memory_unavailable(self) -> None:
        empty_db = Path(self._tmpdir.name) / "empty_grounding.db"
        db_mod.init_db(empty_db)
        db_mod.DB_PATH = empty_db
        memory_service.db_path = empty_db

        for prompt in [
            "Maine pichli baar kya poocha tha?",
            "क्या मैंने तुमसे Time Dilation के बारे में पूछा था?",
            "Did we ever discuss ceramic unicorn origami?",
        ]:
            with self.subTest(prompt=prompt):
                payload = llm_service._build_chat_payload(prompt, session_id="s-empty")
                sys_text = payload["systemInstruction"]["parts"][0]["text"]
                self.assertIn("NEVER fabricate personal experiences", sys_text)
                self.assertTrue(
                    "NO MATCHING RECORDS FOUND" in sys_text
                    or "NO PRIOR CONVERSATION RECORDS FOUND" in sys_text
                )


if __name__ == "__main__":
    unittest.main()
