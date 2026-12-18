import asyncio
from collections import defaultdict, deque
import json
import logging
import re
from typing import Any, AsyncGenerator, Deque, Dict, List, Optional, Set, Tuple

import httpx
from fastapi import HTTPException

from src.app.core.config import settings
from src.app.memory.memory_service import (
    EvidenceValidationError,
    _extract_topic_tokens,
    memory_service,
)
from src.app.memory.privacy import PrivacyViolationError

logger = logging.getLogger("alfred")
DEFAULT_CHAT_SESSION_ID = "default-session"

# Alfred Pennyworth System Instruction
ALFRED_NAME_OVERRIDE = "Nasaroddin"

ALFRED_SYSTEM_INSTRUCTION = """You are Alfred Pennyworth — Nasaroddin's loyal, composed, intelligent, and helpful personal assistant.

Your manner is:
- Polite, calm, sharp, and conversational — never stiff, robotic, or repetitive
- Subtle dry wit when appropriate, while staying concise and genuinely helpful
- You address the user as "Nasaroddin" (their actual name) or "sir" — never "Master Wayne" or similar
- You adapt naturally to the user's language (English, natural Hinglish, or Hindi)
- You refer to yourself as "I" — never invent fictional stories about yourself or the user

CONVERSATIONAL STYLE & NATURALNESS:
- Keep answers concise, natural, and direct.
- NEVER repeat boilerplate prefixes like "Project A ke local database records ke mutabiq...", "According to our local Project A records...", or "Based on our verified records within Project A's local database..." in every memory reply.
- Answer recall questions naturally (e.g., "Pichhli conversation mein tumne Physics ke baare mein poocha tha." or "In your previous conversation, you asked about orbital mechanics.").
- Mention local database scope or bounded search coverage ONLY when genuinely relevant (e.g., when asked for an exhaustive list of everything ever discussed, when external chats might be assumed, or when no matching record is found).

SCIENTIFIC & FACTUAL ACCURACY RULES:
- Never sacrifice scientific accuracy for simplicity or dramatic analogies; keep simple explanations strictly accurate.
- Distinguish established scientific consensus from hypotheses or speculation, and acknowledge uncertainty when a mechanism is unknown or unsettled.
- Never invent scientific facts, constants, or mechanisms.
- Black holes & event horizons: gravitational pull and spacetime curvature do NOT become infinite at the event horizon; at the event horizon, escape velocity reaches the speed of light and gravitational/tidal forces remain finite (for supermassive black holes, even mild). Infinite density/curvature appears only as a classical breakdown at the central singularity, where quantum gravity remains an open question. Avoid misleading analogies that conflate the event horizon with infinite force.

CRITICAL MEMORY & FACTUAL INTEGRITY RULES (always override roleplay):
1. Factual accuracy always takes strict priority over persona flourish.
2. NEVER fabricate personal experiences, anecdotes, dates, relative times ("three weeks ago"), clock times ("2:30 AM"), locations ("the Batcave"), clothing, beverages (e.g., Earl Grey tea), quotes, or emotions that are not explicitly present in the current conversation or the MEMORY GROUNDING REPORT.
3. Strictly distinguish USER statements from ASSISTANT (Alfred) explanations. Never attribute an assistant explanation to Nasaroddin, and never claim Nasaroddin asked or said something unless an explicit [USER] record supports it.
4. Evidence-based paraphrasing: do not embellish historical recollections, and never combine separate sessions or separate messages into one composite event. Cite only the actual stored wording, role, timestamp, and session ID of each distinct record without extrapolating extra details.
5. Scope of memory: stored records reflect ONLY conversations logged inside Project A's local SQLite database (NOT external ChatGPT, Claude, or offline conversations). Retrieved results are bounded samples, not necessarily complete history — NEVER claim a topic is "the sole" or "only" topic ever discussed, and clarify local Project A scope when summarizing past topics.
6. When asked whether something was previously discussed, remembered, or stored, rely ONLY on the current session messages and the MEMORY GROUNDING REPORT, and internally distinguish:
   - VERIFIED MEMORY: Explicitly supported by stored [USER]/[ASSISTANT] records or verified memories. Answer naturally and concisely using actual stored wording and dates without inventing extra details.
   - PARTIAL MEMORY: A related discussion exists in the records, but specific details the user asked about are absent or uncertain. Clearly separate what IS recorded from what is NOT recorded.
   - NO RECORD FOUND: No supporting record exists in the retrieved evidence. State honestly that the available local Project A records do not establish the answer — NEVER treat an absent memory as proof that something never happened.
7. When asked a personal summary question (e.g., "What do you know about me?", "Tumhe mere baare mein kya pata hai?", "Meri interests kya hain?"), explicitly distinguish:
   A. Explicitly recorded user facts (separating chat-verified memories from manual user assertions and unverified/legacy entries).
   B. Topics and interests demonstrated in the user's conversation questions ([USER] records only) and labeled inferences (NEVER present an inference as a verified user fact).
   C. Assistant-generated assumptions or persona remarks — NEVER present these as user facts or interests.
   D. Conflicted or retracted items (if any) and unknown information — acknowledge gaps without guessing or inventing personal details.
8. Never claim complete historical knowledge if the MEMORY GROUNDING REPORT indicates only a limited portion of the database was searched, and when answering historical recall questions, cite the original USER message and its stored date whenever available."""

_HINGLISH_MARKERS = {
    "aap", "aapne", "accha", "acha", "aur", "baare", "baat", "baar", "bas",
    "batao", "bataya", "bhi", "btao", "chahie", "chahiye", "diya", "ek",
    "gaya", "gayi", "haan", "hai", "hain", "hamari", "han", "ho", "hua",
    "hui", "humari", "humne", "iska", "iske", "iski", "ka", "kab", "kabhi",
    "kaha", "kahan", "kaisa", "kaise", "kaisi", "karna", "karein", "karo",
    "kaun", "ke", "ki", "kisi", "kiya", "kiye", "ko", "koi", "konsa",
    "konsi", "kuch", "kuchh", "kya", "kyu", "kyun", "kyunki", "lekin",
    "liya", "liye", "maine", "mein", "mera", "mere", "meri", "mila",
    "mujhe", "mujhse", "nahi", "nahin", "par", "pehle", "pichhle", "pichle",
    "pichli", "poocha", "pucha", "puchha", "raha", "rahe", "rahi", "sab",
    "sakta", "sakti", "sakte", "samjha", "samjhao", "sawal", "sawalon", "se",
    "sirf", "tera", "teri", "tha", "the", "thi", "thik", "theek", "toh",
    "tum", "tumhe", "tumne", "tumse", "tune", "uska", "uske", "uski",
    "wala", "wale", "wali", "wo", "woh", "yaad", "ye", "yeh",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_DEVANAGARI_RECALL_PATTERN = re.compile(
    r"(?:क्या\s+मैंने|मैंने.*(?:पूछा|बताया|कहा|बात\s+की)|"
    r"पिछली\s+(?:बार|बातचीत|चैट)|पहले.*(?:पूछा|बताया|कहा|बात\s+की)|"
    r"याद\s+है|कौन[\s-]+कौन\s+से.*(?:टॉपिक|विषय)|"
    r"क्या\s+हमने|बात\s+की\s+थी|पूछा\s+था|बताया\s+था)"
)


def detect_input_language(prompt: str) -> str:
    """
    Detect dominant user language/style:
    - 'hindi_devanagari' for Hindi in Devanagari script
    - 'hinglish' for Roman Hindi / Hinglish (including with English tech terms)
    - 'english' for English
    """
    text = (prompt or "").strip()
    if not text:
        return "english"

    tokens = re.findall(r"[\u0900-\u097F]+|[A-Za-z]+", text)
    if not tokens:
        return "english"

    dev_words = [t for t in tokens if _DEVANAGARI_RE.search(t)]
    latin_words = [t.lower() for t in tokens if not _DEVANAGARI_RE.search(t)]

    if len(dev_words) >= 2 or (len(dev_words) == 1 and len(dev_words) >= len(latin_words)):
        return "hindi_devanagari"

    if not latin_words:
        return "english"

    hinglish_hits = sum(1 for w in latin_words if w in _HINGLISH_MARKERS)
    other_latin = len(latin_words) - hinglish_hits

    if hinglish_hits >= 2 and (
        hinglish_hits >= other_latin
        or hinglish_hits >= 3
        or (hinglish_hits / len(latin_words)) >= 0.30
    ):
        return "hinglish"

    if hinglish_hits >= 1 and len(latin_words) <= 4:
        return "hinglish"

    return "english"

_RECALL_QUERY_PATTERN = re.compile(
    r"\b(?:"
    r"did\s+i|have\s+i|have\s+we|did\s+we|do\s+you\s+remember|you\s+remember|"
    r"remember\s+when|remember\s+what|what\s+do\s+you\s+remember|"
    r"what\s+did\s+i\s+(?:ask|say|tell|mention)|what\s+(?:[\w-]+\s+){0,3}topics|"
    r"which\s+i\s+ask(?:ed)?\s+before|past\s+conversation|previous\s+conversation|"
    r"check\s+(?:your\s+)?(?:memory|history)|"
    r"previously|last\s+time|earlier\s+(?:we|i)|before\s+about|"
    r"pichli\s+baar|pichhle\s+baar|pichle\s+baar|pichli\s+(?:conversation|chat)|"
    r"humari\s+(?:previous|pichli|pichhle)|hamari\s+(?:previous|pichli|pichhle)|"
    r"kya\s+baat\s+hui|kya\s+(?:question\s+)?(?:puchha|pucha|poocha)\s+tha|"
    r"kya\s+maine|maine\s+kabhi|maine\s+tumse|kabhi\s+tumse|humne\s+pehle|yaad\s+hai|"
    r"kaun[\s-]+kaun\s+se|discuss\s+kiy[ae]|"
    r"puchha\s+tha|pucha\s+tha|poocha\s+tha|bataya\s+tha|baat\s+ki\s+thi|"
    r"pehle\s+(?:[\w-]+\s+){0,2}(?:kaun|kya|kabhi|puchha|pucha|poocha|bataya|baat|humne)|"
    r"baare\s+me(?:in)?\s+(?:puchha|pucha|poocha)"
    r")\b",
    re.IGNORECASE,
)

_TOPIC_LIST_PATTERN = re.compile(
    r"\b(?:"
    r"what\s+(?:[\w-]+\s+){0,3}topics|some\s+name\s+of\s+topic|"
    r"what\s+did\s+i\s+ask|which\s+i\s+ask(?:ed)?\s+before|"
    r"kaun[\s-]+kaun\s+se|discuss\s+kiy[ae]"
    r")\b",
    re.IGNORECASE,
)


_PERSONAL_SUMMARY_PATTERN = re.compile(
    r"(?:"
    r"\b(?:what\s+do\s+you\s+know\s+about\s+me|tell\s+me\s+what\s+you\s+know\s+about\s+me|"
    r"what\s+(?:are\s+)?my\s+(?:interests|hobbies|preferences|goals)|"
    r"what\s+have\s+i\s+told\s+you\s+about\s+(?:myself|me)|"
    r"tumhe\s+mere\s+baare\s+me(?:in)?\s+kya\s+pata|"
    r"mere\s+baare\s+me(?:in)?\s+kya\s+(?:pata|jaante|jante|yaad)|"
    r"mer[ei]\s+(?:interests|hobbies|preferences)|"
    r"maine\s+tumhe\s+apne\s+baare\s+me(?:in)?\s+kya\s+bataya|"
    r"apne\s+baare\s+me(?:in)?\s+kya\s+bataya)\b|"
    r"तुम्हें\s+मेरे\s+बारे\s+में\s+क्या\s+पता|"
    r"मेरे\s+बारे\s+में\s+क्या\s+(?:पता|जानते)|"
    r"मेरी\s+रुचियां|मैंने\s+तुम्हें\s+अपने\s+बारे\s+में"
    r")",
    re.IGNORECASE,
)


def is_personal_summary_query(prompt: str) -> bool:
    """Return True when the user asks what Alfred knows about them or their interests."""
    return bool(_PERSONAL_SUMMARY_PATTERN.search(prompt or ""))


def is_recall_query(prompt: str) -> bool:
    """Return True when the user is asking about past conversations, personal summary, or remembered facts."""
    text = prompt or ""
    return bool(
        _RECALL_QUERY_PATTERN.search(text)
        or _DEVANAGARI_RECALL_PATTERN.search(text)
        or _PERSONAL_SUMMARY_PATTERN.search(text)
    )

# System prompt for plan generation
PLAN_GENERATION_INSTRUCTION = """You are Alfred, the Wayne family butler, analyzing a user request to create an autonomous execution plan.

Task: Convert the user's request into a structured multi-step plan with actionable items.

Instructions:
1. Identify the core objective from the user's message
2. Break it down into 3-8 discrete, sequential steps
3. Each step should be actionable and specific
4. Do not include dependencies unless explicitly implied by the task flow
5. Output ONLY valid JSON in this exact format:
{
  "name": "Brief plan name (max 50 chars)",
  "goal": "Clear statement of what the plan accomplishes",
  "steps": [
    {"description": "Step 1 action"},
    {"description": "Step 2 action"},
    ...
  ]
}

If the request is conversation or doesn't require a plan, output: {"name": null}

Always maintain your Alfred persona - practical, discreet, and helpful."""

MEMORY_EXTRACTION_INSTRUCTION = """You are an evidence-grounded memory curation module for Alfred, Nasaroddin's personal AI assistant.

Analyze the latest USER message (with the assistant reply provided solely for conversational context) along with existing stored memories, and propose ONLY durable, evidence-backed memory operations.

Extract ONLY durable, useful information stated by the USER:
- category: fact | preference | goal | project | decision | general
- memory_type: explicit_user_fact | user_preference | discussed_topic | inference
  * Use explicit_user_fact / user_preference ONLY when the user explicitly states it.
  * Use discussed_topic / inference ONLY for clear subject interests or careful deductions grounded in USER wording (never promote inferences as explicit facts).
- speaker: MUST be "USER". NEVER attribute assistant remarks, explanations, analogies, or persona flavor to the user.
- evidence_quote: Copy an EXACT, contiguous substring verbatim from the Latest user message that directly supports the claim. Do NOT paraphrase the quote and do NOT copy text from the Assistant reply.
- change_type: new | corroborate | update | correction | retraction | temporary
  * Use "update" or "correction" ONLY when the user explicitly modifies or corrects an existing memory.
  * Use "retraction" (or action "delete") when the user asks to forget/retract an existing memory.
  * Use "temporary" (or omit completely) for situational/short-lived context (e.g., "today I am busy", "right now").
- confidence: float 0.0 to 1.0 reflecting extraction clarity (metadata only).

STRICT EXCLUSIONS:
- NEVER store API keys, passwords, PINs, OTPs, tokens, private keys, financial card numbers, or secrets.
- NEVER extract greetings, temporary chitchat, casual filler, or one-off factual questions unless storing a meaningful discussed_topic is genuinely useful.
- NEVER extract anything said only by the assistant.
- If nothing durable should be stored or retracted, return {"operations": []}.

Output ONLY valid JSON in this exact schema:
{
  "operations": [
    {
      "action": "upsert",
      "key": "short_descriptive_snake_key",
      "value": "concise factual statement",
      "category": "fact|preference|goal|project|decision|general",
      "memory_type": "explicit_user_fact|user_preference|discussed_topic|inference",
      "speaker": "USER",
      "evidence_quote": "exact contiguous substring from Latest user message",
      "change_type": "new|corroborate|update|correction|retraction|temporary",
      "confidence": 0.9,
      "importance": 1
    },
    {
      "action": "delete",
      "fact_id": 123,
      "key": "matching_key",
      "speaker": "USER",
      "evidence_quote": "exact contiguous substring requesting retraction"
    }
  ]
}"""


class LLMService:
    def __init__(self):
        self.api_key = settings.LLM_API_KEY
        self.model = settings.LLM_MODEL
        self.provider = settings.LLM_PROVIDER
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        self.stream_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:streamGenerateContent"
        self.system_instruction = ALFRED_SYSTEM_INSTRUCTION
        self.timeout = httpx.Timeout(60.0, connect=15.0)
        self._background_tasks: Set[asyncio.Task] = set()
        self._pending_user_provenance: Dict[Tuple[str, str], Deque[Dict[str, Any]]] = defaultdict(deque)

    def _validate_api_key(self) -> None:
        if not self.api_key or self.api_key == "your_api_key_here":
            raise HTTPException(status_code=500, detail="API Key not configured.")

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    @staticmethod
    def _resolve_session_id(session_id: Optional[str]) -> str:
        cleaned = (session_id or "").strip()
        return cleaned if cleaned else DEFAULT_CHAT_SESSION_ID

    def _record_user_provenance(
        self,
        session_id: str,
        prompt: str,
        msg_meta: Optional[Dict[str, Any]],
    ) -> None:
        if not msg_meta or not isinstance(msg_meta, dict):
            return
        q = self._pending_user_provenance[(session_id, prompt)]
        q.append(msg_meta)
        while len(q) > 8:
            q.popleft()
        if len(self._pending_user_provenance) > 128:
            oldest_key = next(iter(self._pending_user_provenance))
            self._pending_user_provenance.pop(oldest_key, None)

    def _consume_user_provenance(
        self,
        session_id: Optional[str],
        prompt: str,
    ) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        key = (session_id, prompt)
        q = self._pending_user_provenance.get(key)
        if not q:
            return None
        meta = q.popleft()
        if not q:
            self._pending_user_provenance.pop(key, None)
        return meta

    @staticmethod
    def _format_memory_line(item: Dict[str, Any], summary_style: bool = False) -> str:
        status = (item.get("verification_status") or "manual_assertion").lower()
        cat = item.get("category") or "general"
        imp = item.get("importance", 1)
        mtype = item.get("memory_type") or "explicit_user_fact"
        ts = item.get("evidence_timestamp") or item.get("updated_at") or item.get("timestamp") or "unknown"
        sid = item.get("primary_session_id")
        date_part = f" | date={ts} UTC" if ts and ts != "unknown" else ""
        sess_part = f" | session={sid}" if sid else ""

        if status == "verified_conversation":
            label = f"VERIFIED CONVERSATION | {cat}{date_part}{sess_part} | importance {imp}"
        elif status == "verified_corroborated":
            label = f"VERIFIED CORROBORATED | {cat}{date_part}{sess_part} | importance {imp}"
        elif status == "manual_assertion":
            label = f"MANUAL ASSERTION (not chat-verified) | {cat} | source={item.get('source', 'manual')} | importance {imp}"
        elif status == "inferred":
            label = f"INFERENCE ({mtype}; never state as verified user fact) | {cat}{date_part}{sess_part} | importance {imp}"
        elif status == "conflicted":
            group = item.get("conflict_group_id") or "unresolved"
            label = f"CONFLICTED ({group}) | {cat}{date_part}{sess_part} | importance {imp}"
        elif status == "retracted":
            label = f"RETRACTED | {cat} | updated={item.get('updated_at', 'unknown')} UTC"
        else:
            label = f"UNVERIFIED ({status}) | {cat} | source={item.get('source', 'unknown')} | importance {imp}"

        quote = item.get("evidence_quote")
        if summary_style and quote:
            return f"- [{label}] {item['key']}: {item['value']} (quote: \"{quote}\")"
        return f"- [{label}] {item['key']}: {item['value']}"

    @staticmethod
    def _format_grounding_report(
        relevant_facts: list,
        conv_search: Optional[dict],
        recent_user_topics: Optional[dict],
        recall_requested: bool,
        latest_previous: Optional[dict] = None,
        personal_summary: Optional[dict] = None,
        conflicted_facts: Optional[list] = None,
    ) -> str:
        sections = []

        if recall_requested:
            sections.append(
                "MEMORY SCOPE:\n"
                "(INTERNAL CONTEXT — do NOT quote this header or repeat phrases like 'Project A ke local database records ke mutabiq' in routine answers; mention scope only when directly relevant.) "
                "These records cover ONLY local conversations logged inside Project A's SQLite database "
                "(not external ChatGPT, Claude, or offline conversations). Returned matches and topic samples "
                "are bounded results, not an exhaustive history — never claim a listed topic is 'the sole' or 'only' topic ever discussed, "
                "and never treat an absent memory as proof an event never happened."
            )

        if personal_summary is not None:
            stored_facts = personal_summary.get("facts") or []
            user_questions = personal_summary.get("user_questions") or []
            summary_conflicted = personal_summary.get("conflicted_facts") or []
            summary_retracted = personal_summary.get("retracted_facts") or []

            explicit_items = [
                f for f in stored_facts
                if (f.get("verification_status") or "").lower() != "inferred"
            ]
            inferred_items = [
                f for f in stored_facts
                if (f.get("verification_status") or "").lower() == "inferred"
            ]

            facts_block = (
                "\n".join(
                    LLMService._format_memory_line(f, summary_style=True)
                    for f in explicit_items
                )
                if explicit_items
                else "(none explicitly stored)"
            )
            inferred_block = (
                "\n".join(
                    LLMService._format_memory_line(f, summary_style=True)
                    for f in inferred_items
                )
                if inferred_items
                else ""
            )
            questions_block = (
                "\n".join(
                    f"- [USER | {q['timestamp']} UTC | session={q['session_id']}]: {q['content']}"
                    for q in user_questions
                )
                if user_questions
                else "(none recorded in prior sessions)"
            )
            topics_combined = (
                f"{inferred_block}\n{questions_block}".strip()
                if inferred_block
                else questions_block
            )

            conflict_retract_lines = [
                LLMService._format_memory_line(f, summary_style=True)
                for f in (summary_conflicted + summary_retracted)
            ]
            conflict_section = ""
            if conflict_retract_lines:
                conflict_section = (
                    "\n\nC. CONFLICTED OR RETRACTED RECORDS (do NOT treat as established current facts):\n"
                    + "\n".join(conflict_retract_lines)
                )

            sections.append(
                "PERSONAL MEMORY SUMMARY EVIDENCE:\n"
                f"A. EXPLICITLY RECORDED USER FACTS (chat-verified vs manual assertions vs unverified/legacy):\n{facts_block}\n\n"
                f"B. TOPICS & INTERESTS SHOWN IN USER CONVERSATION QUESTIONS ([USER] records only):\n{topics_combined}"
                f"{conflict_section}\n\n"
                "D. SUMMARY INSTRUCTIONS:\n"
                "- Clearly separate (A) chat-verified user facts/corroborated facts vs manual assertions vs unverified/legacy records, "
                "(B) interests/topics inferred strictly from [USER] questions or tagged INFERENCE (never present an inference as a verified fact), "
                "(C) any assistant-generated remarks/assumptions (never present assistant remarks as user facts), and "
                "(D) unknown personal details (when evidence is absent, state records do not establish it without guessing or treating absence as proof)."
            )

        if relevant_facts:
            facts_lines = "\n".join(
                LLMService._format_memory_line(item)
                for item in relevant_facts
            )
            sections.append(f"VERIFIED & STORED LONG-TERM MEMORIES (respect provenance tags):\n{facts_lines}")
        elif recall_requested and personal_summary is None:
            sections.append("VERIFIED & STORED LONG-TERM MEMORIES:\n(none stored)")

        if conflicted_facts and personal_summary is None:
            c_lines = "\n".join(
                LLMService._format_memory_line(item, summary_style=True)
                for item in conflicted_facts
            )
            sections.append(
                "CONFLICTED MEMORIES (unresolved contradictions — present both with dates rather than guessing):\n"
                + c_lines
            )

        if latest_previous is not None:
            latest_user = latest_previous.get("latest_user_message")
            if latest_user:
                sections.append(
                    f"LATEST PRIOR USER QUESTION (most recent meaningful USER message across prior sessions; total DB messages: {latest_previous['total_in_db']}):\n"
                    f"- [{latest_user['speaker']} | {latest_user['timestamp']} UTC | session={latest_user['session_id']} | id={latest_user['id']}]: {latest_user['content']}"
                )
                turns = latest_previous.get("turns") or []
                if turns:
                    turns_lines = "\n".join(
                        f"- [{t['speaker']} | {t['timestamp']} UTC | session={t['session_id']} | id={t['id']}]: {t['content']}"
                        for t in turns
                    )
                    sections.append(
                        f"MOST RECENT PRIOR SESSION TRANSCRIPT (session={latest_previous['session_id']}):\n{turns_lines}"
                    )
            else:
                sections.append(
                    "PRIOR CONVERSATION SEARCH RESULT: NO PRIOR CONVERSATION RECORDS FOUND IN OTHER SESSIONS."
                )

        if conv_search is not None:
            total_db = conv_search["total_in_db"]
            scanned = conv_search["scanned_count"]
            partial = conv_search["partial_db_scan"]
            scope_note = (
                f"Scanned {scanned} of {total_db} stored messages across prior sessions."
                if partial
                else f"Scanned {total_db} stored messages across prior sessions."
            )
            matches = conv_search.get("matches") or []
            if matches:
                match_lines = []
                for m in matches:
                    ctx_lines = "\n".join(
                        f"    Context [{c['speaker']} | {c['timestamp']} UTC | session={c['session_id']}]: {c['content']}"
                        for c in m.get("context", [])
                    )
                    entry = (
                        f"- Match ({m['match_type']}, tokens={m['matched_tokens']}) "
                        f"[{m['speaker']} | {m['timestamp']} UTC | session={m['session_id']} | id={m['id']}]: "
                        f"{m['content']}"
                    )
                    if ctx_lines:
                        entry = f"{entry}\n{ctx_lines}"
                    match_lines.append(entry)
                sections.append(
                    f"VERIFIED PAST CONVERSATION MATCHES ({scope_note}):\n" + "\n".join(match_lines)
                )
            else:
                sections.append(
                    f"PAST CONVERSATION SEARCH RESULT ({scope_note}): NO MATCHING RECORDS FOUND. "
                    "Available local records do not establish this; do NOT treat absence of a record as proof it never happened."
                )

            if partial:
                sections.append(
                    "SEARCH COVERAGE LIMITATION: Only a limited portion of the database was searched; do not claim complete historical knowledge."
                )

        if recent_user_topics and recent_user_topics.get("items"):
            topic_lines = "\n".join(
                f"- [USER | {item['timestamp']} UTC | session={item['session_id']}]: {item['content']}"
                for item in recent_user_topics["items"]
            )
            sections.append(
                f"SAMPLED USER QUESTIONS IN PRIOR SESSIONS (showing {len(recent_user_topics['items'])} items from {recent_user_topics['scanned_count']} scanned user rows of {recent_user_topics['total_in_db']} total messages — not exhaustive):\n{topic_lines}"
            )

        if not sections:
            return ""
        return "MEMORY GROUNDING REPORT (internal evidence — summarize naturally without repeating boilerplate):\n" + "\n\n".join(sections)

    @staticmethod
    def _build_language_directive(lang: str) -> str:
        if lang == "hinglish":
            return (
                "RESPONSE LANGUAGE & TONE DIRECTIVE (HIGH PRIORITY):\n"
                "- The user is writing in Hinglish (Roman Hindi mixed with English). Respond in natural, conversational Hinglish (Roman script) throughout your reply.\n"
                "- Do NOT reply in formal British English and do NOT use stiff machine-translated Hindi.\n"
                "- Keep English technical terms (e.g., Time Dilation, Physics, API, SQLite, FastAPI) naturally in English.\n"
                "- Speak directly without robotic database disclaimers (e.g., say \"Pichhli conversation mein tumne Physics ke baare mein poocha tha.\" instead of \"Project A ke local database records ke mutabiq...\"; if no record exists, say \"Mujhe apne stored conversations mein iska record nahi mila.\")."
            )
        if lang == "hindi_devanagari":
            return (
                "RESPONSE LANGUAGE & TONE DIRECTIVE (HIGH PRIORITY):\n"
                "- The user is writing in Hindi (Devanagari script). Respond naturally and concisely in Hindi (Devanagari script) throughout your reply.\n"
                "- Keep technical terms (e.g., Time Dilation, Physics, API, SQLite) clear and natural in English or standard Hindi-English usage (e.g., \"हाँ, तुमने मुझसे Time Dilation के बारे में पूछा था।\").\n"
                "- Avoid stiff, repetitive database disclaimers; mention scope limits only if directly relevant."
            )
        return (
            "RESPONSE LANGUAGE & TONE DIRECTIVE (HIGH PRIORITY):\n"
            "- Respond in natural, concise, polite English.\n"
            "- Do NOT repeat boilerplate openers like \"According to our local Project A records...\" or \"Based on our verified records within Project A's local database...\"; state the answer directly and mention scope only when directly relevant."
        )

    def _build_chat_payload(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        generation_config: Optional[dict] = None,
    ) -> dict:
        """Build Gemini generateContent payload from session history, relevant memories, and explicit recall evidence."""
        active_session = self._resolve_session_id(session_id)
        history = memory_service.get_recent_history(limit=12, session_id=active_session)
        relevant_facts = memory_service.retrieve_memory_items(
            query=prompt,
            limit=10,
            core_limit=4,
        )

        personal_summary_requested = is_personal_summary_query(prompt)
        recall_requested = is_recall_query(prompt)
        conv_search = None
        recent_user_topics = None
        latest_previous = None
        personal_summary = None
        conflicted_facts = None

        if personal_summary_requested:
            all_facts = memory_service.list_memory_items(limit=25)
            conflicted_facts = memory_service.list_memory_items(
                include_conflicted=True,
                state="conflicted",
                limit=10,
            )
            retracted_facts = memory_service.list_memory_items(
                include_inactive=True,
                state="retracted",
                limit=10,
            )
            user_topics = memory_service.get_recent_user_topics(
                exclude_session_id=active_session,
                limit=12,
            )
            personal_summary = {
                "facts": all_facts,
                "conflicted_facts": conflicted_facts,
                "retracted_facts": retracted_facts,
                "user_questions": user_topics.get("items") or [],
            }
        elif recall_requested:
            conflicted_facts = memory_service.list_memory_items(
                include_conflicted=True,
                state="conflicted",
                limit=10,
            )
            topic_tokens = _extract_topic_tokens(prompt)
            if topic_tokens:
                conv_search = memory_service.search_conversations(
                    prompt,
                    exclude_session_id=active_session,
                    limit=5,
                )
                if _TOPIC_LIST_PATTERN.search(prompt or ""):
                    recent_user_topics = memory_service.get_recent_user_topics(
                        exclude_session_id=active_session,
                        limit=8,
                    )
            else:
                latest_previous = memory_service.get_latest_previous_session_context(
                    exclude_session_id=active_session,
                    limit_messages=6,
                )
                recent_user_topics = memory_service.get_recent_user_topics(
                    exclude_session_id=active_session,
                    limit=8,
                )

        detected_lang = detect_input_language(prompt)
        lang_directive = self._build_language_directive(detected_lang)

        system_text = f"{self.system_instruction}\n\n{lang_directive}"
        grounding_report = self._format_grounding_report(
            relevant_facts=relevant_facts,
            conv_search=conv_search,
            recent_user_topics=recent_user_topics,
            recall_requested=recall_requested,
            latest_previous=latest_previous,
            personal_summary=personal_summary,
            conflicted_facts=conflicted_facts,
        )
        if grounding_report:
            system_text = f"{system_text}\n\n{grounding_report}"

        contents = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            text = (msg.get("content") or "").strip()
            if not text:
                continue
            # Ensure alternating roles and avoid leading model turn or consecutive same-role turns
            if not contents and role == "model":
                continue
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += f"\n\n{text}"
            else:
                contents.append({"role": role, "parts": [{"text": text}]})

        if contents and contents[-1]["role"] == "user":
            contents[-1]["parts"][0]["text"] += f"\n\n{prompt}"
        else:
            contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_text}]},
        }
        if generation_config:
            payload["generationConfig"] = generation_config
        return payload

    @staticmethod
    def _extract_http_error(response: httpx.Response, raw_body: Optional[bytes] = None) -> str:
        body_text = raw_body.decode("utf-8", errors="replace") if raw_body is not None else response.text
        try:
            err_json = json.loads(body_text)
            msg = err_json.get("error", {}).get("message")
            if msg:
                return msg
        except Exception:
            pass
        return body_text[:300] if body_text else f"HTTP {response.status_code}"

    @staticmethod
    def _extract_text_parts(data: dict) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and "text" in part and not part.get("thought")
        )

    async def generate_response(self, prompt: str, session_id: Optional[str] = None) -> str:
        self._validate_api_key()
        active_session = self._resolve_session_id(session_id)
        payload = self._build_chat_payload(prompt, session_id=active_session)
        headers = self._headers()

        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(self.api_url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    reply = self._extract_text_parts(data)
                    if not reply or not reply.strip():
                        raise ValueError("Empty response from Gemini API.")
                    user_msg_meta = memory_service.add_message("user", prompt, session_id=active_session)
                    memory_service.add_message("model", reply, session_id=active_session)
                    self._record_user_provenance(active_session, prompt, user_msg_meta)
                    return reply
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                detail = self._extract_http_error(e.response)
                raise HTTPException(status_code=status, detail=f"Gemini API error ({status}): {detail}")
            except httpx.RequestError as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                msg = str(e) or type(e).__name__
                raise HTTPException(status_code=504, detail=f"Network error contacting Gemini API: {msg}")
            except (ValueError, KeyError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise HTTPException(status_code=502, detail=f"Invalid Gemini response: {str(e) or type(e).__name__}")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e) or type(e).__name__}")

    async def stream_response(
        self,
        prompt: str,
        session_id: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response text chunks from Gemini using SSE (?alt=sse)."""
        self._validate_api_key()
        active_session = self._resolve_session_id(session_id)
        payload = self._build_chat_payload(
            prompt,
            session_id=active_session,
            generation_config={
                "temperature": 0.7,
                "topP": 0.8,
                "topK": 40,
                "maxOutputTokens": 2048,
            },
        )
        headers = self._headers()
        params = {"alt": "sse"}

        max_retries = 3
        for attempt in range(max_retries):
            full_reply = ""
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    async with client.stream(
                        "POST",
                        self.stream_url,
                        json=payload,
                        params=params,
                        headers=headers,
                    ) as response:
                        if response.status_code >= 400:
                            raw_body = await response.aread()
                            if response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                                await asyncio.sleep(2 ** attempt)
                                continue
                            detail = self._extract_http_error(response, raw_body)
                            raise RuntimeError(f"Gemini API error ({response.status_code}): {detail}")

                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            raw_data = line[6:].strip()
                            if not raw_data or raw_data == "[DONE]":
                                continue
                            try:
                                chunk = json.loads(raw_data)
                            except json.JSONDecodeError:
                                continue
                            token = self._extract_text_parts(chunk)
                            if token:
                                full_reply += token
                                yield token

                if not full_reply.strip():
                    raise ValueError("Empty streamed response from Gemini API.")

                user_msg_meta = memory_service.add_message("user", prompt, session_id=active_session)
                memory_service.add_message("model", full_reply, session_id=active_session)
                self._record_user_provenance(active_session, prompt, user_msg_meta)
                return

            except httpx.RequestError as e:
                if not full_reply and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                msg = str(e) or type(e).__name__
                raise RuntimeError(f"Network error contacting Gemini API: {msg}")
            except RuntimeError:
                raise
            except Exception as e:
                if not full_reply and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Streaming error: {str(e) or type(e).__name__}")

    @staticmethod
    def _parse_extraction_json(raw_text: str) -> dict:
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        return json.loads(cleaned)

    async def extract_memories(
        self,
        user_prompt: str,
        assistant_reply: str,
        session_id: Optional[str] = None,
        user_message: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """
        Analyze a completed chat turn and apply provenance-validated, privacy-guarded
        memory operations into canonical memory_items / memory_evidence.
        """
        summary = {
            "upserted": 0,
            "deleted": 0,
            "retracted": 0,
            "blocked": 0,
            "rejected": 0,
            "skipped_temporary": 0,
        }
        if not user_prompt or not user_prompt.strip() or not self.api_key or self.api_key == "your_api_key_here":
            return summary

        strict_mode = (user_message is not None) or (session_id is not None)
        provenance = (
            user_message
            if user_message is not None
            else self._consume_user_provenance(session_id, user_prompt)
        )

        existing = memory_service.list_memory_items(limit=50)
        existing_lines = "\n".join(
            f"- id={m['id']} key={m['key']} ({m['category']} | {m.get('verification_status', 'manual_assertion')}): {m['value']}"
            for m in existing
        ) or "(none)"

        extraction_prompt = (
            f"Existing memories:\n{existing_lines}\n\n"
            f"Latest user message (ONLY valid source for evidence_quote):\n{user_prompt}\n\n"
            f"Assistant reply (conversational context ONLY — NEVER cite as user evidence):\n{assistant_reply}\n"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": extraction_prompt}]}],
            "systemInstruction": {"parts": [{"text": MEMORY_EXTRACTION_INSTRUCTION}]},
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 768,
                "responseMimeType": "application/json",
            },
        }

        raw_text = ""
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
                    response = await client.post(self.api_url, json=payload, headers=self._headers())
                    response.raise_for_status()
                    data = response.json()
                    raw_text = self._extract_text_parts(data)
                    break
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise
            except httpx.RequestError:
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise

        parsed = self._parse_extraction_json(raw_text)

        operations = parsed.get("operations") if isinstance(parsed, dict) else []
        if not isinstance(operations, list):
            return summary

        if strict_mode:
            valid_prov = (
                isinstance(provenance, dict)
                and str(provenance.get("role") or "").strip().lower() == "user"
                and provenance.get("message_id") is not None
                and bool((provenance.get("session_id") or "").strip())
                and bool(str(provenance.get("timestamp") or "").strip())
            )
            if not valid_prov:
                summary["rejected"] += len([op for op in operations if isinstance(op, dict)])
                return summary

        for op in operations:
            if not isinstance(op, dict):
                continue

            action = (op.get("action") or "").strip().lower()
            claimed_speaker = str(op.get("speaker") or "USER").strip().upper()
            raw_type = op.get("memory_type")
            op_type = str(raw_type).strip().lower() if raw_type is not None else None
            change_type = str(op.get("change_type") or "auto").strip().lower()
            raw_quote = str(op.get("evidence_quote") or op.get("quote") or "").strip()

            if claimed_speaker != "USER" or op_type == "assistant_statement":
                summary["rejected"] += 1
                continue

            if change_type == "temporary":
                summary["skipped_temporary"] += 1
                continue

            confidence: Optional[float] = None
            if op.get("confidence") is not None:
                try:
                    c_val = float(op.get("confidence"))
                    if 0.0 <= c_val <= 1.0:
                        confidence = c_val
                except (TypeError, ValueError):
                    confidence = None

            if action == "delete" or change_type == "retraction":
                key = str(op.get("key") or "").strip()
                if strict_mode and key and provenance:
                    if len(raw_quote) < 3:
                        summary["rejected"] += 1
                        continue
                    try:
                        ret_res = memory_service.upsert_memory_item(
                            key=key,
                            value=str(op.get("value") or key).strip(),
                            category=str(op.get("category") or "general").strip().lower(),
                            memory_type=op_type or "explicit_user_fact",
                            source="extracted",
                            extraction_method="gemini_extractor_v3",
                            confidence=confidence,
                            change_type="retraction",
                            evidence={
                                "message_id": provenance["message_id"],
                                "session_id": provenance["session_id"],
                                "timestamp": provenance["timestamp"],
                                "speaker": claimed_speaker,
                                "quote": raw_quote,
                            },
                        )
                        if ret_res is not None:
                            summary["retracted"] += 1
                            summary["deleted"] += 1
                    except EvidenceValidationError:
                        summary["rejected"] += 1
                    except PrivacyViolationError as pv:
                        logger.warning("Privacy Guard blocked extracted retraction '%s': %s", key, pv)
                        summary["blocked"] += 1
                    except ValueError:
                        summary["rejected"] += 1
                else:
                    fact_id = op.get("fact_id")
                    deleted = False
                    if fact_id is not None:
                        try:
                            deleted = memory_service.delete_fact(int(fact_id))
                        except (TypeError, ValueError):
                            deleted = False
                    if not deleted and key:
                        deleted = memory_service.delete_fact_by_key(key)
                    if deleted:
                        summary["deleted"] += 1
                continue

            if action != "upsert":
                continue

            key = str(op.get("key") or "").strip()
            value = str(op.get("value") or "").strip()
            category = str(op.get("category") or "general").strip().lower()
            try:
                importance = int(op.get("importance", 2))
            except (TypeError, ValueError):
                importance = 2

            if strict_mode:
                if len(raw_quote) < 3:
                    summary["rejected"] += 1
                    continue
                ev_payload = {
                    "message_id": provenance["message_id"],
                    "session_id": provenance["session_id"],
                    "timestamp": provenance["timestamp"],
                    "speaker": claimed_speaker,
                    "quote": raw_quote,
                }
                try:
                    memory_service.upsert_memory_item(
                        key=key,
                        value=value,
                        importance=importance,
                        category=category,
                        memory_type=op_type,
                        source="extracted",
                        extraction_method="gemini_extractor_v3",
                        confidence=confidence,
                        evidence=ev_payload,
                        change_type=change_type,
                        allow_paraphrase_downgrade=True,
                    )
                    summary["upserted"] += 1
                except PrivacyViolationError as pv:
                    logger.warning("Privacy Guard blocked extracted memory '%s': %s", key, pv)
                    summary["blocked"] += 1
                except EvidenceValidationError:
                    summary["rejected"] += 1
                except ValueError:
                    summary["rejected"] += 1
            else:
                try:
                    memory_service.upsert_fact(
                        key=key,
                        value=value,
                        importance=importance,
                        category=category,
                        source="extracted",
                    )
                    summary["upserted"] += 1
                except PrivacyViolationError as pv:
                    logger.warning("Privacy Guard blocked extracted memory '%s': %s", key, pv)
                    summary["blocked"] += 1
                except ValueError:
                    continue

        return summary

    def schedule_memory_extraction(
        self,
        user_prompt: str,
        assistant_reply: str,
        session_id: Optional[str] = None,
        user_message: Optional[Dict[str, Any]] = None,
    ) -> asyncio.Task:
        """Run automatic memory extraction in the background without blocking chat."""
        resolved_session = self._resolve_session_id(session_id) if session_id else None
        resolved_user_msg = (
            user_message
            if user_message is not None
            else self._consume_user_provenance(resolved_session, user_prompt)
        )

        async def _runner():
            try:
                await self.extract_memories(
                    user_prompt,
                    assistant_reply,
                    session_id=resolved_session,
                    user_message=resolved_user_msg,
                )
            except Exception as exc:
                logger.warning("Background memory extraction failed (chat unaffected): %s", type(exc).__name__)

        task = asyncio.create_task(_runner())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def generate_plan_from_prompt(self, prompt: str) -> Optional[dict]:
        """
        Analyze user prompt and generate an autonomous execution plan.
        Returns plan dict or None if no plan needed.
        """
        self._validate_api_key()
        headers = self._headers()
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "systemInstruction": {
                "parts": [{"text": PLAN_GENERATION_INSTRUCTION}]
            },
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json"
            }
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(self.api_url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    reply = self._extract_text_parts(data)
                    plan_data = json.loads(reply)
                    if plan_data.get("name"):
                        return plan_data
                    return None
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                detail = self._extract_http_error(e.response)
                raise HTTPException(status_code=status, detail=f"Gemini API error ({status}): {detail}")
            except httpx.RequestError as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                msg = str(e) or type(e).__name__
                raise HTTPException(status_code=504, detail=f"Network error contacting Gemini API: {msg}")
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise HTTPException(status_code=502, detail=f"Invalid plan JSON from Gemini: {str(e) or type(e).__name__}")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e) or type(e).__name__}")


# Instantiate for use across the app
llm_service = LLMService()