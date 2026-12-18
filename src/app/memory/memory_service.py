from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Union
import unicodedata
import uuid

from src.app.memory.database import LEGACY_SESSION_ID, get_connection
from src.app.memory.privacy import validate_memory_content

VALID_CATEGORIES = {"fact", "preference", "goal", "project", "decision", "general"}
VALID_SOURCES = {"manual", "extracted", "user_command"}
VALID_MEMORY_TYPES = {
    "explicit_user_fact",
    "user_preference",
    "discussed_topic",
    "inference",
    "manual_user_assertion",
}
VALID_VERIFICATION_STATUSES = {
    "verified_conversation",
    "manual_assertion",
    "verified_corroborated",
    "inferred",
    "unverified_paraphrase",
    "unverified_legacy",
    "conflicted",
    "retracted",
    "evidence_deleted",
}
VALID_STATES = {"active", "superseded", "conflicted", "retracted"}
VALID_CHANGE_TYPES = {"auto", "new", "corroborate", "update", "correction", "retraction", "temporary", "conflict"}


class EvidenceValidationError(ValueError):
    """Raised when memory evidence fails speaker, provenance, or quote verification."""

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
    "for", "from", "had", "has", "have", "he", "her", "his", "how", "i",
    "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "she",
    "so", "that", "the", "their", "them", "there", "they", "this", "to",
    "us", "was", "we", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TOKEN_RE = re.compile(r"[\u0900-\u097F]{2,}|[a-z0-9]{2,}")

_DEVANAGARI_FILLER_WORDS = {
    "अरे", "अपना", "अपने", "अपनी", "अब", "अभी", "आसान", "इस", "इसका", "इसके", "इसकी",
    "उस", "उसका", "उसके", "उसकी", "और", "कब", "कभी", "कहाँ", "कहा", "का", "कि", "की",
    "कुछ", "के", "को", "कौन", "क्या", "क्यों", "था", "थी", "थे", "तुम", "तुमने",
    "तुमसे", "तुम्हारे", "तुम्हें", "दिया", "नहीं", "पर", "पहले", "पिछली", "पूछा",
    "बताओ", "बताया", "बार", "बारे", "बात", "भाषा", "भी", "मुझसे", "मुझे", "में",
    "मेरा", "मेरी", "मेरे", "मैंने", "यह", "याद", "रहा", "रही", "रहे", "लिए", "वह",
    "विषय", "समझाओ", "से", "हमने", "हमारी", "हूँ", "हैं", "है", "होता", "होती",
}

_RECALL_FILLER_WORDS = _STOPWORDS | _DEVANAGARI_FILLER_WORDS | {
    "about", "ago", "alfred", "already", "any", "asked", "asking", "aur",
    "baar", "baare", "baat", "bar", "bataya", "before", "bhi", "bolo", "btao",
    "batao", "chat", "conversation", "conversations", "did", "discuss",
    "discussed", "discussion", "earlier", "etc", "ever", "forgotten",
    "hain", "hamari", "history", "ho", "hua", "hui", "humari", "humne", "ka",
    "kab", "kabhi", "kaha", "kaun", "ke", "ki", "kiye", "kiya", "ko",
    "konsa", "konsi", "kuch", "kuchh", "kya", "last", "like", "maine", "me",
    "mein", "memory", "mentioned", "mujhe", "name", "par", "past", "pehle",
    "pichhle", "pichle", "pichli", "previous", "previously", "puchha", "pucha",
    "poocha", "question", "questions", "recall", "remember", "said", "sawal",
    "sawalon", "se", "simple", "some", "spoke", "spoken", "subject", "talk",
    "talked", "talking", "tell", "telll", "tha", "the", "thi", "topic",
    "topics", "tumhe", "tumse", "tune", "us", "way", "were", "wo", "woh",
    "yaad", "ye",
}

_GENERIC_RECALL_PHRASE_PATTERN = re.compile(
    r"\b(?:last\s+time|pichli\s+baar|pichhle\s+baar|pichle\s+baar|previous\s+conversation|pichli\s+conversation|pichli\s+chat)\b",
    re.IGNORECASE,
)

_TRIVIAL_MESSAGES = {
    "hi", "hii", "hiii", "hello", "hello alfred", "hey", "test", "test message",
}


def normalize_key(key: str) -> str:
    """Normalize a memory key into a stable canonical identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")
    return cleaned or key.strip().lower()


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _tokenize(text: str) -> set[str]:
    normalized = _normalize_unicode(text).lower()
    tokens = set(_TOKEN_RE.findall(normalized))
    return tokens - (_STOPWORDS | _DEVANAGARI_FILLER_WORDS)


def _extract_topic_tokens(query: str) -> List[str]:
    cleaned_query = _GENERIC_RECALL_PHRASE_PATTERN.sub(" ", _normalize_unicode(query))
    tokens = _TOKEN_RE.findall(cleaned_query.lower())
    seen = set()
    result = []
    for tok in tokens:
        if tok not in _RECALL_FILLER_WORDS and tok not in seen:
            seen.add(tok)
            result.append(tok)
    return result


def _fuzzy_token_score(query_token: str, doc_tokens: set[str]) -> float:
    if query_token in doc_tokens:
        return 1.0
    is_dev = bool(_DEVANAGARI_RE.search(query_token))
    min_len = 3 if is_dev else 4
    if len(query_token) < min_len:
        return 0.0
    best = 0.0
    for dt in doc_tokens:
        if bool(_DEVANAGARI_RE.search(dt)) != is_dev:
            continue
        if len(dt) < min_len or abs(len(dt) - len(query_token)) > 2:
            continue
        if query_token[0] != dt[0]:
            continue
        ratio = SequenceMatcher(None, query_token, dt).ratio()
        if ratio >= 0.84 and ratio > best:
            best = ratio
    return best * 0.85 if best > 0 else 0.0


def _truncate_snippet(text: str, max_len: int = 280) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _normalize_quote_text(text: str) -> str:
    return " ".join(_normalize_unicode(text).split()).casefold()


def _token_containment_ratio(candidate_value: str, source_content: str) -> float:
    val_tokens = _tokenize(candidate_value)
    if not val_tokens:
        return 0.0
    src_tokens = _tokenize(source_content)
    if not src_tokens:
        return 0.0
    matched = sum(1 for tok in val_tokens if _fuzzy_token_score(tok, src_tokens) > 0)
    return matched / len(val_tokens)


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    return bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
    )


def _parse_sqlite_timestamp(ts_str: Optional[str]) -> Optional[datetime]:
    if not ts_str:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts_str[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


class MemoryService:
    """Manages short-term conversation sessions and privacy-guarded long-term memories."""

    def __init__(self, db_path: Optional[Union[Path, str]] = None):
        self.db_path = db_path

    # --- Short-Term Conversation & Session Methods ---

    def create_session(self, title: str = "New Chat", session_id: Optional[str] = None) -> Dict[str, Any]:
        sid = (session_id or "").strip() or f"chat-{uuid.uuid4().hex[:12]}"
        clean_title = (title or "New Chat").strip()[:80] or "New Chat"
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title) VALUES (?, ?)",
                (sid, clean_title),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            return dict(row)

    def ensure_session(self, session_id: Optional[str] = None, title: str = "New Chat") -> str:
        sid = (session_id or "").strip() or LEGACY_SESSION_ID
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title) VALUES (?, ?)",
                (sid, "Previous Conversations" if sid == LEGACY_SESSION_ID else title),
            )
        return sid

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(c.id) AS message_count
                FROM sessions s
                LEFT JOIN conversations c ON c.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC, s.created_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session_history(
        self,
        session_id: str,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, role, content, session_id
                FROM conversations
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, max(1, int(limit))),
            ).fetchall()
            return [dict(row) for row in reversed(rows)]

    def add_message(
        self,
        role: str,
        content: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = (session_id or "").strip() or LEGACY_SESSION_ID
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title) VALUES (?, ?)",
                (sid, "Previous Conversations" if sid == LEGACY_SESSION_ID else "New Chat"),
            )
            cur = conn.execute(
                "INSERT INTO conversations (role, content, session_id) VALUES (?, ?, ?)",
                (role, content, sid),
            )
            msg_id = int(cur.lastrowid)
            if role == "user" and sid != LEGACY_SESSION_ID:
                snippet = " ".join(content.strip().split())[:48]
                if snippet:
                    conn.execute(
                        "UPDATE sessions SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND title = 'New Chat'",
                        (snippet, sid),
                    )
            conn.execute(
                "UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (sid,),
            )
            row = conn.execute(
                "SELECT id, session_id, role, timestamp FROM conversations WHERE id = ?",
                (msg_id,),
            ).fetchone()
            return {
                "message_id": int(row["id"]),
                "session_id": row["session_id"] or sid,
                "role": row["role"],
                "timestamp": row["timestamp"],
            }

    def get_recent_history(
        self,
        limit: int = 10,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        with get_connection(self.db_path) as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT role, content FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT role, content FROM conversations ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    # --- Canonical Evidence-Based Memory CRUD & Compatibility Layer ---

    @staticmethod
    def _row_to_dict(row, evidence_count: Optional[int] = None) -> Dict[str, Any]:
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        result: Dict[str, Any] = {
            "id": row["id"],
            "key": row["key"],
            "canonical_key": row["canonical_key"],
            "value": row["value"],
            "category": row["category"],
            "importance": row["importance"],
            "source": row["source"],
            "timestamp": row["timestamp"],
            "updated_at": row["updated_at"],
            "last_accessed": row["last_accessed"],
            "access_count": row["access_count"],
        }
        if "memory_type" in keys:
            result.update(
                {
                    "memory_type": row["memory_type"],
                    "speaker": row["speaker"],
                    "primary_message_id": row["primary_message_id"],
                    "primary_session_id": row["primary_session_id"],
                    "evidence_quote": row["evidence_quote"],
                    "evidence_timestamp": row["evidence_timestamp"],
                    "confidence": row["confidence"],
                    "extraction_method": row["extraction_method"],
                    "verification_status": row["verification_status"],
                    "state": row["state"],
                    "superseded_by": row["superseded_by"],
                    "conflict_group_id": row["conflict_group_id"],
                }
            )
        if evidence_count is not None:
            result["evidence_count"] = evidence_count
        elif "evidence_count" in keys:
            result["evidence_count"] = int(row["evidence_count"] or 0)
        return result

    @staticmethod
    def _sync_ltm_compat(
        conn: sqlite3.Connection,
        item_row: Optional[sqlite3.Row] = None,
        remove_id: Optional[int] = None,
        remove_canonical_key: Optional[str] = None,
    ) -> None:
        """Keep legacy long_term_memory table synchronized with active canonical memory_items."""
        if not _table_exists(conn, "long_term_memory"):
            return

        if remove_id is not None:
            conn.execute("DELETE FROM long_term_memory WHERE id = ?", (remove_id,))
        if remove_canonical_key:
            conn.execute(
                "DELETE FROM long_term_memory WHERE canonical_key = ?",
                (remove_canonical_key,),
            )

        if item_row is None:
            return

        if item_row["state"] != "active":
            conn.execute(
                "DELETE FROM long_term_memory WHERE id = ? OR canonical_key = ?",
                (item_row["id"], item_row["canonical_key"]),
            )
            return

        conn.execute(
            "DELETE FROM long_term_memory WHERE id = ? OR canonical_key = ?",
            (item_row["id"], item_row["canonical_key"]),
        )
        conn.execute(
            """
            INSERT INTO long_term_memory (
                id, timestamp, key, value, importance, canonical_key,
                category, source, updated_at, last_accessed, access_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_row["id"],
                item_row["timestamp"],
                item_row["key"],
                item_row["value"],
                item_row["importance"],
                item_row["canonical_key"],
                item_row["category"],
                item_row["source"],
                item_row["updated_at"],
                item_row["last_accessed"],
                item_row["access_count"],
            ),
        )

    @staticmethod
    def _validate_evidence_payload(
        conn: sqlite3.Connection,
        evidence: Dict[str, Any],
        memory_value: str,
        allow_paraphrase_downgrade: bool = False,
    ) -> Dict[str, Any]:
        """
        Deterministically validate evidence against an original USER message row.
        Confidence scores are never accepted as proof.
        """
        if not isinstance(evidence, dict):
            raise EvidenceValidationError("Evidence payload must be a dict.")

        claimed_speaker = str(
            evidence.get("speaker") or evidence.get("role") or "USER"
        ).strip().upper()
        if claimed_speaker != "USER":
            raise EvidenceValidationError(
                "Assistant-generated statements cannot be stored as user memories."
            )

        raw_msg_id = evidence.get("message_id")
        if raw_msg_id is None:
            raise EvidenceValidationError("Evidence message_id is required.")
        try:
            msg_id = int(raw_msg_id)
        except (TypeError, ValueError) as exc:
            raise EvidenceValidationError("Evidence message_id must be an integer.") from exc

        msg = conn.execute(
            "SELECT id, session_id, role, content, timestamp FROM conversations WHERE id = ?",
            (msg_id,),
        ).fetchone()
        if msg is None:
            raise EvidenceValidationError(f"Evidence message_id={msg_id} does not exist.")

        if (msg["role"] or "").strip().lower() != "user":
            raise EvidenceValidationError(
                "Assistant-generated statements cannot be promoted into user memories."
            )

        ev_session = (evidence.get("session_id") or "").strip()
        msg_session = (msg["session_id"] or LEGACY_SESSION_ID).strip()
        if not ev_session or ev_session != msg_session:
            raise EvidenceValidationError(
                f"Evidence session_id mismatch (expected '{msg_session}', got '{ev_session}')."
            )

        ev_ts = str(evidence.get("timestamp") or "").strip()
        msg_ts = str(msg["timestamp"] or "").strip()
        if not ev_ts or ev_ts != msg_ts:
            raise EvidenceValidationError(
                f"Evidence timestamp mismatch (expected '{msg_ts}', got '{ev_ts}')."
            )

        raw_quote = str(
            evidence.get("quote") or evidence.get("evidence_quote") or ""
        ).strip()
        norm_quote = _normalize_quote_text(raw_quote)
        norm_msg = _normalize_quote_text(msg["content"] or "")
        if not norm_quote or len(norm_quote) < 3:
            raise EvidenceValidationError("Evidence quote must not be empty.")

        is_exact = norm_quote in norm_msg
        if is_exact:
            return {
                "message_id": int(msg["id"]),
                "session_id": msg_session,
                "timestamp": msg_ts,
                "speaker": "USER",
                "quote": raw_quote,
                "match_mode": "exact",
            }

        if allow_paraphrase_downgrade and _token_containment_ratio(memory_value, msg["content"] or "") >= 0.75:
            return {
                "message_id": int(msg["id"]),
                "session_id": msg_session,
                "timestamp": msg_ts,
                "speaker": "USER",
                "quote": None,
                "match_mode": "paraphrase",
            }

        raise EvidenceValidationError(
            "Evidence quote is not an exact substring of the original USER message."
        )

    @staticmethod
    def _insert_evidence_row(
        conn: sqlite3.Connection,
        memory_id: int,
        validated_ev: Dict[str, Any],
        relation_type: str = "supports",
    ) -> None:
        if not validated_ev.get("quote"):
            return
        conn.execute(
            """
            INSERT INTO memory_evidence (
                memory_id, message_id, session_id, speaker,
                quote_excerpt, message_timestamp, relation_type
            )
            VALUES (?, ?, ?, 'USER', ?, ?, ?)
            """,
            (
                memory_id,
                validated_ev["message_id"],
                validated_ev["session_id"],
                validated_ev["quote"],
                validated_ev["timestamp"],
                relation_type,
            ),
        )

    @staticmethod
    def _validate_confidence(confidence: Optional[float]) -> Optional[float]:
        if confidence is None:
            return None
        try:
            val = float(confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("Confidence must be a float between 0.0 and 1.0.") from exc
        if not (0.0 <= val <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0.")
        return val

    def upsert_memory_item(
        self,
        key: str,
        value: str,
        importance: int = 1,
        category: str = "general",
        memory_type: Optional[str] = None,
        source: str = "manual",
        extraction_method: Optional[str] = None,
        confidence: Optional[float] = None,
        evidence: Optional[Dict[str, Any]] = None,
        supporting_evidence: Optional[List[Dict[str, Any]]] = None,
        change_type: str = "auto",
        allow_paraphrase_downgrade: bool = False,
        require_verified_evidence: bool = False,
        _legacy_in_place: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Store or evolve a memory item in memory_items with strict evidence validation,
        speaker firewall, manual/verified separation, and conflict/update preservation.
        Returns None when change_type == 'temporary' (never overwrites durable facts).
        """
        clean_change = (change_type or "auto").strip().lower()
        if clean_change not in VALID_CHANGE_TYPES:
            raise ValueError(f"Unsupported change_type '{change_type}'.")

        if clean_change == "temporary":
            return None

        validate_memory_content(key, value)

        clean_key = key.strip()
        clean_value = value.strip()
        canon_key = normalize_key(clean_key)
        clean_category = category.strip().lower() if category else "general"
        if clean_category not in VALID_CATEGORIES:
            clean_category = "general"

        clean_source = source.strip().lower() if source else "manual"
        if clean_source not in VALID_SOURCES:
            clean_source = "manual"
        clean_importance = max(1, min(5, int(importance)))
        clean_confidence = self._validate_confidence(confidence)

        ev_list: List[Dict[str, Any]] = []
        if evidence is not None:
            ev_list.append(evidence)
        if supporting_evidence:
            ev_list.extend(supporting_evidence)

        if memory_type is not None:
            clean_type = memory_type.strip().lower()
            if clean_type == "assistant_statement":
                raise EvidenceValidationError(
                    "Assistant-generated statements cannot be stored in memory_items."
                )
            if clean_type not in VALID_MEMORY_TYPES:
                raise ValueError(f"Unsupported memory_type '{memory_type}'.")
        else:
            if ev_list:
                clean_type = "user_preference" if clean_category == "preference" else "explicit_user_fact"
            else:
                clean_type = "manual_user_assertion"

        clean_method = (
            extraction_method.strip().lower()
            if extraction_method
            else ("manual_ui" if not ev_list and clean_type == "manual_user_assertion" else "conversation_evidence")
        )

        with get_connection(self.db_path) as conn:
            validated_evs: List[Dict[str, Any]] = []
            for raw_ev in ev_list:
                validated_evs.append(
                    self._validate_evidence_payload(
                        conn,
                        raw_ev,
                        clean_value,
                        allow_paraphrase_downgrade=allow_paraphrase_downgrade,
                    )
                )

            if require_verified_evidence and not any(v["match_mode"] == "exact" for v in validated_evs):
                raise EvidenceValidationError(
                    "Conversation-verified memory requires exact validated USER evidence."
                )

            if not validated_evs and clean_type in ("explicit_user_fact", "user_preference", "discussed_topic", "inference"):
                if clean_type == "manual_user_assertion" or clean_method == "manual_ui":
                    clean_type = "manual_user_assertion"
                elif not _legacy_in_place:
                    raise EvidenceValidationError(
                        f"Memory type '{clean_type}' requires validated USER evidence; use 'manual_user_assertion' for unlinked manual entries."
                    )

            primary_ev = validated_evs[0] if validated_evs else None
            has_exact_ev = any(v["match_mode"] == "exact" for v in validated_evs)

            if clean_type == "manual_user_assertion" and not validated_evs:
                target_status = "manual_assertion"
            elif clean_type in ("discussed_topic", "inference"):
                target_status = "inferred" if has_exact_ev else "unverified_paraphrase"
            elif has_exact_ev:
                target_status = "verified_conversation"
            elif primary_ev and primary_ev["match_mode"] == "paraphrase":
                target_status = "unverified_paraphrase"
            else:
                target_status = "manual_assertion" if clean_source == "manual" else "unverified_legacy"

            existing_active = conn.execute(
                """
                SELECT * FROM memory_items
                WHERE canonical_key = ? AND state = 'active'
                ORDER BY id DESC LIMIT 1
                """,
                (canon_key,),
            ).fetchone()
            existing_conflicted = conn.execute(
                """
                SELECT * FROM memory_items
                WHERE canonical_key = ? AND state = 'conflicted'
                ORDER BY id DESC LIMIT 1
                """,
                (canon_key,),
            ).fetchone()

            if clean_change == "retraction":
                target = existing_active or existing_conflicted
                if target is None:
                    return None
                conn.execute(
                    """
                    UPDATE memory_items
                    SET state = 'retracted', verification_status = 'retracted', updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (target["id"],),
                )
                for ev in validated_evs:
                    self._insert_evidence_row(conn, int(target["id"]), ev, relation_type="retracts")
                retracted_row = conn.execute(
                    "SELECT * FROM memory_items WHERE id = ?",
                    (target["id"],),
                ).fetchone()
                self._sync_ltm_compat(conn, remove_id=int(target["id"]), remove_canonical_key=canon_key)
                ev_cnt = conn.execute(
                    "SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?",
                    (target["id"],),
                ).fetchone()[0]
                return self._row_to_dict(retracted_row, evidence_count=ev_cnt)

            if existing_active is None and existing_conflicted is None:
                cur = conn.execute(
                    """
                    INSERT INTO memory_items (
                        canonical_key, key, value, category, memory_type, speaker,
                        primary_message_id, primary_session_id, evidence_quote, evidence_timestamp,
                        importance, confidence, extraction_method, verification_status, state,
                        source, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'USER', ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, CURRENT_TIMESTAMP)
                    """,
                    (
                        canon_key,
                        clean_key,
                        clean_value,
                        clean_category,
                        clean_type,
                        primary_ev["message_id"] if primary_ev else None,
                        primary_ev["session_id"] if primary_ev else None,
                        primary_ev["quote"] if primary_ev else None,
                        primary_ev["timestamp"] if primary_ev else None,
                        clean_importance,
                        clean_confidence,
                        clean_method,
                        target_status,
                        clean_source,
                    ),
                )
                new_id = int(cur.lastrowid)
                for ev in validated_evs:
                    self._insert_evidence_row(conn, new_id, ev, relation_type="supports")
                inserted = conn.execute("SELECT * FROM memory_items WHERE id = ?", (new_id,)).fetchone()
                self._sync_ltm_compat(conn, item_row=inserted)
                ev_cnt = conn.execute("SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?", (new_id,)).fetchone()[0]
                return self._row_to_dict(inserted, evidence_count=ev_cnt)

            # Existing memory item found for canonical_key
            if existing_active is not None:
                same_value = _normalize_quote_text(existing_active["value"]) == _normalize_quote_text(clean_value)
                if same_value or clean_change == "corroborate":
                    new_imp = max(int(existing_active["importance"]), clean_importance)
                    new_status = existing_active["verification_status"]
                    new_msg_id = existing_active["primary_message_id"]
                    new_sess_id = existing_active["primary_session_id"]
                    new_quote = existing_active["evidence_quote"]
                    new_ts = existing_active["evidence_timestamp"]

                    if has_exact_ev and primary_ev:
                        if existing_active["verification_status"] in ("manual_assertion", "unverified_legacy", "unverified_paraphrase"):
                            new_status = "verified_corroborated"
                        if new_msg_id is None:
                            new_msg_id = primary_ev["message_id"]
                            new_sess_id = primary_ev["session_id"]
                            new_quote = primary_ev["quote"]
                            new_ts = primary_ev["timestamp"]

                    conn.execute(
                        """
                        UPDATE memory_items
                        SET importance = ?, category = ?, verification_status = ?,
                            primary_message_id = ?, primary_session_id = ?,
                            evidence_quote = ?, evidence_timestamp = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (
                            new_imp,
                            clean_category,
                            new_status,
                            new_msg_id,
                            new_sess_id,
                            new_quote,
                            new_ts,
                            existing_active["id"],
                        ),
                    )
                    for ev in validated_evs:
                        self._insert_evidence_row(
                            conn,
                            int(existing_active["id"]),
                            ev,
                            relation_type="corroborates",
                        )
                    updated = conn.execute(
                        "SELECT * FROM memory_items WHERE id = ?",
                        (existing_active["id"],),
                    ).fetchone()
                    self._sync_ltm_compat(conn, item_row=updated)
                    ev_cnt = conn.execute(
                        "SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?",
                        (existing_active["id"],),
                    ).fetchone()[0]
                    return self._row_to_dict(updated, evidence_count=ev_cnt)

                if _legacy_in_place and not validated_evs:
                    conn.execute(
                        """
                        UPDATE memory_items
                        SET key = ?, value = ?, importance = ?, category = ?, source = ?,
                            verification_status = ?, memory_type = 'manual_user_assertion',
                            extraction_method = 'manual_ui',
                            primary_message_id = NULL, primary_session_id = NULL,
                            evidence_quote = NULL, evidence_timestamp = NULL,
                            confidence = NULL, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (
                            clean_key,
                            clean_value,
                            clean_importance,
                            clean_category,
                            clean_source,
                            "manual_assertion",
                            existing_active["id"],
                        ),
                    )
                    updated = conn.execute(
                        "SELECT * FROM memory_items WHERE id = ?",
                        (existing_active["id"],),
                    ).fetchone()
                    self._sync_ltm_compat(conn, item_row=updated)
                    ev_cnt = conn.execute(
                        "SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?",
                        (existing_active["id"],),
                    ).fetchone()[0]
                    return self._row_to_dict(updated, evidence_count=ev_cnt)

                if clean_change in ("update", "correction"):
                    conn.execute(
                        """
                        UPDATE memory_items
                        SET state = 'superseded', updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (existing_active["id"],),
                    )
                    cur = conn.execute(
                        """
                        INSERT INTO memory_items (
                            canonical_key, key, value, category, memory_type, speaker,
                            primary_message_id, primary_session_id, evidence_quote, evidence_timestamp,
                            importance, confidence, extraction_method, verification_status, state,
                            source, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, 'USER', ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, CURRENT_TIMESTAMP)
                        """,
                        (
                            canon_key,
                            clean_key,
                            clean_value,
                            clean_category,
                            clean_type,
                            primary_ev["message_id"] if primary_ev else None,
                            primary_ev["session_id"] if primary_ev else None,
                            primary_ev["quote"] if primary_ev else None,
                            primary_ev["timestamp"] if primary_ev else None,
                            clean_importance,
                            clean_confidence,
                            clean_method,
                            target_status,
                            clean_source,
                        ),
                    )
                    new_id = int(cur.lastrowid)
                    conn.execute(
                        "UPDATE memory_items SET superseded_by = ? WHERE id = ?",
                        (new_id, existing_active["id"]),
                    )
                    for ev in validated_evs:
                        self._insert_evidence_row(conn, new_id, ev, relation_type="supersedes")
                    inserted = conn.execute("SELECT * FROM memory_items WHERE id = ?", (new_id,)).fetchone()
                    self._sync_ltm_compat(conn, item_row=inserted)
                    ev_cnt = conn.execute("SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?", (new_id,)).fetchone()[0]
                    return self._row_to_dict(inserted, evidence_count=ev_cnt)

            existing_target = existing_active or existing_conflicted
            group_id = (
                existing_target["conflict_group_id"]
                or f"conflict-{uuid.uuid4().hex[:12]}"
            )
            if existing_active is not None:
                conn.execute(
                    """
                    UPDATE memory_items
                    SET state = 'conflicted', verification_status = 'conflicted',
                        conflict_group_id = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (group_id, existing_active["id"]),
                )
                self._sync_ltm_compat(
                    conn,
                    remove_id=int(existing_active["id"]),
                    remove_canonical_key=canon_key,
                )

            cur = conn.execute(
                """
                INSERT INTO memory_items (
                    canonical_key, key, value, category, memory_type, speaker,
                    primary_message_id, primary_session_id, evidence_quote, evidence_timestamp,
                    importance, confidence, extraction_method, verification_status, state,
                    conflict_group_id, source, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'USER', ?, ?, ?, ?, ?, ?, ?, 'conflicted', 'conflicted', ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    canon_key,
                    clean_key,
                    clean_value,
                    clean_category,
                    clean_type,
                    primary_ev["message_id"] if primary_ev else None,
                    primary_ev["session_id"] if primary_ev else None,
                    primary_ev["quote"] if primary_ev else None,
                    primary_ev["timestamp"] if primary_ev else None,
                    clean_importance,
                    clean_confidence,
                    clean_method,
                    group_id,
                    clean_source,
                ),
            )
            new_id = int(cur.lastrowid)
            for ev in validated_evs:
                self._insert_evidence_row(conn, new_id, ev, relation_type="contradicts")
            inserted = conn.execute("SELECT * FROM memory_items WHERE id = ?", (new_id,)).fetchone()
            ev_cnt = conn.execute("SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?", (new_id,)).fetchone()[0]
            return self._row_to_dict(inserted, evidence_count=ev_cnt)

    def upsert_fact(
        self,
        key: str,
        value: str,
        importance: int = 1,
        category: str = "general",
        source: str = "manual",
    ) -> Dict[str, Any]:
        """Backward-compatible wrapper storing into canonical memory_items and long_term_memory mirror."""
        clean_source = (source or "manual").strip().lower()
        clean_cat = (category or "general").strip().lower()
        if clean_source == "manual":
            mtype = "manual_user_assertion"
            method = "manual_ui"
        else:
            mtype = "user_preference" if clean_cat == "preference" else "explicit_user_fact"
            method = "legacy_compat"

        stored = self.upsert_memory_item(
            key=key,
            value=value,
            importance=importance,
            category=category,
            memory_type=mtype,
            source=clean_source,
            extraction_method=method,
            confidence=None if clean_source == "manual" else 0.5,
            _legacy_in_place=True,
        )
        assert stored is not None
        return stored

    def store_fact(
        self,
        key: str,
        value: str,
        importance: int = 1,
        category: str = "general",
        source: str = "manual",
    ) -> Dict[str, Any]:
        """Backward-compatible alias for privacy-guarded upsert_fact."""
        return self.upsert_fact(
            key=key,
            value=value,
            importance=importance,
            category=category,
            source=source,
        )

    def recall_facts(self) -> Dict[str, str]:
        """Backward-compatible dict view of active memory_items {key: value}."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT key, value FROM memory_items
                WHERE state = 'active'
                ORDER BY importance DESC, updated_at DESC, id DESC
                """
            ).fetchall()
            return {row["key"]: row["value"] for row in rows}

    def list_memory_items(
        self,
        category: Optional[str] = None,
        query: Optional[str] = None,
        memory_type: Optional[str] = None,
        verification_status: Optional[str] = None,
        state: Optional[str] = None,
        include_conflicted: bool = False,
        include_inactive: bool = False,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """List evidence-backed memory items with optional filters."""
        sql = """
            SELECT m.*, COALESCE(ev.cnt, 0) AS evidence_count
            FROM memory_items m
            LEFT JOIN (
                SELECT memory_id, COUNT(*) AS cnt
                FROM memory_evidence
                GROUP BY memory_id
            ) ev ON ev.memory_id = m.id
            WHERE 1=1
        """
        params: List[Any] = []

        if state:
            sql += " AND m.state = ?"
            params.append(state.strip().lower())
        elif not include_inactive:
            if include_conflicted:
                sql += " AND m.state IN ('active', 'conflicted')"
            else:
                sql += " AND m.state = 'active'"

        if category and category.strip().lower() != "all":
            sql += " AND m.category = ?"
            params.append(category.strip().lower())

        if memory_type:
            sql += " AND m.memory_type = ?"
            params.append(memory_type.strip().lower())

        if verification_status:
            sql += " AND m.verification_status = ?"
            params.append(verification_status.strip().lower())

        if query and query.strip():
            like = f"%{query.strip()}%"
            sql += " AND (m.key LIKE ? OR m.value LIKE ? OR COALESCE(m.evidence_quote, '') LIKE ?)"
            params.extend([like, like, like])

        sql += " ORDER BY m.importance DESC, m.updated_at DESC, m.id DESC LIMIT ?"
        params.append(max(1, int(limit)))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def list_facts(
        self,
        category: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Backward-compatible listing backed by canonical memory_items."""
        return self.list_memory_items(
            category=category,
            query=query,
            limit=limit,
        )

    def update_memory_item(
        self,
        memory_id: int,
        value: Optional[str] = None,
        key: Optional[str] = None,
        importance: Optional[int] = None,
        category: Optional[str] = None,
        state: Optional[str] = None,
        verification_status: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update an existing memory item while enforcing Privacy Guard and provenance integrity."""
        with get_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM memory_items WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if not existing:
                return None

            new_key = key.strip() if key is not None else existing["key"]
            new_value = value.strip() if value is not None else existing["value"]
            validate_memory_content(new_key, new_value)

            new_canon = normalize_key(new_key)
            new_importance = (
                max(1, min(5, int(importance)))
                if importance is not None
                else existing["importance"]
            )
            new_category = (
                category.strip().lower()
                if category is not None
                else existing["category"]
            )
            if new_category not in VALID_CATEGORIES:
                new_category = existing["category"] or "general"

            new_state = state.strip().lower() if state is not None else existing["state"]
            if new_state not in VALID_STATES:
                raise ValueError(f"Invalid state '{state}'.")

            value_changed = value is not None and _normalize_quote_text(new_value) != _normalize_quote_text(existing["value"])
            new_status = existing["verification_status"]
            new_type = existing["memory_type"]
            new_msg_id = existing["primary_message_id"]
            new_sess_id = existing["primary_session_id"]
            new_quote = existing["evidence_quote"]
            new_ev_ts = existing["evidence_timestamp"]
            new_conf = existing["confidence"]

            if verification_status is not None:
                req_status = verification_status.strip().lower()
                if req_status not in VALID_VERIFICATION_STATUSES:
                    raise ValueError(f"Invalid verification_status '{verification_status}'.")
                if req_status in ("verified_conversation", "verified_corroborated") and new_msg_id is None:
                    raise EvidenceValidationError(
                        "Cannot mark an unlinked memory as conversation-verified without USER evidence."
                    )
                new_status = req_status
            elif value_changed and existing["verification_status"] in ("verified_conversation", "verified_corroborated"):
                new_status = "manual_assertion"
                new_type = "manual_user_assertion"
                new_msg_id = None
                new_sess_id = None
                new_quote = None
                new_ev_ts = None
                new_conf = None
                conn.execute("DELETE FROM memory_evidence WHERE memory_id = ?", (memory_id,))

            conn.execute(
                """
                UPDATE memory_items
                SET key = ?, canonical_key = ?, value = ?, importance = ?, category = ?,
                    memory_type = ?, verification_status = ?, state = ?,
                    primary_message_id = ?, primary_session_id = ?,
                    evidence_quote = ?, evidence_timestamp = ?, confidence = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    new_key,
                    new_canon,
                    new_value,
                    new_importance,
                    new_category,
                    new_type,
                    new_status,
                    new_state,
                    new_msg_id,
                    new_sess_id,
                    new_quote,
                    new_ev_ts,
                    new_conf,
                    memory_id,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM memory_items WHERE id = ?",
                (memory_id,),
            ).fetchone()
            self._sync_ltm_compat(
                conn,
                item_row=updated,
                remove_canonical_key=existing["canonical_key"] if existing["canonical_key"] != new_canon else None,
            )
            ev_cnt = conn.execute(
                "SELECT COUNT(*) FROM memory_evidence WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()[0]
            return self._row_to_dict(updated, evidence_count=ev_cnt)

    def update_fact(
        self,
        fact_id: int,
        value: Optional[str] = None,
        key: Optional[str] = None,
        importance: Optional[int] = None,
        category: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Backward-compatible update backed by memory_items."""
        return self.update_memory_item(
            memory_id=fact_id,
            value=value,
            key=key,
            importance=importance,
            category=category,
        )

    def correct_memory_item(
        self,
        memory_id: int,
        value: str,
        key: Optional[str] = None,
        importance: Optional[int] = None,
        category: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Correct a memory item or resolve a conflict while preserving the prior item(s)
        and their original evidence history (`state='superseded'`, `superseded_by=new_id`).
        """
        with get_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM memory_items WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if not existing:
                return None

            new_key = (key.strip() if key is not None else existing["key"]).strip()
            new_value = (value or "").strip()
            validate_memory_content(new_key, new_value)

            new_canon = normalize_key(new_key)
            new_importance = (
                max(1, min(5, int(importance)))
                if importance is not None
                else int(existing["importance"])
            )
            new_category = (
                category.strip().lower()
                if category is not None
                else existing["category"]
            )
            if new_category not in VALID_CATEGORIES:
                new_category = existing["category"] or "general"

            # Mark target item superseded (preserving all original memory_evidence rows)
            conn.execute(
                """
                UPDATE memory_items
                SET state = 'superseded', updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (memory_id,),
            )

            # Resolve any other siblings in the same conflict group or active canonical key
            conflict_group = existing["conflict_group_id"]
            if conflict_group:
                conn.execute(
                    """
                    UPDATE memory_items
                    SET state = 'superseded', updated_at = CURRENT_TIMESTAMP
                    WHERE conflict_group_id = ? AND id != ? AND state IN ('active', 'conflicted')
                    """,
                    (conflict_group, memory_id),
                )

            cur = conn.execute(
                """
                INSERT INTO memory_items (
                    canonical_key, key, value, category, memory_type, speaker,
                    primary_message_id, primary_session_id, evidence_quote, evidence_timestamp,
                    importance, confidence, extraction_method, verification_status, state,
                    source, updated_at
                )
                VALUES (?, ?, ?, ?, 'manual_user_assertion', 'USER', NULL, NULL, NULL, NULL, ?, NULL, 'manual_ui', 'manual_assertion', 'active', 'manual', CURRENT_TIMESTAMP)
                """,
                (new_canon, new_key, new_value, new_category, new_importance),
            )
            new_id = int(cur.lastrowid)

            conn.execute(
                "UPDATE memory_items SET superseded_by = ? WHERE id = ?",
                (new_id, memory_id),
            )
            if conflict_group:
                conn.execute(
                    """
                    UPDATE memory_items
                    SET superseded_by = ?
                    WHERE conflict_group_id = ? AND id != ? AND state = 'superseded' AND superseded_by IS NULL
                    """,
                    (new_id, conflict_group, new_id),
                )

            inserted = conn.execute(
                "SELECT * FROM memory_items WHERE id = ?",
                (new_id,),
            ).fetchone()
            self._sync_ltm_compat(
                conn,
                item_row=inserted,
                remove_canonical_key=existing["canonical_key"] if existing["canonical_key"] != new_canon else None,
            )
            return self._row_to_dict(inserted, evidence_count=0)

    def retract_memory_item(self, memory_id: int) -> Optional[Dict[str, Any]]:
        """Retract a memory item safely without deleting its historical evidence records."""
        return self.update_memory_item(
            memory_id=memory_id,
            state="retracted",
            verification_status="retracted",
        )

    def delete_memory_item(self, memory_id: int) -> bool:
        """Delete a memory_item (cascading its memory_evidence) and update compatibility mirror."""
        with get_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT id, canonical_key, state FROM memory_items WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if not existing:
                return False
            cur = conn.execute("DELETE FROM memory_items WHERE id = ?", (memory_id,))
            self._sync_ltm_compat(
                conn,
                remove_id=memory_id,
                remove_canonical_key=existing["canonical_key"] if existing["state"] == "active" else None,
            )
            return cur.rowcount > 0

    def delete_fact(self, fact_id: int) -> bool:
        """Delete a single long-term memory by ID."""
        return self.delete_memory_item(fact_id)

    def delete_fact_by_key(self, key: str) -> bool:
        """Delete stored memories matching a normalized canonical key."""
        canon_key = normalize_key(key)
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM memory_items WHERE canonical_key = ?",
                (canon_key,),
            )
            self._sync_ltm_compat(conn, remove_canonical_key=canon_key)
            return cur.rowcount > 0

    def delete_conversation_message(
        self,
        message_id: int,
        erase_dependent_memories: bool = True,
    ) -> Dict[str, int]:
        """
        Privacy-aware deletion of a conversation row, cleaning FTS5 (via trigger),
        linked memory_evidence quotes, and dependent memory_items cleanly.
        """
        summary = {
            "deleted_messages": 0,
            "deleted_evidence": 0,
            "deleted_memories": 0,
            "downgraded_memories": 0,
        }
        with get_connection(self.db_path) as conn:
            linked_mids = {
                r["memory_id"]
                for r in conn.execute(
                    "SELECT DISTINCT memory_id FROM memory_evidence WHERE message_id = ?",
                    (message_id,),
                ).fetchall()
            }
            primary_mids = {
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM memory_items WHERE primary_message_id = ?",
                    (message_id,),
                ).fetchall()
            }
            affected_mids = linked_mids | primary_mids

            ev_cur = conn.execute(
                "DELETE FROM memory_evidence WHERE message_id = ?",
                (message_id,),
            )
            summary["deleted_evidence"] = ev_cur.rowcount

            msg_cur = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (message_id,),
            )
            summary["deleted_messages"] = msg_cur.rowcount

            for mid in affected_mids:
                item = conn.execute("SELECT * FROM memory_items WHERE id = ?", (mid,)).fetchone()
                if item is None:
                    continue
                remaining_ev = conn.execute(
                    "SELECT * FROM memory_evidence WHERE memory_id = ? ORDER BY id ASC LIMIT 1",
                    (mid,),
                ).fetchone()

                if remaining_ev is not None:
                    conn.execute(
                        """
                        UPDATE memory_items
                        SET primary_message_id = ?, primary_session_id = ?,
                            evidence_quote = ?, evidence_timestamp = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (
                            remaining_ev["message_id"],
                            remaining_ev["session_id"],
                            remaining_ev["quote_excerpt"],
                            remaining_ev["message_timestamp"],
                            mid,
                        ),
                    )
                    continue

                if erase_dependent_memories and item["extraction_method"] != "manual_ui":
                    conn.execute("DELETE FROM memory_items WHERE id = ?", (mid,))
                    self._sync_ltm_compat(conn, remove_id=mid, remove_canonical_key=item["canonical_key"])
                    summary["deleted_memories"] += 1
                else:
                    new_status = (
                        "manual_assertion"
                        if item["extraction_method"] == "manual_ui"
                        else "evidence_deleted"
                    )
                    conn.execute(
                        """
                        UPDATE memory_items
                        SET primary_message_id = NULL, primary_session_id = NULL,
                            evidence_quote = NULL, evidence_timestamp = NULL,
                            verification_status = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (new_status, mid),
                    )
                    updated = conn.execute("SELECT * FROM memory_items WHERE id = ?", (mid,)).fetchone()
                    self._sync_ltm_compat(conn, item_row=updated)
                    summary["downgraded_memories"] += 1

            return summary

    def get_memory_evidence(
        self,
        memory_id: int,
        context_window: int = 1,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve full provenance for a memory_item: original message(s), speaker,
        session ID, timestamp, exact quote(s), and surrounding conversation turns.
        """
        win = max(0, int(context_window))
        with get_connection(self.db_path) as conn:
            item = conn.execute("SELECT * FROM memory_items WHERE id = ?", (memory_id,)).fetchone()
            if item is None:
                return None

            ev_rows = conn.execute(
                """
                SELECT e.*,
                       c.role AS conv_role,
                       c.content AS conv_content,
                       c.session_id AS conv_session_id,
                       c.timestamp AS conv_timestamp
                FROM memory_evidence e
                LEFT JOIN conversations c ON c.id = e.message_id
                WHERE e.memory_id = ?
                ORDER BY e.message_timestamp ASC, e.id ASC
                """,
                (memory_id,),
            ).fetchall()

            evidence_records: List[Dict[str, Any]] = []
            for ev in ev_rows:
                msg_id = ev["message_id"]
                msg_present = ev["conv_content"] is not None
                sid = ev["conv_session_id"] or ev["session_id"] or LEGACY_SESSION_ID
                surrounding_turns: List[Dict[str, Any]] = []

                if msg_present and msg_id is not None and win > 0:
                    prev_rows = conn.execute(
                        """
                        SELECT id, timestamp, role, content, session_id
                        FROM conversations
                        WHERE session_id = ? AND id < ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (sid, msg_id, win),
                    ).fetchall()
                    next_rows = conn.execute(
                        """
                        SELECT id, timestamp, role, content, session_id
                        FROM conversations
                        WHERE session_id = ? AND id > ?
                        ORDER BY id ASC
                        LIMIT ?
                        """,
                        (sid, msg_id, win),
                    ).fetchall()
                    for ctx in list(reversed(prev_rows)) + list(next_rows):
                        surrounding_turns.append(
                            {
                                "message_id": int(ctx["id"]),
                                "speaker": self._speaker_label(ctx["role"]),
                                "role": ctx["role"],
                                "session_id": ctx["session_id"] or LEGACY_SESSION_ID,
                                "timestamp": ctx["timestamp"],
                                "content": ctx["content"],
                            }
                        )

                evidence_records.append(
                    {
                        "evidence_id": int(ev["id"]),
                        "memory_id": int(ev["memory_id"]),
                        "message_id": int(msg_id) if (msg_present and msg_id is not None) else None,
                        "speaker": ev["speaker"],
                        "session_id": sid if msg_present else None,
                        "timestamp": (ev["conv_timestamp"] or ev["message_timestamp"]) if msg_present else None,
                        "quote_excerpt": ev["quote_excerpt"] if msg_present else None,
                        "relation_type": ev["relation_type"],
                        "original_message": ev["conv_content"] if msg_present else None,
                        "message_present": msg_present,
                        "surrounding_turns": surrounding_turns,
                    }
                )

            item_dict = self._row_to_dict(item, evidence_count=len(evidence_records))
            return {
                "memory": item_dict,
                "has_evidence": any(er["message_present"] for er in evidence_records),
                "evidence_status": item_dict.get("verification_status", "manual_assertion"),
                "is_ai_summary": True,
                "evidence": evidence_records,
            }

    def purge_all(self, confirm: bool = False) -> bool:
        """Delete all conversations, sessions, and memories only when explicitly confirmed."""
        if not confirm:
            raise ValueError("Confirmation required: confirm=True must be provided to purge memory.")
        with get_connection(self.db_path) as conn:
            if _table_exists(conn, "memory_evidence"):
                conn.execute("DELETE FROM memory_evidence")
            if _table_exists(conn, "memory_items"):
                conn.execute("DELETE FROM memory_items")
            conn.execute("DELETE FROM conversations")
            if _table_exists(conn, "conversations_fts"):
                conn.execute("INSERT INTO conversations_fts(conversations_fts) VALUES('rebuild')")
            conn.execute("DELETE FROM sessions")
            if _table_exists(conn, "long_term_memory"):
                conn.execute("DELETE FROM long_term_memory")
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title) VALUES (?, ?)",
                (LEGACY_SESSION_ID, "Previous Conversations"),
            )
            return True

    def get_stats(self, session_id: Optional[str] = None) -> Dict[str, int]:
        """Return database counts for conversations, active memories, and sessions."""
        with get_connection(self.db_path) as conn:
            messages = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            facts = conn.execute(
                "SELECT COUNT(*) FROM memory_items WHERE state = 'active'"
            ).fetchone()[0]
            sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            stats = {"messages": messages, "facts": facts, "sessions": sessions}
            if session_id:
                session_messages = conn.execute(
                    "SELECT COUNT(*) FROM conversations WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
                stats["session_messages"] = session_messages
            return stats

    def retrieve_memory_items(
        self,
        query: str,
        limit: int = 10,
        core_limit: int = 4,
        touch_access: bool = True,
        include_inferred: bool = True,
        include_conflicted: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve active canonical memories ranked by keyword overlap, importance,
        verification provenance, and recency.
        """
        max_items = max(1, int(limit))
        with get_connection(self.db_path) as conn:
            allowed_states = "('active', 'conflicted')" if include_conflicted else "('active')"
            rows = conn.execute(
                f"""
                SELECT m.*, COALESCE(ev.cnt, 0) AS evidence_count
                FROM memory_items m
                LEFT JOIN (
                    SELECT memory_id, COUNT(*) AS cnt
                    FROM memory_evidence
                    GROUP BY memory_id
                ) ev ON ev.memory_id = m.id
                WHERE m.state IN {allowed_states}
                """
            ).fetchall()
            if not rows:
                return []

            query_tokens = _tokenize(query or "")
            now = datetime.now(timezone.utc)
            scored: List[tuple[float, float, Dict[str, Any]]] = []

            for row in rows:
                item = self._row_to_dict(row)
                if not include_inferred and item["verification_status"] == "inferred":
                    continue
                item_text = f"{item['key']} {item['value']} {item['category']}"
                item_tokens = _tokenize(item_text)

                overlap_score = 0.0
                if query_tokens:
                    exact_hits = len(query_tokens & item_tokens)
                    partial_hits = sum(
                        0.5
                        for qt in (query_tokens - item_tokens)
                        if any(qt in it or it in qt for it in item_tokens)
                    )
                    overlap_score = ((exact_hits + partial_hits) / len(query_tokens)) * 5.0

                importance_score = (item["importance"] / 5.0) * 1.5
                if item["importance"] >= 4:
                    importance_score += 0.5

                provenance_bonus = 0.0
                if item["verification_status"] in ("verified_conversation", "verified_corroborated"):
                    provenance_bonus = 0.35
                elif item["verification_status"] == "manual_assertion":
                    provenance_bonus = 0.15

                ts = _parse_sqlite_timestamp(item["updated_at"] or item["timestamp"])
                age_days = max(0.0, (now - ts).total_seconds() / 86400.0) if ts else 30.0
                recency_score = 1.0 / (1.0 + (age_days / 14.0))

                total_score = overlap_score + importance_score + provenance_bonus + recency_score
                scored.append((total_score, overlap_score, item))

            if not scored:
                return []

            scored.sort(
                key=lambda triple: (triple[0], triple[2]["importance"], triple[2]["id"]),
                reverse=True,
            )

            core_eligible_statuses = {
                "verified_conversation",
                "verified_corroborated",
                "manual_assertion",
                "unverified_legacy",
            }
            core_cap = min(max(0, int(core_limit)), max_items)
            core_candidates = [
                triple[2]
                for triple in sorted(
                    (
                        t
                        for t in scored
                        if t[2]["importance"] >= 4 and t[2]["verification_status"] in core_eligible_statuses
                    ),
                    key=lambda t: (t[2]["importance"], t[0], t[2]["id"]),
                    reverse=True,
                )
            ][:core_cap]

            selected: List[Dict[str, Any]] = []
            seen_ids = set()

            relevance_slots = max_items - len(core_candidates)
            for _, _, item in scored:
                if len(selected) >= relevance_slots:
                    break
                selected.append(item)
                seen_ids.add(item["id"])

            for core_item in core_candidates:
                if len(selected) >= max_items:
                    break
                if core_item["id"] not in seen_ids:
                    selected.append(core_item)
                    seen_ids.add(core_item["id"])

            for _, _, item in scored:
                if len(selected) >= max_items:
                    break
                if item["id"] not in seen_ids:
                    selected.append(item)
                    seen_ids.add(item["id"])

            if touch_access and selected:
                ids = [item["id"] for item in selected]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"""
                    UPDATE memory_items
                    SET last_accessed = CURRENT_TIMESTAMP,
                        access_count = COALESCE(access_count, 0) + 1
                    WHERE id IN ({placeholders})
                    """,
                    ids,
                )
                if _table_exists(conn, "long_term_memory"):
                    conn.execute(
                        f"""
                        UPDATE long_term_memory
                        SET last_accessed = CURRENT_TIMESTAMP,
                            access_count = COALESCE(access_count, 0) + 1
                        WHERE id IN ({placeholders})
                        """,
                        ids,
                    )

            return selected

    def retrieve_relevant_facts(
        self,
        query: str,
        limit: int = 10,
        core_limit: int = 4,
        touch_access: bool = True,
    ) -> List[Dict[str, Any]]:
        """Backward-compatible wrapper around canonical retrieve_memory_items()."""
        return self.retrieve_memory_items(
            query=query,
            limit=limit,
            core_limit=core_limit,
            touch_access=touch_access,
        )

    # --- Explicit Cross-Session Conversation Search ---

    @staticmethod
    def _speaker_label(role: str) -> str:
        return "USER" if role == "user" else "ASSISTANT"

    def search_conversations(
        self,
        query: str,
        exclude_session_id: Optional[str] = None,
        limit: int = 5,
        max_scan: int = 1000,
    ) -> Dict[str, Any]:
        """
        Explicitly search historical conversations across sessions using exact and
        fuzzy token matching, returning verbatim evidence with surrounding context,
        timestamps, session IDs, and strict USER vs ASSISTANT attribution.
        """
        topic_tokens = _extract_topic_tokens(query)
        max_results = max(1, int(limit))
        scan_cap = max(1, int(max_scan))

        with get_connection(self.db_path) as conn:
            total_in_db = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            if not topic_tokens:
                return {
                    "query": query,
                    "topic_tokens": [],
                    "total_in_db": total_in_db,
                    "scanned_count": 0,
                    "partial_db_scan": total_in_db > 0,
                    "matches": [],
                }

            fts_rows = []
            has_fts = bool(
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'conversations_fts'"
                ).fetchone()
            )
            if has_fts:
                fts_terms = ['"' + tok.replace('"', '""') + '"' for tok in topic_tokens]
                fts_query = " OR ".join(fts_terms)
                try:
                    if exclude_session_id:
                        fts_rows = conn.execute(
                            """
                            SELECT c.id, c.timestamp, c.role, c.content, c.session_id
                            FROM conversations_fts f
                            JOIN conversations c ON c.id = f.rowid
                            WHERE conversations_fts MATCH ?
                              AND (c.session_id != ? OR c.session_id IS NULL)
                            ORDER BY c.id DESC
                            LIMIT ?
                            """,
                            (fts_query, exclude_session_id, scan_cap),
                        ).fetchall()
                    else:
                        fts_rows = conn.execute(
                            """
                            SELECT c.id, c.timestamp, c.role, c.content, c.session_id
                            FROM conversations_fts f
                            JOIN conversations c ON c.id = f.rowid
                            WHERE conversations_fts MATCH ?
                            ORDER BY c.id DESC
                            LIMIT ?
                            """,
                            (fts_query, scan_cap),
                        ).fetchall()
                except sqlite3.OperationalError:
                    fts_rows = []

            if exclude_session_id:
                recent_rows = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE session_id != ? OR session_id IS NULL
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (exclude_session_id, scan_cap),
                ).fetchall()
            else:
                recent_rows = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (scan_cap,),
                ).fetchall()

            rows = []
            seen_candidate_ids = set()
            for r in list(fts_rows) + list(recent_rows):
                if r["id"] not in seen_candidate_ids:
                    seen_candidate_ids.add(r["id"])
                    rows.append(r)
                    if len(rows) >= scan_cap:
                        break

            scanned_count = len(rows)
            scored_hits: List[tuple[float, int, str, Any, List[str], str]] = []

            for row in rows:
                content = _normalize_unicode(row["content"] or "")
                if content.strip().lower() in _TRIVIAL_MESSAGES:
                    continue
                doc_tokens = set(_TOKEN_RE.findall(content.lower()))
                if not doc_tokens:
                    continue

                matched_tokens: List[str] = []
                token_scores: List[float] = []
                used_fuzzy = False

                for qt in topic_tokens:
                    score = _fuzzy_token_score(qt, doc_tokens)
                    if score > 0:
                        matched_tokens.append(qt)
                        token_scores.append(score)
                        if score < 1.0:
                            used_fuzzy = True

                if not matched_tokens:
                    continue

                # When a multi-word query matches only 1 token, require an exact match on a substantial word
                if len(topic_tokens) >= 2 and len(matched_tokens) == 1:
                    if max(token_scores) < 1.0 or len(matched_tokens[0]) < 5:
                        continue

                coverage = sum(token_scores) / len(topic_tokens)
                role_bonus = 0.15 if row["role"] == "user" else 0.0
                final_score = coverage + (0.25 * len(matched_tokens)) + role_bonus
                match_type = "fuzzy" if used_fuzzy else "exact"
                scored_hits.append((final_score, row["id"], row["role"], row, matched_tokens, match_type))

            scored_hits.sort(key=lambda item: (item[0], item[1]), reverse=True)

            matches: List[Dict[str, Any]] = []
            seen_ids = set()
            for _, row_id, role, row, matched_tokens, match_type in scored_hits:
                if len(matches) >= max_results:
                    break
                if row_id in seen_ids:
                    continue
                seen_ids.add(row_id)

                sid = row["session_id"] or LEGACY_SESSION_ID
                prev_row = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE session_id = ? AND id < ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (sid, row_id),
                ).fetchone()
                next_row = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE session_id = ? AND id > ?
                    ORDER BY id ASC
                    LIMIT 1
                    """,
                    (sid, row_id),
                ).fetchone()

                context_items: List[Dict[str, Any]] = []
                for ctx_row in (prev_row, next_row):
                    if ctx_row is not None:
                        context_items.append(
                            {
                                "id": ctx_row["id"],
                                "timestamp": ctx_row["timestamp"],
                                "session_id": ctx_row["session_id"] or LEGACY_SESSION_ID,
                                "role": ctx_row["role"],
                                "speaker": self._speaker_label(ctx_row["role"]),
                                "content": _truncate_snippet(ctx_row["content"] or ""),
                            }
                        )

                matches.append(
                    {
                        "id": row_id,
                        "timestamp": row["timestamp"],
                        "session_id": sid,
                        "role": role,
                        "speaker": self._speaker_label(role),
                        "content": _truncate_snippet(row["content"] or "", max_len=360),
                        "match_type": match_type,
                        "matched_tokens": matched_tokens,
                        "context": context_items,
                    }
                )

            return {
                "query": query,
                "topic_tokens": topic_tokens,
                "total_in_db": total_in_db,
                "scanned_count": scanned_count,
                "partial_db_scan": total_in_db > scanned_count,
                "matches": matches,
            }

    def get_recent_user_topics(
        self,
        exclude_session_id: Optional[str] = None,
        limit: int = 8,
        max_scan: int = 500,
    ) -> Dict[str, Any]:
        """Return recent non-trivial USER questions/statements across prior sessions."""
        max_results = max(1, int(limit))
        scan_cap = max(1, int(max_scan))
        with get_connection(self.db_path) as conn:
            total_in_db = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            if exclude_session_id:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE role = 'user' AND (session_id != ? OR session_id IS NULL)
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    (exclude_session_id, scan_cap),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE role = 'user'
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    (scan_cap,),
                ).fetchall()

            items: List[Dict[str, Any]] = []
            seen_norm = set()
            for row in rows:
                text = (row["content"] or "").strip()
                norm = text.lower()
                if len(text) < 8 or norm in _TRIVIAL_MESSAGES or norm in seen_norm:
                    continue
                seen_norm.add(norm)
                items.append(
                    {
                        "id": row["id"],
                        "timestamp": row["timestamp"],
                        "session_id": row["session_id"] or LEGACY_SESSION_ID,
                        "role": "user",
                        "speaker": "USER",
                        "content": _truncate_snippet(text, max_len=240),
                    }
                )
                if len(items) >= max_results:
                    break

            return {
                "total_in_db": total_in_db,
                "scanned_count": len(rows),
                "partial_db_scan": total_in_db > len(rows),
                "items": items,
            }

    def get_latest_previous_session_context(
        self,
        exclude_session_id: Optional[str] = None,
        limit_messages: int = 6,
    ) -> Dict[str, Any]:
        """
        Retrieve the most recent prior session (excluding active session) and its
        chronological USER/ASSISTANT turns, ordered by timestamp DESC, id DESC.
        """
        max_msgs = max(2, int(limit_messages))
        with get_connection(self.db_path) as conn:
            total_in_db = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]

            if exclude_session_id:
                candidate_rows = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE role = 'user' AND (session_id != ? OR session_id IS NULL)
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 100
                    """,
                    (exclude_session_id,),
                ).fetchall()
            else:
                candidate_rows = conn.execute(
                    """
                    SELECT id, timestamp, role, content, session_id
                    FROM conversations
                    WHERE role = 'user'
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 100
                    """
                ).fetchall()

            latest_user_row = None
            for row in candidate_rows:
                text = (row["content"] or "").strip()
                if len(text) >= 6 and text.lower() not in _TRIVIAL_MESSAGES:
                    latest_user_row = row
                    break
            if latest_user_row is None and candidate_rows:
                latest_user_row = candidate_rows[0]

            if latest_user_row is None:
                return {
                    "total_in_db": total_in_db,
                    "session_id": None,
                    "latest_user_message": None,
                    "turns": [],
                }

            target_session = latest_user_row["session_id"] or LEGACY_SESSION_ID
            session_rows = conn.execute(
                """
                SELECT id, timestamp, role, content, session_id
                FROM conversations
                WHERE session_id = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (target_session, max_msgs),
            ).fetchall()

            turns = [
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "session_id": r["session_id"] or LEGACY_SESSION_ID,
                    "role": r["role"],
                    "speaker": self._speaker_label(r["role"]),
                    "content": _truncate_snippet(r["content"] or "", max_len=280),
                }
                for r in reversed(session_rows)
            ]

            return {
                "total_in_db": total_in_db,
                "session_id": target_session,
                "latest_user_message": {
                    "id": latest_user_row["id"],
                    "timestamp": latest_user_row["timestamp"],
                    "session_id": target_session,
                    "role": "user",
                    "speaker": "USER",
                    "content": _truncate_snippet(latest_user_row["content"] or "", max_len=280),
                },
                "turns": turns,
            }


memory_service = MemoryService()
