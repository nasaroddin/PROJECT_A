# Memory Schema & Centralized SQLite Connection Helper
# Uses Python's built-in sqlite3 with versioned, non-destructive migrations.

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Iterator, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "memory.db"
BACKUP_DIR = PROJECT_ROOT / "data" / "backups"
CURRENT_SCHEMA_VERSION = 4
LEGACY_SESSION_ID = "legacy-session"


@contextmanager
def get_connection(
    db_path: Optional[Union[Path, str]] = None,
) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection and guarantee commit/rollback and close."""
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 10000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def is_fts5_available(conn: Optional[sqlite3.Connection] = None) -> bool:
    """Return True if SQLite FTS5 is compiled into the active SQLite runtime."""
    owns_conn = conn is None
    target_conn = conn if conn is not None else sqlite3.connect(":memory:")
    try:
        opts = {row[0] for row in target_conn.execute("PRAGMA compile_options").fetchall()}
        if any("FTS5" in opt.upper() for opt in opts):
            return True
        try:
            target_conn.execute("CREATE VIRTUAL TABLE temp._fts5_probe USING fts5(x)")
            target_conn.execute("DROP TABLE temp._fts5_probe")
            return True
        except sqlite3.OperationalError:
            return False
    finally:
        if owns_conn:
            target_conn.close()


def backup_database(
    src_path: Optional[Union[Path, str]] = None,
    backup_dir: Optional[Union[Path, str]] = None,
    prefix: str = "memory_backup",
) -> Path:
    """Create and integrity-check a SQLite backup using SQLite's online backup API."""
    source = Path(src_path) if src_path is not None else DB_PATH
    if not source.exists():
        raise FileNotFoundError(f"Source database does not exist: {source}")

    dest_dir = Path(backup_dir) if backup_dir is not None else BACKUP_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    dest = dest_dir / f"{prefix}_{ts}.db"

    src_conn = sqlite3.connect(str(source), timeout=10.0)
    dst_conn = sqlite3.connect(str(dest), timeout=10.0)
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()

    verify_conn = sqlite3.connect(str(dest), timeout=10.0)
    try:
        status = verify_conn.execute("PRAGMA integrity_check").fetchone()[0]
        if status != "ok":
            raise sqlite3.DatabaseError(f"Backup integrity check failed: {status}")
    finally:
        verify_conn.close()

    return dest


def _get_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _ensure_base_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            role TEXT,
            content TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS long_term_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            key TEXT,
            value TEXT,
            importance INTEGER DEFAULT 1
        )
        """
    )


def _migrate_to_v1(conn: sqlite3.Connection) -> None:
    """Add sessions table and non-destructively link existing conversations."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT DEFAULT 'New Chat',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO sessions (id, title) VALUES (?, ?)",
        (LEGACY_SESSION_ID, "Previous Conversations"),
    )

    conv_cols = _get_columns(conn, "conversations")
    if "session_id" not in conv_cols:
        conn.execute(
            "ALTER TABLE conversations ADD COLUMN session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE"
        )

    conn.execute(
        "UPDATE conversations SET session_id = ? WHERE session_id IS NULL",
        (LEGACY_SESSION_ID,),
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversations_session_id ON conversations (session_id, id)"
    )
    conn.execute("PRAGMA user_version = 1")


def _migrate_to_v2(conn: sqlite3.Connection) -> None:
    """Extend long_term_memory with canonical keys, categories, source, and access tracking."""
    ltm_cols = _get_columns(conn, "long_term_memory")
    alterations = [
        ("canonical_key", "TEXT"),
        ("category", "TEXT DEFAULT 'general'"),
        ("source", "TEXT DEFAULT 'manual'"),
        ("updated_at", "DATETIME"),
        ("last_accessed", "DATETIME"),
        ("access_count", "INTEGER DEFAULT 0"),
    ]
    for col_name, col_def in alterations:
        if col_name not in ltm_cols:
            conn.execute(f"ALTER TABLE long_term_memory ADD COLUMN {col_name} {col_def}")

    conn.execute(
        "UPDATE long_term_memory SET canonical_key = lower(trim(key)) WHERE canonical_key IS NULL AND key IS NOT NULL"
    )
    conn.execute(
        "UPDATE long_term_memory SET updated_at = COALESCE(timestamp, CURRENT_TIMESTAMP) WHERE updated_at IS NULL"
    )
    conn.execute(
        "UPDATE long_term_memory SET category = 'general' WHERE category IS NULL"
    )
    conn.execute(
        "UPDATE long_term_memory SET source = 'manual' WHERE source IS NULL"
    )
    conn.execute(
        "UPDATE long_term_memory SET access_count = 0 WHERE access_count IS NULL"
    )

    # Deduplicate any legacy colliding canonical_key rows before adding the unique index.
    conn.execute(
        """
        DELETE FROM long_term_memory
        WHERE canonical_key IS NOT NULL
          AND id NOT IN (
              SELECT id FROM (
                  SELECT id, canonical_key,
                         ROW_NUMBER() OVER (
                             PARTITION BY canonical_key
                             ORDER BY importance DESC, id DESC
                         ) AS rn
                  FROM long_term_memory
                  WHERE canonical_key IS NOT NULL
              )
              WHERE rn = 1
          )
        """
    )

    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_ltm_canonical_key ON long_term_memory (canonical_key) WHERE canonical_key IS NOT NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ltm_category_importance ON long_term_memory (category, importance DESC)"
    )
    conn.execute("PRAGMA user_version = 2")


def _ensure_fts5_sync(conn: sqlite3.Connection) -> bool:
    """Create conversations_fts and INSERT/UPDATE/DELETE sync triggers when FTS5 is available."""
    if not is_fts5_available(conn):
        return False

    fts_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'conversations_fts'"
    ).fetchone()

    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS conversations_fts USING fts5(
            content,
            content='conversations',
            content_rowid='id',
            tokenize='unicode61'
        )
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS conv_fts_ai
        AFTER INSERT ON conversations
        BEGIN
            INSERT INTO conversations_fts(rowid, content)
            VALUES (new.id, COALESCE(new.content, ''));
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS conv_fts_ad
        AFTER DELETE ON conversations
        BEGIN
            INSERT INTO conversations_fts(conversations_fts, rowid, content)
            VALUES ('delete', old.id, COALESCE(old.content, ''));
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS conv_fts_au
        AFTER UPDATE ON conversations
        BEGIN
            INSERT INTO conversations_fts(conversations_fts, rowid, content)
            VALUES ('delete', old.id, COALESCE(old.content, ''));
            INSERT INTO conversations_fts(rowid, content)
            VALUES (new.id, COALESCE(new.content, ''));
        END
        """
    )
    if not fts_exists:
        conn.execute("INSERT INTO conversations_fts(conversations_fts) VALUES('rebuild')")
    return True


def _migrate_to_v3(conn: sqlite3.Connection) -> None:
    """
    Upgrade to Evidence-Based Memory schema v3 while preserving all sessions,
    conversations, and legacy long_term_memory rows without inventing provenance.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_key TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general' CHECK(category IN (
                'fact', 'preference', 'goal', 'project', 'decision', 'general'
            )),
            memory_type TEXT NOT NULL CHECK(memory_type IN (
                'explicit_user_fact',
                'user_preference',
                'discussed_topic',
                'inference',
                'manual_user_assertion'
            )),
            speaker TEXT NOT NULL DEFAULT 'USER' CHECK(speaker IN ('USER')),
            primary_message_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
            primary_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
            evidence_quote TEXT,
            evidence_timestamp DATETIME,
            importance INTEGER NOT NULL DEFAULT 1 CHECK(importance BETWEEN 1 AND 5),
            confidence REAL CHECK(confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
            extraction_method TEXT NOT NULL DEFAULT 'manual_ui',
            verification_status TEXT NOT NULL CHECK(verification_status IN (
                'verified_conversation',
                'manual_assertion',
                'verified_corroborated',
                'inferred',
                'unverified_paraphrase',
                'unverified_legacy',
                'conflicted',
                'retracted',
                'evidence_deleted'
            )),
            state TEXT NOT NULL DEFAULT 'active' CHECK(state IN (
                'active',
                'superseded',
                'conflicted',
                'retracted'
            )),
            superseded_by INTEGER REFERENCES memory_items(id) ON DELETE SET NULL,
            conflict_group_id TEXT,
            source TEXT NOT NULL DEFAULT 'manual',
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_accessed DATETIME,
            access_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_id INTEGER NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
            message_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
            session_id TEXT,
            speaker TEXT NOT NULL CHECK(speaker IN ('USER')),
            quote_excerpt TEXT NOT NULL,
            message_timestamp DATETIME NOT NULL,
            relation_type TEXT NOT NULL DEFAULT 'supports' CHECK(relation_type IN (
                'supports',
                'corroborates',
                'supersedes',
                'contradicts',
                'retracts'
            )),
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_mi_unique_resolved_key
        ON memory_items (canonical_key)
        WHERE state = 'active' AND verification_status != 'conflicted'
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_mi_type_status_imp
        ON memory_items (memory_type, verification_status, state, importance DESC)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_mi_conflict_group
        ON memory_items (conflict_group_id)
        WHERE conflict_group_id IS NOT NULL
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_me_memory_id ON memory_evidence (memory_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_me_message_id ON memory_evidence (message_id)"
    )

    # Non-destructively copy any legacy long_term_memory rows without inventing provenance.
    # long_term_memory itself is retained intact during Phase 1 as a compatibility layer.
    ltm_count = conn.execute("SELECT COUNT(*) FROM long_term_memory").fetchone()[0]
    if ltm_count > 0:
        conn.execute(
            """
            INSERT OR IGNORE INTO memory_items (
                id,
                canonical_key,
                key,
                value,
                category,
                memory_type,
                speaker,
                primary_message_id,
                primary_session_id,
                evidence_quote,
                evidence_timestamp,
                importance,
                confidence,
                extraction_method,
                verification_status,
                state,
                superseded_by,
                conflict_group_id,
                source,
                timestamp,
                updated_at,
                last_accessed,
                access_count
            )
            SELECT
                id,
                COALESCE(NULLIF(trim(canonical_key), ''), NULLIF(lower(trim(key)), ''), 'legacy_' || id),
                COALESCE(NULLIF(trim(key), ''), 'legacy_key_' || id),
                COALESCE(value, ''),
                CASE
                    WHEN lower(trim(COALESCE(category, 'general'))) IN ('fact', 'preference', 'goal', 'project', 'decision', 'general')
                    THEN lower(trim(category))
                    ELSE 'general'
                END,
                CASE
                    WHEN lower(trim(COALESCE(source, 'manual'))) = 'manual' THEN 'manual_user_assertion'
                    WHEN lower(trim(COALESCE(category, 'general'))) = 'preference' THEN 'user_preference'
                    ELSE 'explicit_user_fact'
                END,
                'USER',
                NULL,
                NULL,
                NULL,
                NULL,
                MIN(5, MAX(1, COALESCE(importance, 1))),
                CASE
                    WHEN lower(trim(COALESCE(source, 'manual'))) = 'manual' THEN NULL
                    ELSE 0.5
                END,
                CASE
                    WHEN lower(trim(COALESCE(source, 'manual'))) = 'manual' THEN 'manual_ui'
                    ELSE 'legacy_migration'
                END,
                CASE
                    WHEN lower(trim(COALESCE(source, 'manual'))) = 'manual' THEN 'manual_assertion'
                    ELSE 'unverified_legacy'
                END,
                'active',
                NULL,
                NULL,
                COALESCE(NULLIF(lower(trim(source)), ''), 'manual'),
                COALESCE(timestamp, CURRENT_TIMESTAMP),
                COALESCE(updated_at, timestamp, CURRENT_TIMESTAMP),
                last_accessed,
                COALESCE(access_count, 0)
            FROM long_term_memory
            """
        )

    migrated_count = conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0]
    if migrated_count < ltm_count:
        raise sqlite3.IntegrityError(
            f"v3 migration parity check failed: memory_items={migrated_count} < long_term_memory={ltm_count}"
        )

    _ensure_fts5_sync(conn)
    conn.execute("PRAGMA user_version = 3")


def _migrate_to_v4(conn: sqlite3.Connection) -> None:
    """Ensure memory_items.verification_status CHECK constraint includes 'retracted'."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memory_items'"
    ).fetchone()
    ddl = row["sql"] if row and row["sql"] else ""
    if "'retracted'" in ddl and ddl.count("'retracted'") >= 2:
        conn.execute("PRAGMA user_version = 4")
        return

    prior_count = conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0]
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(
        """
        CREATE TABLE memory_items_v4 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_key TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general' CHECK(category IN (
                'fact', 'preference', 'goal', 'project', 'decision', 'general'
            )),
            memory_type TEXT NOT NULL CHECK(memory_type IN (
                'explicit_user_fact',
                'user_preference',
                'discussed_topic',
                'inference',
                'manual_user_assertion'
            )),
            speaker TEXT NOT NULL DEFAULT 'USER' CHECK(speaker IN ('USER')),
            primary_message_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
            primary_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
            evidence_quote TEXT,
            evidence_timestamp DATETIME,
            importance INTEGER NOT NULL DEFAULT 1 CHECK(importance BETWEEN 1 AND 5),
            confidence REAL CHECK(confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
            extraction_method TEXT NOT NULL DEFAULT 'manual_ui',
            verification_status TEXT NOT NULL CHECK(verification_status IN (
                'verified_conversation',
                'manual_assertion',
                'verified_corroborated',
                'inferred',
                'unverified_paraphrase',
                'unverified_legacy',
                'conflicted',
                'retracted',
                'evidence_deleted'
            )),
            state TEXT NOT NULL DEFAULT 'active' CHECK(state IN (
                'active',
                'superseded',
                'conflicted',
                'retracted'
            )),
            superseded_by INTEGER REFERENCES memory_items_v4(id) ON DELETE SET NULL,
            conflict_group_id TEXT,
            source TEXT NOT NULL DEFAULT 'manual',
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_accessed DATETIME,
            access_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute("INSERT INTO memory_items_v4 SELECT * FROM memory_items")
    conn.execute("DROP TABLE memory_items")
    conn.execute("ALTER TABLE memory_items_v4 RENAME TO memory_items")
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_mi_unique_resolved_key
        ON memory_items (canonical_key)
        WHERE state = 'active' AND verification_status != 'conflicted'
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_mi_type_status_imp
        ON memory_items (memory_type, verification_status, state, importance DESC)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_mi_conflict_group
        ON memory_items (conflict_group_id)
        WHERE conflict_group_id IS NOT NULL
        """
    )
    conn.execute("PRAGMA foreign_keys = ON")

    post_count = conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0]
    if post_count != prior_count:
        raise sqlite3.IntegrityError(f"v4 rebuild parity failed: {post_count} != {prior_count}")
    fk_issues = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_issues:
        raise sqlite3.IntegrityError(f"v4 rebuild FK check failed: {fk_issues}")

    conn.execute("PRAGMA user_version = 4")


def init_db(db_path: Optional[Union[Path, str]] = None) -> int:
    """Initialize SQLite tables and run idempotent schema migrations."""
    with get_connection(db_path) as conn:
        _ensure_base_tables(conn)
        version = conn.execute("PRAGMA user_version").fetchone()[0]

        if version < 1:
            _migrate_to_v1(conn)
            version = 1

        if version < 2:
            _migrate_to_v2(conn)
            version = 2

        if version < 3:
            _migrate_to_v3(conn)
            version = 3

        if version < 4:
            _migrate_to_v4(conn)
            version = 4

        return version


if __name__ == "__main__":
    final_version = init_db()
    print(f"Database initialized at {DB_PATH} (schema v{final_version}).")
