# Memory Schema
# We will use sqlite3 (included in Python) for the storage engine.

import sqlite3
from pathlib import Path

DB_PATH = Path("data/memory.db")

def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                role TEXT,
                content TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS long_term_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                key TEXT,
                value TEXT,
                importance INTEGER DEFAULT 1
            )
        """)
        conn.commit()

if __name__ == "__main__":
    init_db()
    print("Database initialized.")
