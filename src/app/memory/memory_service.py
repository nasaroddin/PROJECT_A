import sqlite3
from pathlib import Path

DB_PATH = Path("data/memory.db")

class MemoryService:
    def __init__(self):
        self.db_path = DB_PATH

    def add_message(self, role: str, content: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO conversations (role, content) VALUES (?, ?)",
                (role, content)
            )
            conn.commit()

    def get_recent_history(self, limit: int = 10):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT role, content FROM conversations ORDER BY id DESC LIMIT ?",
                (limit,)
            )
            rows = cursor.fetchall()
            # Return in chronological order
            return [{"role": row[0], "content": row[1]} for row in reversed(rows)]

    def store_fact(self, key: str, value: str, importance: int = 1):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO long_term_memory (key, value, importance) VALUES (?, ?, ?)",
                (key, value, importance)
            )
            conn.commit()

    def recall_facts(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM long_term_memory ORDER BY importance DESC")
            return {row[0]: row[1] for row in cursor.fetchall()}

memory_service = MemoryService()
