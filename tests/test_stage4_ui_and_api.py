import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import src.app.memory.database as db_mod
from src.app.core.config import settings
from src.app.main import app
from src.app.memory.memory_service import memory_service


class TestStage4FrontendAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self._tmpdir.name) / "stage4_test.db"
        shutil.copy2(db_mod.DB_PATH, self.temp_db)

        self._orig_db_path = db_mod.DB_PATH
        self._orig_svc_path = memory_service.db_path
        orig_conn = sqlite3.connect(str(self._orig_db_path))
        self.baseline_msgs = orig_conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        self.baseline_facts = orig_conn.execute(
            "SELECT COUNT(*) FROM memory_items WHERE state = 'active'"
        ).fetchone()[0]
        self.baseline_prefs = orig_conn.execute(
            "SELECT COUNT(*) FROM memory_items WHERE state = 'active' AND category = 'preference'"
        ).fetchone()[0]
        orig_conn.close()
        db_mod.DB_PATH = self.temp_db
        memory_service.db_path = self.temp_db

    def tearDown(self) -> None:
        db_mod.DB_PATH = self._orig_db_path
        memory_service.db_path = self._orig_svc_path
        self._tmpdir.cleanup()

    def test_status_exposes_real_model_and_stats(self) -> None:
        with TestClient(app) as client:
            status = client.get("/api/status")
            self.assertEqual(status.status_code, 200)
            body = status.json()
            self.assertEqual(body["status"], "online")
            self.assertEqual(body["model"], settings.LLM_MODEL)

            stats = client.get("/memory/stats")
            self.assertEqual(stats.status_code, 200)
            s = stats.json()
            self.assertGreaterEqual(s["messages"], 79)
            self.assertEqual(s["messages"], self.baseline_msgs)
            self.assertEqual(s["facts"], self.baseline_facts)

    def test_index_html_contains_stage4_memory_dashboard_and_session_hooks(self) -> None:
        with TestClient(app) as client:
            res = client.get("/")
            self.assertEqual(res.status_code, 200)
            html = res.text

            required_ids = [
                'id="chat-view"',
                'id="memory-view"',
                'id="memory-groups"',
                'id="memory-search"',
                'id="memory-filters"',
                'id="memory-form-card"',
                'id="memory-feedback"',
                'id="sessions-list"',
                'id="stat-active-model"',
                'id="stat-active-session"',
                'id="stat-total-messages"',
                'id="stat-total-facts"',
                'id="mobile-menu-btn"',
            ]
            for marker in required_ids:
                self.assertIn(marker, html, f"Missing UI element {marker}")

            for category in ["fact", "preference", "goal", "project", "decision", "general"]:
                self.assertIn(f'data-category="{category}"', html)

            css_res = client.get("/static/css/simple.css")
            self.assertEqual(css_res.status_code, 200)
            self.assertIn(".memory-dashboard", css_res.text)
            self.assertIn(".mobile-topbar", css_res.text)

    def test_memory_dashboard_crud_and_privacy_rejection_flow(self) -> None:
        with TestClient(app) as client:
            # Add across categories
            for key, val, cat, imp in [
                ("laptop_ram", "8 GB RAM", "fact", 5),
                ("ui_theme", "Wayne Manor dark and gold", "preference", 4),
                ("year_goal", "Ship Alfred v2", "goal", 5),
                ("project_a", "Personal AI assistant", "project", 4),
                ("db_choice", "SQLite WAL mode", "decision", 4),
                ("timezone", "IST", "general", 2),
            ]:
                r = client.post("/memory/fact", json={"key": key, "value": val, "category": cat, "importance": imp})
                self.assertEqual(r.status_code, 200)

            # Privacy Guard block
            blocked = client.post("/memory/fact", json={"key": "secret_note", "value": "My password is Password123!", "category": "fact", "importance": 3})
            self.assertEqual(blocked.status_code, 400)
            self.assertIn("Blocked sensitive", blocked.json()["detail"])

            # Filter & search
            prefs = client.get("/memory/list?category=preference").json()["facts"]
            self.assertEqual(len(prefs), self.baseline_prefs + 1)
            self.assertTrue(any(p["key"] == "ui_theme" for p in prefs))

            search = client.get("/memory/list?q=SQLite").json()["facts"]
            self.assertEqual(len(search), 1)
            self.assertEqual(search[0]["key"], "db_choice")

            # Edit & delete
            target_id = search[0]["id"]
            upd = client.patch(f"/memory/{target_id}", json={"value": "SQLite WAL + FTS-free ranking", "importance": 5})
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["fact"]["importance"], 5)

            dele = client.delete(f"/memory/{target_id}")
            self.assertEqual(dele.status_code, 200)
            self.assertEqual(client.get("/memory/stats").json()["facts"], self.baseline_facts + 5)

    def test_mobile_viewport_keyboard_and_fixed_composer_hooks(self) -> None:
        with TestClient(app) as client:
            html = client.get("/").text
            css = client.get("/static/css/simple.css").text

            for html_marker in [
                "viewport-fit=cover",
                "interactive-widget=resizes-content",
                "simple.css?v=20261218b",
                "placeholder=\"Message Alfred...\"",
                "initMobileViewport()",
                "syncMobileViewport(",
                "window.visualViewport",
                "window.innerWidth > 768",
                "window.addEventListener('scroll'",
                "--app-height",
                "--vv-offset-top",
                "is-keyboard-open",
            ]:
                self.assertIn(html_marker, html, f"Missing mobile viewport hook: {html_marker}")

            for css_marker in [
                "100dvh",
                "env(safe-area-inset-top)",
                "env(safe-area-inset-bottom)",
                "var(--app-height, 100dvh)",
                "var(--vv-offset-top, 0px)",
                "overflow-wrap: anywhere;",
                "flex: 1 1 0%;",
                "min-height: 0;",
                "margin: auto;",
                "text-overflow: ellipsis;",
                "body.is-keyboard-open .chat-input",
                "body.is-keyboard-open .welcome-icon",
                "overscroll-behavior: contain;",
            ]:
                self.assertIn(css_marker, css, f"Missing mobile responsive CSS rule: {css_marker}")


if __name__ == "__main__":
    unittest.main()
