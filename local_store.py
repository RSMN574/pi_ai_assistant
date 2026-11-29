import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LocalStore:
    def __init__(self, path=None):
        self.path = Path(
            path or str(Path.home() / ".pi_ai_assistant" / "assistant.db")
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
        )
        self.connection.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                due_at TEXT,
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL,
                completed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_reminders_status_due
            ON reminders(status, due_at);
            """
        )
        self.connection.commit()

    def add_conversation(self, role, content):
        self.connection.execute(
            "INSERT INTO conversations(role, content, created_at) "
            "VALUES (?, ?, ?)",
            (role, content[:50000], utc_now()),
        )
        self.connection.commit()

    def get_conversations(self, limit=100):
        rows = self.connection.execute(
            "SELECT role, content, created_at "
            "FROM conversations "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def clear_conversations(self):
        self.connection.execute("DELETE FROM conversations")
        self.connection.commit()

    def add_memory(self, content):
        cursor = self.connection.execute(
            "INSERT INTO memories(content, created_at) VALUES (?, ?)",
            (content[:10000], utc_now()),
        )
        self.connection.commit()
        return cursor.lastrowid

    def get_memories(self, limit=100):
        rows = self.connection.execute(
            "SELECT id, content, created_at FROM memories "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def clear_memories(self):
        self.connection.execute("DELETE FROM memories")
        self.connection.commit()

    def add_reminder(self, title, due_at=None):
        cursor = self.connection.execute(
            "INSERT INTO reminders(title, due_at, status, created_at) "
            "VALUES (?, ?, 'open', ?)",
            (title[:500], due_at, utc_now()),
        )
        self.connection.commit()
        return cursor.lastrowid

    def list_reminders(self, include_completed=False):
        if include_completed:
            rows = self.connection.execute(
                "SELECT * FROM reminders ORDER BY "
                "CASE WHEN due_at IS NULL THEN 1 ELSE 0 END, "
                "due_at ASC, id ASC"
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM reminders WHERE status='open' "
                "ORDER BY "
                "CASE WHEN due_at IS NULL THEN 1 ELSE 0 END, "
                "due_at ASC, id ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def complete_reminder(self, reminder_id):
        self.connection.execute(
            "UPDATE reminders SET status='completed', completed_at=? "
            "WHERE id=?",
            (utc_now(), reminder_id),
        )
        self.connection.commit()

    def postpone_reminder(self, reminder_id, due_at):
        self.connection.execute(
            "UPDATE reminders SET due_at=? WHERE id=?",
            (due_at, reminder_id),
        )
        self.connection.commit()

    def close(self):
        self.connection.close()
