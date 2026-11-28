from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4

from pydantic import TypeAdapter

from .schemas import MeetingTask


TASKS = TypeAdapter(list[MeetingTask])
APPROVAL_TTL = 7 * 86400
MODES = {"auto": "Авто", "meeting": "Разбор встреч", "consultant": "Консультант"}


@dataclass(frozen=True)
class Approval:
    project_id: str
    meeting_date: date
    tasks: list[MeetingTask]


class State:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS preferences (
                    user_id INTEGER PRIMARY KEY, project_id TEXT, model_alias TEXT
                );
                CREATE TABLE IF NOT EXISTS modes (
                    user_id INTEGER PRIMARY KEY, mode TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL,
                    project_id TEXT NOT NULL, meeting_date TEXT NOT NULL, tasks TEXT NOT NULL,
                    status TEXT NOT NULL, created REAL NOT NULL
                );
            """)
            db.execute("UPDATE approvals SET status = 'pending' WHERE status = 'saving'")
            self.prune(db)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def prune(self, db: sqlite3.Connection) -> None:
        db.execute("DELETE FROM approvals WHERE created < ? AND status != 'saving'",
                   (time() - APPROVAL_TTL,))

    def preferences(self, user_id: int) -> tuple[str | None, str | None]:
        with self.connect() as db:
            row = db.execute("SELECT project_id, model_alias FROM preferences WHERE user_id = ?",
                             (user_id,)).fetchone()
        return row or (None, None)

    def set_preference(self, user_id: int, key: str, value: str) -> None:
        if key not in {"project_id", "model_alias"}:
            raise ValueError("Неизвестная настройка пользователя.")
        with self.connect() as db:
            db.execute(f"""
                INSERT INTO preferences (user_id, {key}) VALUES (?, ?)
                ON CONFLICT(user_id) DO UPDATE SET {key} = excluded.{key}
            """, (user_id, value))

    def mode(self, user_id: int) -> str:
        with self.connect() as db:
            row = db.execute("SELECT mode FROM modes WHERE user_id = ?", (user_id,)).fetchone()
        return row[0] if row and row[0] in MODES else "auto"

    def set_mode(self, user_id: int, mode: str) -> None:
        if mode not in MODES:
            raise ValueError("Неизвестный режим бота.")
        with self.connect() as db:
            db.execute("""
                INSERT INTO modes (user_id, mode) VALUES (?, ?)
                ON CONFLICT(user_id) DO UPDATE SET mode = excluded.mode
            """, (user_id, mode))

    def create(
        self, user_id: int, chat_id: int, project_id: str, meeting_date: date,
        tasks: list[MeetingTask],
    ) -> str:
        approval_id = uuid4().hex
        with self.connect() as db:
            self.prune(db)
            db.execute("INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)", (
                approval_id, user_id, chat_id, project_id, meeting_date.isoformat(),
                TASKS.dump_json(tasks).decode("utf-8"), time(),
            ))
        return approval_id

    def take(self, approval_id: str, user_id: int, chat_id: int, action: str) -> tuple[str, Approval | None]:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.prune(db)
            row = db.execute(
                "SELECT status, project_id, meeting_date, tasks FROM approvals WHERE id = ? AND user_id = ? AND chat_id = ?",
                (approval_id, user_id, chat_id),
            ).fetchone()
            if row is None:
                return "missing", None
            status, project_id, meeting_date, tasks = row
            if status != "pending":
                return status, None
            if action == "cancel":
                db.execute("UPDATE approvals SET status = 'cancelled', tasks = '[]' WHERE id = ?", (approval_id,))
                return "cancelled", None
            db.execute("UPDATE approvals SET status = 'saving' WHERE id = ?", (approval_id,))
            return "claimed", Approval(project_id, date.fromisoformat(meeting_date), TASKS.validate_json(tasks))

    def finish(self, approval_id: str, success: bool) -> None:
        with self.connect() as db:
            if success:
                db.execute("UPDATE approvals SET status = 'saved', tasks = '[]' WHERE id = ?", (approval_id,))
            else:
                db.execute("UPDATE approvals SET status = 'pending' WHERE id = ?", (approval_id,))
