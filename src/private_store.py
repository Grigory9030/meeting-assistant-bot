from datetime import datetime
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .config import PROJECT_ID, UserError


logger = logging.getLogger(__name__)


def private_path(root: Path, category: str, project_id: str, *parts: str) -> Path:
    if not PROJECT_ID.fullmatch(project_id):
        raise UserError("Некорректный ID проекта.")
    path = root.resolve() / "private_data" / category / project_id
    path = path.joinpath(*parts)
    if path.resolve() != path:
        raise UserError("Локальное хранилище проекта должно находиться внутри private_data.")
    return path


def write_private_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".pending-", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class MeetingArchive:
    def __init__(self, root: Path):
        self.root = root

    def save(self, project_id: str, user_id: int, recorded_at: datetime, transcript: str) -> None:
        day = recorded_at.strftime("%Y-%m-%d %H-%M-%S")
        name = f"Созвон {day} {uuid4().hex[:8]}.json"
        path = private_path(self.root, "meeting_archive", project_id, str(user_id), name)
        write_private_json(path, {"дата": recorded_at.isoformat(), "транскрипт": transcript})

    def documents(self, project_id: str, user_id: int) -> list[tuple[str, str]]:
        directory = private_path(self.root, "meeting_archive", project_id, str(user_id))
        items = []
        for path in sorted(directory.glob("Созвон *.json")):
            if path.is_symlink():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(record, dict) and isinstance(record.get("транскрипт"), str):
                    items.append((path.name, record["транскрипт"]))
            except (OSError, ValueError):
                logger.warning("Не удалось прочитать запись из архива встреч.")
        return items
