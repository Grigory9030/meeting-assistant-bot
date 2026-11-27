import json
from pathlib import Path
import re
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .config import Settings, UserError


RECORDING_NAME = re.compile(r"meeting_[0-9]{8}_[0-9]{6}_[a-f0-9]{8}\.ogg\Z")


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    filename: str
    user_id: int = Field(gt=0)
    project_id: str | None = None
    model_alias: str | None = None

    def source(self, settings: Settings) -> Path:
        directory = settings.root / "recordings"
        path = directory / self.filename
        if not RECORDING_NAME.fullmatch(self.filename) or path.resolve().parent != directory or not path.is_file():
            raise UserError("Локальная запись отсутствует или имеет неверное имя.")
        return path


def enqueue(settings: Settings, job: Job) -> Path:
    job.source(settings)
    if job.user_id not in settings.allowed_users:
        raise UserError("Получатель должен входить в ALLOWED_USER_IDS.")
    inbox = settings.root / "recordings" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    name = uuid4().hex
    temporary = inbox / f"{name}.tmp"
    ready = inbox / f"{name}.json"
    try:
        temporary.write_text(json.dumps(job.model_dump(), ensure_ascii=False), encoding="utf-8")
        temporary.replace(ready)
    finally:
        temporary.unlink(missing_ok=True)
    return ready
