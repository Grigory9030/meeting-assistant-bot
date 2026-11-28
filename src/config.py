from dataclasses import dataclass, field
from pathlib import Path
import os
import re
from typing import Annotated

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, field_validator


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ID = re.compile(r"[a-z0-9_-]{1,24}")
DriveId = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9_-]{1,150}$")]
FolderPrefix = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DEFAULT_DRIVE_MAX_DEPTH = 2


class UserError(Exception):
    """Ошибка, текст которой можно показать пользователю."""


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1, max_length=100)
    knowledge_dir: str
    google_doc_id: str = ""
    google_sheet_id: str = ""
    google_sheet_tab: str = "Задачи"
    google_drive_folder_id: DriveId | None = None
    google_drive_file_ids: tuple[DriveId, ...] = ()
    drive_max_depth: int = Field(default=DEFAULT_DRIVE_MAX_DEPTH, ge=0, le=DEFAULT_DRIVE_MAX_DEPTH)
    drive_exclude_folders: tuple[FolderPrefix, ...] = ()

    @field_validator("google_drive_folder_id", mode="before")
    @classmethod
    def empty_folder(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def has_drive_sources(self) -> bool:
        return bool(self.google_drive_folder_id or self.google_drive_file_ids)

    def knowledge_path(self, root: Path) -> Path:
        candidate = (root / self.knowledge_dir).resolve()
        allowed = {root / "demo_data", root / "private_data"}
        if not any(candidate.is_relative_to(parent) for parent in allowed):
            raise UserError("База проекта должна находиться в demo_data или private_data.")
        return candidate


@dataclass(frozen=True)
class Model:
    base_url: str
    name: str
    key: str = field(repr=False)
    json_mode: bool = True
    extra_body: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Settings:
    root: Path
    values: dict[str, str | None] = field(repr=False)
    projects: dict[str, Project]

    @classmethod
    def load(cls, root: Path = ROOT) -> "Settings":
        root = root.resolve()
        values = {**dotenv_values(root / ".env", interpolate=False), **os.environ}
        try:
            demo = Project(
                title="Северная Линия", knowledge_dir="demo_data",
                google_drive_folder_id=str(values.get("GOOGLE_DRIVE_FOLDER_ID") or "").strip() or None,
                google_drive_file_ids=tuple(
                    item.strip() for item in str(values.get("GOOGLE_DRIVE_FILE_IDS") or "").split(",")
                    if item.strip()
                ),
            )
        except ValueError:
            raise UserError("Проверьте GOOGLE_DRIVE_FOLDER_ID и GOOGLE_DRIVE_FILE_IDS в .env.") from None
        projects = {"demo": demo}
        path = root / "private_data" / "projects.json"
        if path.is_file():
            try:
                configured = TypeAdapter(dict[str, Project]).validate_json(path.read_bytes())
                for project_id, project in configured.items():
                    if not PROJECT_ID.fullmatch(project_id):
                        raise ValueError()
                    project.knowledge_path(root)
                projects.update(configured)
            except (ValueError, UserError, OSError):
                raise UserError("Проверьте формат файла private_data/projects.json.") from None
        return cls(root, values, projects)

    def get(self, key: str, default: str = "") -> str:
        return str(self.values.get(key) or default).strip()

    def integer(self, key: str, default: int, minimum: int, maximum: int | None = None) -> int:
        try:
            number = int(self.get(key, str(default)))
            if number >= minimum and (maximum is None or number <= maximum):
                return number
        except ValueError:
            pass
        if maximum is None:
            raise UserError(f"Укажите целое число {key} не меньше {minimum}.")
        raise UserError(f"Укажите {key} в диапазоне от {minimum} до {maximum}.")

    @property
    def drive_auto_sync_interval_minutes(self) -> int:
        return self.integer("DRIVE_AUTO_SYNC_INTERVAL_MINUTES", 60, 0)

    @property
    def allowed_users(self) -> frozenset[int]:
        try:
            users = frozenset(int(item.strip()) for item in self.get("ALLOWED_USER_IDS").split(",")
                              if item.strip())
            if any(user <= 0 or user >= 2**52 for user in users):
                raise ValueError()
        except ValueError:
            raise UserError("Укажите числовые ALLOWED_USER_IDS через запятую.") from None
        return users

    @property
    def credentials(self) -> Path:
        relative = self.get("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials/google_service_account.json")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root / "credentials"):
            raise UserError("Файл сервисного аккаунта должен находиться в credentials.")
        return path

    @property
    def default_model(self) -> str:
        alias = self.get("LLM_PRESET", "deepseek").lower()
        self.model(alias)
        return alias

    def model(self, alias: str) -> Model:
        presets = {
            "deepseek": ("https://api.deepseek.com", "deepseek-flash"),
            "qwen": ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            "custom": ("", ""),
        }
        if alias not in presets:
            raise UserError("Выберите модель deepseek, qwen или custom.")
        prefix = alias.upper()
        default_url, default_name = presets[alias]
        base_url = self.get(f"{prefix}_BASE_URL", default_url)
        name = self.get(f"{prefix}_MODEL", default_name)
        mode = self.get(f"{prefix}_RESPONSE_MODE", "json")
        if mode not in {"json", "text"}:
            raise UserError(f"Укажите {prefix}_RESPONSE_MODE как json или text.")
        extra = {}
        if base_url.rstrip("/") in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
            extra = {"thinking": {"type": "disabled"}}
        if "aliyuncs.com/" in base_url and name == "qwen-plus":
            extra = {"enable_thinking": False}
        return Model(base_url, name, self.get(f"{prefix}_API_KEY"), mode == "json", extra)
