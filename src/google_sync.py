import asyncio
from collections.abc import Callable
from contextlib import closing, contextmanager
import csv
from datetime import date
import logging
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import gspread
from google.auth.credentials import TokenState
from google.oauth2 import service_account
from google.auth.transport.requests import AuthorizedSession
from google_auth_httplib2 import AuthorizedHttp, Request
from googleapiclient.discovery import build
import httplib2
from requests.exceptions import Timeout as SheetsTimeout

from .config import Project, Settings, UserError
from .drive_files import (
    MAX_TEXT_CHARS, DriveDownload, DriveInventory, DriveProgress, collect_drive_documents, scan_drive_files,
    validate_drive_folder,
)
from .schemas import MeetingTask
from .telemetry import Telemetry


HEADERS = ["Дата", "Проект", "Задача", "Ответственный", "Срок", "Статус проверки", "Цитата / Источник"]
STATUS = {"verified": "Подтверждено", "needs_clarification": "Требует уточнения"}
SCOPES = [
    "https://www.googleapis.com/auth/documents.readonly",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
]
CLOSED = {"готово", "закрыто", "закрыта", "выполнено", "выполнена", "отменено", "отменена",
          "done", "closed", "completed", "cancelled", "canceled"}
logger = logging.getLogger(__name__)


def extract_doc_text(node: object) -> str:
    if isinstance(node, list):
        return "".join(extract_doc_text(part) for part in node)
    if isinstance(node, dict):
        if "textRun" in node:
            return node["textRun"].get("content", "")
        return "".join(extract_doc_text(part) for part in node.values())
    return ""


def open_tasks(values: list[list[str]]) -> list[tuple[str, str]]:
    if not values:
        return []
    headers = {label.strip().casefold(): index for index, label in enumerate(values[0])}

    def cell(row: list[str], label: str) -> str:
        position = headers.get(label)
        return row[position].strip() if position is not None and position < len(row) else ""

    result = []
    for row in values[1:]:
        task = cell(row, "задача")
        state = cell(row, "статус задачи") or cell(row, "статус")
        if not task or state.casefold() in CLOSED:
            continue
        parts = [f"Открытая задача: {task}"]
        for label in ("ответственный", "срок"):
            if value := cell(row, label):
                parts.append(f"{label.capitalize()}: {value}")
        result.append(("Google Sheets", ". ".join(parts)))
    return result


def task_rows(project_id: str, tasks: list[MeetingTask], approval_id: str, meeting_date: date) -> list[list[str]]:
    return [
        [
            meeting_date.isoformat(), project_id, task.task, task.owner or "", task.deadline or "",
            STATUS[task.status], f"{task.quote}\n[ID: {approval_id}:{index}]",
        ]
        for index, task in enumerate(tasks, start=1)
    ]


def source_id(value: str) -> str:
    return value.rsplit("\n", 1)[-1]


def prevent_formula(value: str) -> str:
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


class GoogleWorkspace:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.api_timeout = settings.integer("GOOGLE_API_TIMEOUT_SECONDS", 15, 1, 120)
        self.credentials = None
        path = settings.credentials
        if path.is_file():
            try:
                self.credentials = service_account.Credentials.from_service_account_file(str(path), scopes=SCOPES)
            except (OSError, ValueError):
                logger.warning("Файл Google некорректен. Доступна локальная база знаний.")
        self._save_lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self.credentials is not None

    def has_sheet(self, project: Project) -> bool:
        return bool(self.credentials and project.google_sheet_id)

    def service(self, name: str, version: str):
        if self.credentials is None:
            raise UserError("Настройте сервисный аккаунт Google.")
        http = AuthorizedHttp(self.credentials, http=httplib2.Http(timeout=self.api_timeout))
        try:
            return build(name, version, http=http, cache_discovery=False)
        except BaseException:
            http.close()
            raise

    def sheets_client(self):
        session = AuthorizedSession(self.credentials, refresh_timeout=self.api_timeout)
        try:
            client = gspread.authorize(self.credentials, session=session)
            client.set_timeout((min(5, self.api_timeout), self.api_timeout))
        except BaseException:
            session.close()
            raise
        return client

    def sheet(self, project: Project):
        client = self.sheets_client()
        return client.open_by_key(project.google_sheet_id).worksheet(project.google_sheet_tab)

    def read_drive_sheet(self, file_id: str, on_sheet: Callable[[str], None] | None = None) -> str:
        client = self.sheets_client()
        try:
            blocks = []
            length = 0
            for worksheet in client.open_by_key(file_id).worksheets():
                if on_sheet is not None:
                    on_sheet(worksheet.title)
                values = worksheet.get_all_values()
                if not any(any(row) for row in values):
                    continue
                block = f"Лист: {worksheet.title}\n" + "\n".join(" | ".join(row) for row in values)
                length += len(block) + 2
                if length > MAX_TEXT_CHARS:
                    raise UserError("извлечено больше 1 000 000 символов")
                blocks.append(block)
        finally:
            client.http_client.session.close()
        return "\n\n".join(blocks)

    @contextmanager
    def _drive_files(self, project: Project, progress: DriveProgress | None):
        if not self.connected:
            raise UserError("Подключите сервисный аккаунт Google для синхронизации Drive.")
        if not project.has_drive_sources:
            raise UserError("Укажите папку или ID файлов Google Drive для активного проекта.")

        try:
            with self.service("drive", "v3") as drive:
                yield drive.files()
        except UserError:
            raise
        except (TimeoutError, SheetsTimeout):
            last = f" Последний этап - {progress.latest[1]}" if progress is not None else ""
            raise UserError(f"Истекло время ожидания ответа Google.{last}") from None
        except Exception as exc:
            logger.warning("Ошибка обхода Google Drive: %s", type(exc).__name__)
            raise UserError("Не удалось прочитать Google Drive. Проверьте ID и доступ сервисного аккаунта.") from None

    def drive_inventory(self, project: Project, *, progress: DriveProgress | None = None) -> DriveInventory:
        with self._drive_files(project, progress) as files:
            return scan_drive_files(files, project, progress, verify_root=False)

    def prepare_drive_access(self, timeout: int) -> None:
        if self.credentials is None or self.credentials.token_state is TokenState.FRESH:
            return
        with closing(httplib2.Http(timeout=min(self.api_timeout, timeout))) as http:
            self.credentials.refresh(Request(http))

    def drive_documents(
        self, project: Project, *, progress: DriveProgress | None = None,
        inventory: DriveInventory | None = None,
    ) -> DriveDownload:
        def read_sheets(file_id: str) -> str:
            if progress is None:
                return self.read_drive_sheet(file_id)
            caption = progress.latest[1]
            return self.read_drive_sheet(file_id, lambda title: progress.update(f'{caption} Лист "{title}".'))

        with self._drive_files(project, progress) as files:
            if inventory is None:
                inventory = scan_drive_files(files, project, progress)
            elif project.google_drive_folder_id:
                validate_drive_folder(files, project.google_drive_folder_id, progress)
            documents, skipped = collect_drive_documents(files, project, read_sheets, progress, inventory=inventory)
        has_timeout = any(reason == "истекло время ожидания ответа Google" for _, reason in skipped)
        return DriveDownload(documents, skipped, None if has_timeout else inventory.manifest())

    def read_named_doc(self, document_id: str) -> tuple[str, str]:
        with self.service("docs", "v1") as docs:
            document = docs.documents().get(documentId=document_id, includeTabsContent=True).execute()
        return (document.get("title") or "Google Docs",
                extract_doc_text(document.get("tabs") or document.get("body", {})))

    def read_doc(self, document_id: str) -> str:
        return self.read_named_doc(document_id)[1]

    def named_open_tasks(self, project: Project) -> list[tuple[str, str]]:
        worksheet = self.sheet(project)
        name = f"{worksheet.spreadsheet.title} / {worksheet.title}"
        return [(name, text) for _, text in open_tasks(worksheet.get_all_values())]

    async def knowledge(self, project: Project, telemetry: Telemetry) -> list[tuple[str, str]]:
        documents = []
        if self.credentials and project.google_doc_id:
            try:
                with telemetry.span("Чтение Google Docs"):
                    name, text = await asyncio.to_thread(self.read_named_doc, project.google_doc_id)
                    if text.strip():
                        documents.append((name, text))
            except Exception:
                logger.warning("Google Docs недоступен. Используется доступная часть базы знаний.")
        if self.has_sheet(project):
            try:
                with telemetry.span("Чтение Google Sheets"):
                    documents.extend(await asyncio.to_thread(self.named_open_tasks, project))
            except Exception:
                logger.warning("Google Sheets недоступен. Используется доступная часть базы знаний.")
        return documents

    def write_sheet(self, project: Project, rows: list[list[str]]) -> None:
        sheet = self.sheet(project)
        header = sheet.row_values(1)
        if not header:
            sheet.update(values=[HEADERS], range_name="A1:G1", raw=True)
        elif header[:7] != HEADERS:
            raise UserError("Проверьте первые семь заголовков листа по инструкции в README.")
        existing = {source_id(cell) for cell in sheet.col_values(7)}
        missing = [row for row in rows if source_id(row[-1]) not in existing]
        if missing:
            sheet.append_rows(missing, value_input_option="RAW", insert_data_option="INSERT_ROWS", table_range="A:G")

    def write_csv(self, rows: list[list[str]]) -> None:
        path = self.settings.root / "logs" / "saved_tasks.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = [HEADERS]
        if path.is_file():
            with path.open(newline="", encoding="utf-8-sig") as stream:
                existing = list(csv.reader(stream))
        if not existing or existing[0] != HEADERS:
            raise UserError("Проверьте заголовок локального saved_tasks.csv.")
        saved = {source_id(row[-1]) for row in existing if len(row) == len(HEADERS)}
        fresh = [[prevent_formula(cell) for cell in row] for row in rows if source_id(row[-1]) not in saved]
        if not fresh:
            return
        with NamedTemporaryFile(mode="w", delete=False, dir=path.parent, suffix=".tmp",
                                encoding="utf-8-sig", newline="") as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
                csv.writer(stream).writerows(existing + fresh)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    async def save(
        self, project_id: str, project: Project, tasks: list[MeetingTask],
        approval_id: str, meeting_date: date,
    ) -> str:
        if not tasks:
            raise UserError("В разборе нет задач для записи.")
        rows = task_rows(project_id, tasks, approval_id, meeting_date)
        async with self._save_lock:
            if self.has_sheet(project):
                try:
                    await asyncio.to_thread(self.write_sheet, project, rows)
                except UserError:
                    raise
                except Exception:
                    raise UserError("Не удалось подтвердить запись в Google Sheets. Проверьте доступ и повторите.") from None
                return "Google Sheets"
            await asyncio.to_thread(self.write_csv, rows)
            return "локальный файл logs/saved_tasks.csv"
