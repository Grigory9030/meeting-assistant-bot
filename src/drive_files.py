from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
import logging
from threading import Event
from time import monotonic
from zipfile import ZipFile

from docx import Document
from docx.table import Table
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload
from gspread.exceptions import APIError as SheetsAPIError
from pydantic import BaseModel, TypeAdapter
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from requests.exceptions import Timeout as SheetsTimeout

from .config import DriveId, Project, UserError


FOLDER = "application/vnd.google-apps.folder"
GOOGLE_DOC = "application/vnd.google-apps.document"
GOOGLE_SHEET = "application/vnd.google-apps.spreadsheet"
LOCAL_SUFFIXES = {".txt", ".md", ".docx", ".pdf"}
MIME_SUFFIXES = {
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_DOCX_BYTES = 64 * 1024 * 1024
MAX_TEXT_CHARS = 1_000_000
FILE_FIELDS = "id,name,modifiedTime,mimeType,size,trashed"
logger = logging.getLogger(__name__)
DRIVE_ID = TypeAdapter(DriveId)


class DriveSyncCancelled(UserError):
    pass


class DriveProgress:
    def __init__(self, on_progress: Callable[[str], None] | None = None):
        self.latest = (monotonic(), "Подключаюсь к Google Drive.")
        self.stopped = Event()
        self.on_progress = on_progress

    def check(self) -> None:
        if self.stopped.is_set():
            raise DriveSyncCancelled("Синхронизация остановлена.")

    def update(self, text: str) -> None:
        self.check()
        self.latest = (monotonic(), text)
        if self.on_progress is not None:
            self.on_progress(text)


@dataclass(frozen=True)
class DriveDocument:
    file_id: str
    name: str
    text: str


class DriveFileStamp(BaseModel):
    name: str
    modified_time: str | None
    mime_type: str


DriveManifest = dict[str, DriveFileStamp]


@dataclass(frozen=True)
class DriveInventory:
    files: dict[str, tuple[str, dict]]
    skipped: list[tuple[str, str]]

    def manifest(self) -> DriveManifest:
        return {
            file_id: DriveFileStamp(name=label, modified_time=item.get("modifiedTime"), mime_type=item["mimeType"])
            for file_id, (label, item) in self.files.items() if not item.get("trashed")
        }


@dataclass(frozen=True)
class DriveDownload:
    documents: list[DriveDocument]
    skipped: list[tuple[str, str]]
    manifest: DriveManifest | None


def read_text_file(payload: bytes) -> str:
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
        return payload.decode("utf-16")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("cp1251")


def extract_file(payload: bytes, suffix: str) -> str:
    if len(payload) > MAX_FILE_BYTES:
        raise UserError("файл больше 20 МиБ")
    if suffix in {".txt", ".md"}:
        return read_text_file(payload)
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(payload))
        if reader.is_encrypted:
            raise UserError("PDF защищен паролем")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        with ZipFile(BytesIO(payload)) as container:
            if sum(item.file_size for item in container.infolist()) > MAX_DOCX_BYTES:
                raise UserError("распакованный DOCX больше 64 МиБ")
        blocks = []
        for part in Document(BytesIO(payload)).iter_inner_content():
            if isinstance(part, Table):
                blocks.extend(" | ".join(cell.text for cell in row.cells) for row in part.rows)
            else:
                blocks.append(part.text)
        return "\n".join(blocks)
    raise UserError("формат не поддерживается")


def download_file(files, file_id: str, on_chunk: Callable[[int], None] | None = None) -> bytes:
    request = files.get_media(fileId=file_id, supportsAllDrives=True)
    with BytesIO() as stream:
        downloader = MediaIoBaseDownload(stream, request, chunksize=4 * 1024 * 1024)
        done = False
        while not done:
            offset = stream.tell()
            _, done = downloader.next_chunk(num_retries=0)
            size = stream.tell()
            if size > MAX_FILE_BYTES:
                raise UserError("файл больше 20 МиБ")
            if not done and size <= offset:
                raise UserError("Google Drive вернул фрагмент без данных")
            if on_chunk is not None:
                on_chunk(size)
        return stream.getvalue()


def child_files(files, folder_id: str, before_page: Callable[[int], None] | None = None):
    folder_id = DRIVE_ID.validate_python(folder_id)
    token = None
    seen_tokens = set()
    while True:
        if before_page is not None:
            before_page(len(seen_tokens) + 1)
        page = files.list(
            q=f"'{folder_id}' in parents and trashed = false", spaces="drive",
            fields=f"nextPageToken,incompleteSearch,files({FILE_FIELDS})",
            pageToken=token, pageSize=100, supportsAllDrives=True, includeItemsFromAllDrives=True,
            orderBy="name",
        ).execute(num_retries=1)
        if page.get("incompleteSearch"):
            raise UserError("Google Drive вернул неполный список файлов. Повторите /sync.")
        yield from page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            return
        if token in seen_tokens:
            raise UserError("Google Drive повторил страницу списка файлов. Повторите /sync.")
        seen_tokens.add(token)


def validate_drive_folder(files, folder_id: str, progress: DriveProgress | None = None) -> None:
    if progress is not None:
        progress.update("Проверяю доступ к папке проекта.")
    item = files.get(fileId=folder_id, fields="mimeType,trashed", supportsAllDrives=True).execute(num_retries=1)
    if item.get("mimeType") != FOLDER or item.get("trashed"):
        raise UserError("GOOGLE_DRIVE_FOLDER_ID должен указывать на доступную папку Google Drive.")


def scan_drive_files(
    files, project: Project, progress: DriveProgress | None = None, *, verify_root: bool = True,
) -> DriveInventory:
    found: dict[str, tuple[str, dict]] = {}
    skipped: list[tuple[str, str]] = []
    excluded_prefixes = tuple(prefix.casefold() for prefix in project.drive_exclude_folders)

    def update(text: str) -> None:
        if progress is not None:
            progress.update(text)

    def file_info(file_id: str) -> dict:
        return files.get(fileId=file_id, fields=FILE_FIELDS, supportsAllDrives=True).execute(num_retries=1)

    def scan(folder_id: str, prefix: str = "", depth: int = 0) -> None:
        def before_page(page: int) -> None:
            update(f"Обход папки {prefix.rstrip('/') or 'проекта'}, страница {page}. Найдено файлов: {len(found)}.")

        for item in child_files(files, folder_id, before_page):
            label = prefix + item["name"]
            if item["mimeType"] != FOLDER:
                found.setdefault(item["id"], (label, item))
            elif item["name"].casefold().startswith(excluded_prefixes):
                skipped.append((label, "папка исключена по префиксу имени"))
            elif depth >= project.drive_max_depth:
                skipped.append((label, "папка вне заданной глубины обхода"))
            else:
                try:
                    scan(item["id"], f"{label}/", depth + 1)
                except HttpError as exc:
                    if exc.resp.status not in {403, 404}:
                        raise
                    skipped.append((label, "папка недоступна"))

    if project.google_drive_folder_id:
        if verify_root:
            validate_drive_folder(files, project.google_drive_folder_id, progress)
        scan(project.google_drive_folder_id)
        if not verify_root and not found:
            validate_drive_folder(files, project.google_drive_folder_id, progress)
    for file_id in dict.fromkeys(project.google_drive_file_ids):
        if file_id in found:
            continue
        update("Проверяю доступ к отдельным файлам Drive.")
        try:
            item = file_info(file_id)
            found[file_id] = (item["name"], item)
        except HttpError as exc:
            if exc.resp.status not in {403, 404}:
                raise
            skipped.append((file_id, "файл недоступен"))

    if progress is not None:
        progress.check()
    return DriveInventory(found, skipped)


def collect_drive_documents(
    files, project: Project, read_sheets: Callable[[str], str], progress: DriveProgress | None = None,
    *, inventory: DriveInventory | None = None,
) -> tuple[list[DriveDocument], list[tuple[str, str]]]:
    inventory = inventory if inventory is not None else scan_drive_files(files, project, progress)
    found = inventory.files
    skipped = inventory.skipped.copy()

    def update(text: str) -> None:
        if progress is not None:
            progress.update(text)

    documents = []
    for number, (file_id, (label, item)) in enumerate(found.items(), start=1):
        caption = f"Файл {number}/{len(found)} - {label}"
        skipped_before = len(skipped)
        try:
            if progress is not None:
                progress.check()
            if item.get("trashed"):
                raise UserError("файл в корзине")
            mime = item["mimeType"]
            if mime == GOOGLE_DOC:
                update(f"{caption}. Экспорт Google Docs.")
                text = read_text_file(files.export_media(fileId=file_id, mimeType="text/plain").execute(num_retries=1))
            elif mime == GOOGLE_SHEET:
                update(f"{caption}. Выгрузка Google Sheets.")
                text = read_sheets(file_id)
            else:
                suffix = PurePosixPath(item["name"]).suffix.lower()
                if mime.startswith("application/vnd.google-apps."):
                    raise UserError("формат не поддерживается")
                if suffix not in LOCAL_SUFFIXES:
                    suffix = MIME_SUFFIXES.get(mime, "")
                if suffix not in LOCAL_SUFFIXES:
                    raise UserError("формат не поддерживается")
                if int(item.get("size") or 0) > MAX_FILE_BYTES:
                    raise UserError("файл больше 20 МиБ")
                update(f"{caption}. Загрузка из Google Drive.")
                if progress is None:
                    payload = download_file(files, file_id)
                else:
                    payload = download_file(
                        files, file_id,
                        lambda size: update(f"{caption}. Загружено {size / (1024 * 1024):.1f} МиБ."),
                    )
                update(f"{caption}. Извлечение текста.")
                text = extract_file(payload, suffix)
            text = text.strip()
            if not text:
                raise UserError("текст не извлечен")
            if len(text) > MAX_TEXT_CHARS:
                raise UserError("извлечено больше 1 000 000 символов")
            documents.append(DriveDocument(file_id, label, text))
            logger.info("%s. Текст извлечен.", caption)
        except DriveSyncCancelled:
            raise
        except UserError as exc:
            skipped.append((label, str(exc)))
        except (TimeoutError, SheetsTimeout):
            skipped.append((label, "истекло время ожидания ответа Google"))
        except PdfReadError:
            skipped.append((label, "поврежденный или неполный PDF"))
        except HttpError as exc:
            if exc.resp.status in {401, 429} or exc.resp.status >= 500:
                raise
            skipped.append((label, f"Google Drive вернул HTTP {exc.resp.status}"))
        except SheetsAPIError as exc:
            status = exc.response.status_code
            if status in {401, 429} or status >= 500:
                raise
            skipped.append((label, f"Google Sheets вернул HTTP {status}"))
        except Exception as exc:
            logger.warning("Ошибка чтения файла Drive: %s", type(exc).__name__)
            skipped.append((label, "не удалось извлечь текст"))
        if len(skipped) != skipped_before:
            logger.info("%s. Пропущен: %s.", caption, skipped[-1][1])
    if progress is not None:
        progress.check()
    return documents, skipped
