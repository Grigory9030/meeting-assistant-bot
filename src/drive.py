import asyncio
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import parse_qs, urljoin, urlsplit

from googleapiclient.http import MediaIoBaseDownload
import httpx

from .config import Settings, UserError
from .google_sync import GoogleWorkspace


IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{10,150}\Z")
DOWNLOAD_URL = "https://drive.usercontent.google.com/download"


@dataclass(frozen=True)
class DriveFile:
    file_id: str
    resource_key: str = ""


def parse_drive_link(text: str) -> DriveFile | None:
    urls = re.findall(r"https://[^\s<>\"']+", text, flags=re.IGNORECASE)
    found = []
    for raw in urls:
        url = urlsplit(raw.rstrip(".,)!?"))
        if url.netloc.lower() not in {"drive.google.com", "drive.usercontent.google.com"}:
            continue
        query = parse_qs(url.query)
        match = re.fullmatch(r"/file/(?:u/\d+/)?d/([^/]+)(?:/.*)?", url.path)
        if match:
            file_id = match.group(1)
        elif url.path in {"/open", "/uc", "/download"}:
            file_id = query.get("id", [""])[0]
        else:
            raise UserError("Отправьте ссылку на медиафайл Drive в формате /file/d/ID/view.")
        key = query.get("resourcekey", [""])[0]
        if not IDENTIFIER.fullmatch(file_id) or (key and not IDENTIFIER.fullmatch(key)):
            raise UserError("В ссылке Google Drive отсутствует корректный ID файла.")
        found.append(DriveFile(file_id, key))
    if len(set(found)) > 1:
        raise UserError("Отправьте одну ссылку Google Drive за раз.")
    return found[0] if found else None


class ConfirmForm(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.open = False
        self.fields: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "form":
            self.open = values.get("id") == "download-form"
        elif self.open and tag == "input":
            name, value = values.get("name"), values.get("value")
            if name in {"confirm", "uuid", "export", "resourcekey"} and value:
                self.fields[name] = value

    def handle_endtag(self, tag):
        if tag == "form":
            self.open = False


class DriveDownloader:
    def __init__(self, settings: Settings, google: GoogleWorkspace):
        self.google = google
        self.max_size = settings.integer("DRIVE_MAX_MB", 1024, 1, 4096) * 1_000_000

    def check_size(self, size: int) -> None:
        if size > self.max_size:
            raise UserError(f"Файл Google Drive больше лимита в {self.max_size // 1_000_000} МБ.")

    def private(self, link: DriveFile, target: Path) -> None:
        with self.google.service("drive", "v3") as drive:
            metadata = drive.files().get(fileId=link.file_id, fields="size,mimeType", supportsAllDrives=True)
            media = drive.files().get_media(fileId=link.file_id, supportsAllDrives=True)
            if link.resource_key:
                for request in (metadata, media):
                    request.headers["X-Goog-Drive-Resource-Keys"] = f"{link.file_id}/{link.resource_key}"
            info = metadata.execute()
            self.check_size(int(info.get("size", 0)))
            if info.get("mimeType", "").startswith("application/vnd.google-apps."):
                raise UserError("Укажите ссылку на исходный аудио- или видеофайл Google Drive.")
            with target.open("wb") as stream:
                downloader = MediaIoBaseDownload(stream, media, chunksize=4 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=1)
                    self.check_size(stream.tell())

    async def public(self, link: DriveFile, target: Path) -> None:
        params = {"id": link.file_id, "export": "download", "confirm": "t"}
        if link.resource_key:
            params["resourcekey"] = link.resource_key
        url = str(httpx.URL(DOWNLOAD_URL, params=params))
        confirmation = False
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as client:
            for _ in range(7):
                parsed = urlsplit(url)
                host = parsed.hostname or ""
                valid_host = host in {"drive.google.com", "drive.usercontent.google.com"} or (
                    host.endswith(".googleusercontent.com")
                )
                if parsed.scheme != "https" or not valid_host or parsed.netloc != host:
                    break
                async with client.stream("GET", url) as response:
                    if response.is_redirect and "location" in response.headers:
                        url = urljoin(url, response.headers["location"])
                        continue
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if "text/html" in content_type:
                        if confirmation:
                            break
                        html = bytearray()
                        async for part in response.aiter_bytes():
                            html.extend(part)
                            if len(html) > 256_000:
                                break
                        form = ConfirmForm()
                        form.feed(html.decode("utf-8", errors="replace"))
                        if not form.fields:
                            break
                        url = str(httpx.URL(DOWNLOAD_URL, params={**params, **form.fields}))
                        confirmation = True
                        continue
                    if "text/" in content_type or "application/json" in content_type:
                        break
                    self.check_size(int(response.headers.get("content-length", 0)))
                    with target.open("wb") as stream:
                        async for data in response.aiter_bytes(1024 * 1024):
                            self.check_size(stream.tell() + len(data))
                            stream.write(data)
                        if stream.tell():
                            return
                    break
        raise UserError("Google Drive не выдал файл. Проверьте ссылку и права доступа.")

    async def download(self, link: DriveFile, target: Path) -> None:
        try:
            if self.google.connected:
                worker = asyncio.create_task(asyncio.to_thread(self.private, link, target))
                try:
                    await asyncio.shield(worker)
                    if target.stat().st_size:
                        return
                except asyncio.CancelledError:
                    await asyncio.gather(worker, return_exceptions=True)
                    raise
                except UserError:
                    raise
                except Exception:
                    pass
            try:
                await self.public(link, target)
            except (httpx.HTTPError, OSError, ValueError):
                raise UserError("Не удалось скачать файл Google Drive. Проверьте ссылку и доступ.") from None
        except BaseException:
            target.unlink(missing_ok=True)
            raise
