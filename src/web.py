import asyncio
from dataclasses import dataclass, replace
import ipaddress
import re
import socket
from urllib.parse import urljoin

from ddgs import DDGS
from ddgs.exceptions import DDGSException
import httpx

from .config import Settings
from .page_text import extract_page_text
from .telemetry import Telemetry


URL_PATTERN = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
DRIVE_HOSTS = {"drive.google.com", "drive.usercontent.google.com", "docs.google.com"}
TAVILY_URL = "https://api.tavily.com/search"
PAGE_TIMEOUT = 10.0
MAX_PAGE_BYTES = 512_000
MAX_PAGE_TEXT = 12_000
MAX_RESULTS = 5
MAX_LINKS = 3


def public_url(raw: str) -> httpx.URL:
    url = httpx.URL(raw)
    port = {"http": 80, "https": 443}.get(url.scheme)
    host = url.host.rstrip(".").lower()
    if (
        len(raw) > 2048 or port is None or not host or url.userinfo or url.port not in (None, port)
        or host in DRIVE_HOSTS or host.endswith((".localhost", ".local", ".internal", ".home.arpa"))
        or "%" in host or ("." not in host and ":" not in host)
    ):
        raise ValueError("Неподдерживаемая веб-ссылка.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not public_ip(address):
            raise ValueError("Веб-ссылка указывает на непубличный адрес.")
    return url.copy_with(fragment=None)


def public_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return address.is_global and not (address.is_multicast or address.is_reserved)


def external_links(text: str, *, limit: int = MAX_LINKS) -> tuple[str, ...]:
    found: dict[str, None] = {}
    for match in URL_PATTERN.finditer(text):
        raw = match.group().rstrip(".,!?;…]")
        while raw.endswith(")") and raw.count(")") > raw.count("("):
            raw = raw[:-1]
        try:
            url = httpx.URL(raw)
            if url.host.rstrip(".").lower() not in DRIVE_HOSTS:
                # Сохраняем запрос на чтение, даже если загрузчик позже отклонит адрес.
                found[str(url)] = None
        except (httpx.InvalidURL, ValueError):
            continue
        if len(found) >= limit:
            break
    return tuple(found)


async def resolved_ips(url: httpx.URL) -> list[str]:
    host = url.raw_host.decode("ascii")
    loop = asyncio.get_running_loop()
    addresses = await loop.getaddrinfo(host, url.port or (443 if url.scheme == "https" else 80),
                                      type=socket.SOCK_STREAM)
    ips = list(dict.fromkeys(ipaddress.ip_address(item[4][0]) for item in addresses))
    if not ips or any(not public_ip(ip) for ip in ips):
        raise ValueError("DNS вернул непубличный адрес.")
    return [str(ip) for ip in sorted(ips, key=lambda ip: ip.version)]


@dataclass(frozen=True)
class WebItem:
    url: str
    title: str
    text: str
    provider: str = ""


class WebSearch:
    def __init__(self, settings: Settings, telemetry: Telemetry):
        self.key = settings.get("TAVILY_API_KEY")
        self.telemetry = telemetry

    async def tavily(self, query: str) -> list[dict]:
        async with asyncio.timeout(10), httpx.AsyncClient(timeout=8, trust_env=False) as client:
            response = await client.post(
                TAVILY_URL, headers={"Authorization": f"Bearer {self.key}"},
                json={"query": query, "max_results": MAX_RESULTS, "search_depth": "basic",
                      "include_answer": False, "include_raw_content": False},
            )
            response.raise_for_status()
            return response.json().get("results", [])

    @staticmethod
    def duckduckgo(query: str) -> list[dict]:
        # DDGS поддерживает другие публичные индексы, если DuckDuckGo недоступен.
        engine = DDGS(timeout=3)
        for backend in ("duckduckgo", "yahoo", "google"):
            try:
                result = engine.text(query, backend=backend, max_results=MAX_RESULTS)
            except DDGSException:
                continue
            if result:
                return result
        return []

    @staticmethod
    def items(raw: list[dict]) -> list[WebItem]:
        result: dict[str, WebItem] = {}
        for row in raw or []:
            if not isinstance(row, dict):
                continue
            try:
                url = str(public_url(str(row.get("url") or row.get("href") or "")))
            except (ValueError, httpx.InvalidURL):
                continue
            text = " ".join(str(row.get("content") or row.get("body") or "").split())[:3000]
            title = " ".join(str(row.get("title") or "").split())[:200]
            if text:
                result.setdefault(url, WebItem(url, title, text))
            if len(result) >= MAX_RESULTS:
                break
        return list(result.values())

    async def search(self, query: str) -> list[WebItem]:
        with self.telemetry.span("Веб-поиск") as event:
            result = []
            query = " ".join(query.split())[:400]
            if query and self.key:
                try:
                    result = self.items(await self.tavily(query))
                    event["провайдер"] = "Tavily"
                except (httpx.HTTPError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
                    event["ошибка_tavily"] = type(exc).__name__
            if query and not result:
                event["провайдер"] = "DDGS"
                try:
                    result = self.items(await asyncio.wait_for(asyncio.to_thread(self.duckduckgo, query), 12))
                except (DDGSException, TimeoutError, OSError) as exc:
                    event["ошибка_ddgs"] = type(exc).__name__
            event["найдено"] = len(result)
            provider = event.get("провайдер", "").lower()
            return [replace(item, provider=provider) for item in result]

    async def read(self, raw: str) -> WebItem | None:
        with self.telemetry.span("Чтение веб-страницы") as event:
            try:
                async with asyncio.timeout(PAGE_TIMEOUT):
                    result = await self.fetch(raw)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError, TimeoutError) as exc:
                event["ошибка_чтения"] = type(exc).__name__
                return None
            event["символов"] = len(result.text) if result else 0
            return result

    async def fetch(self, raw: str) -> WebItem | None:
        for _ in range(4):
            url = public_url(raw)
            ips = await resolved_ips(url)
            host = url.raw_host.decode("ascii")
            host_header = f"[{host}]" if ":" in host else host
            # Соединяемся с проверенным IP, сохраняя имя сайта для Host и проверки сертификата.
            pinned = url.copy_with(host=ips[0])
            async with httpx.AsyncClient(timeout=PAGE_TIMEOUT, trust_env=False, follow_redirects=False) as client:
                async with client.stream(
                    "GET", pinned, headers={"Host": host_header, "Accept-Encoding": "identity",
                                           "Accept": "text/html,application/xhtml+xml,text/plain"},
                    extensions={"sni_hostname": host},
                ) as response:
                    if response.is_redirect and response.headers.get("location"):
                        raw = urljoin(str(url), response.headers["location"])
                        continue
                    response.raise_for_status()
                    mime = response.headers.get("content-type", "").split(";", 1)[0].lower().strip()
                    if mime not in {"text/html", "application/xhtml+xml", "text/plain"}:
                        return None
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        return None
                    payload = bytearray()
                    async for part in response.aiter_raw(chunk_size=16_384):
                        payload.extend(part[:MAX_PAGE_BYTES - len(payload)])
                        if len(payload) >= MAX_PAGE_BYTES:
                            break
                    text = payload.decode(response.encoding or "utf-8", errors="replace")
                    if mime == "text/plain":
                        text = " ".join(text.split())[:MAX_PAGE_TEXT]
                    else:
                        text = extract_page_text(text, MAX_PAGE_TEXT)
                    return WebItem(str(url), url.host, text) if text else None
        return None
