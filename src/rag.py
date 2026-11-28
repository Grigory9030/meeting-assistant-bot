import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path, PurePosixPath
import re
from time import monotonic
from typing import Protocol, TypeVar

import numpy as np
from openai import AsyncOpenAI
from pydantic import AwareDatetime, BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DEFAULT_DRIVE_MAX_DEPTH, Project, Settings, UserError
from .drive_files import (
    LOCAL_SUFFIXES, MAX_FILE_BYTES, DriveDownload, DriveInventory, DriveManifest, DriveProgress, extract_file,
)
from .private_store import private_path, write_private_json
from .telemetry import Telemetry
from .vectors import LocalVectors, reciprocal_rank_fusion


logger = logging.getLogger(__name__)
DriveResult = TypeVar("DriveResult")

TASK_OVERVIEW_MIN_SCORE = 0.20
STATUS_FILE = re.compile(r"status|статус")
GUIDE_FILE = re.compile(r"guide|playbook|плейбук|регламент")
TASK_SIGNAL = re.compile(
    r"задач|не\s+закрыт|открыт|в\s+работе|следующ\w*\s+шаг|дедлайн|todo|next steps|action items",
    re.IGNORECASE,
)
TASK_ACTION = re.compile(
    r"\b(?:follow-up|доработать|заполнить|запустить|обновить|отправить|подготовить|проверить|"
    r"согласовать|собрать|уточнить|ждем|активные задачи|открытые задачи|следующ\w*\s+шаг)\b",
    re.IGNORECASE,
)
RUSSIAN_WORD = re.compile(r"[а-я]{4,}")
RUSSIAN_QUERY_WORDS = {
    "будет", "давай", "какая", "какие", "какой", "каком", "какую", "можно", "пожалуйста", "пройдемся",
}


@dataclass(frozen=True)
class Fragment:
    source: str
    text: str
    score: float = 0.0
    search_type: str = ""


class KnowledgeSource(Protocol):
    @property
    def connected(self) -> bool: ...

    async def knowledge(self, project: Project, telemetry: Telemetry) -> list[tuple[str, str]]: ...

    def drive_inventory(self, project: Project, *, progress: DriveProgress | None = None) -> DriveInventory: ...

    def prepare_drive_access(self, timeout: int) -> None: ...

    def drive_documents(
        self, project: Project, *, progress: DriveProgress | None = None, inventory: DriveInventory | None = None,
    ) -> DriveDownload: ...


class IndexedFile(BaseModel):
    file_id: str
    name: str
    text: str
    chunks: list[str]


class DriveIndex(BaseModel):
    source_key: str
    synced_at: AwareDatetime
    files: list[IndexedFile]
    manifest: DriveManifest | None = None


class DriveCheck(BaseModel):
    source_key: str
    checked_at: AwareDatetime


@dataclass(frozen=True)
class SyncResult:
    indexed: int
    skipped: list[tuple[str, str]]
    vectors: int | None = None


KnowledgeDocument = tuple[str, str] | IndexedFile


def chunk_text(text: str, size: int = 1000, overlap: int = 180) -> list[str]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Размер чанка должен превышать перекрытие.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            minimum = start + max(overlap + 1, size * 2 // 3)
            section = text[minimum:end]
            for separator in ("\n\n", "\n", ". ", " "):
                boundary = section.rfind(separator)
                if boundary >= 0:
                    end = minimum + boundary + len(separator)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def local_knowledge(path: Path) -> list[tuple[str, str]]:
    documents = []
    for file in sorted(path.rglob("*")):
        suffix = file.suffix.lower()
        if suffix in LOCAL_SUFFIXES and file.is_file():
            if file.resolve().is_relative_to(path):
                try:
                    if suffix in {".md", ".txt"}:
                        text = file.read_text(encoding="utf-8-sig")
                    else:
                        if file.stat().st_size > MAX_FILE_BYTES:
                            raise UserError("файл больше 20 МиБ")
                        text = extract_file(file.read_bytes(), suffix)
                    if text.strip():
                        documents.append((file.relative_to(path).as_posix(), text))
                except (OSError, UnicodeError):
                    raise UserError("Не удалось прочитать локальный справочник в UTF-8.") from None
                except Exception as exc:
                    logger.warning("Не удалось прочитать локальный документ: %s.", type(exc).__name__)
    return documents


def russian_prefixes(text: str) -> list[str]:
    return [
        word[:4] for word in RUSSIAN_WORD.findall(text.casefold().replace("ё", "е"))
        if word not in RUSSIAN_QUERY_WORDS
    ]


def tfidf_scores(query: str, texts: list[str]) -> np.ndarray:
    if not texts or not re.search(r"\w", query):
        return np.zeros(len(texts))
    scores = np.zeros(len(texts))
    channels = [
        (0.55, {"token_pattern": r"(?u)\b\w+\b", "ngram_range": (1, 2)}),
        (0.45, {"analyzer": "char_wb", "ngram_range": (2, 4)}),
    ]
    if russian_prefixes(query):
        channels = [(weight * 0.65, options) for weight, options in channels]
        channels.append((0.35, {"analyzer": russian_prefixes}))
    for weight, options in channels:
        vectorizer = TfidfVectorizer(**options)
        try:
            vectors = vectorizer.fit_transform(texts)
        except ValueError:
            continue
        scores += weight * cosine_similarity(vectorizer.transform([query]), vectors)[0]
    return scores


def task_overview_candidates(
    fragments: list[Fragment], scores: np.ndarray, ranked: list[int], top_k: int,
) -> list[int]:
    best_by_source: dict[str, tuple[tuple[int, bool, float], int]] = {}
    for index, fragment in enumerate(fragments):
        name = PurePosixPath(fragment.source).name.casefold()
        priority = 2 if STATUS_FILE.search(name) else 1 if GUIDE_FILE.search(name) else 0
        if not priority:
            continue
        weight = (priority, bool(TASK_SIGNAL.search(fragment.text)), float(scores[index]))
        current = best_by_source.get(fragment.source)
        if current is None or weight > current[0]:
            best_by_source[fragment.source] = (weight, index)

    if not best_by_source:
        return ranked
    if ranked and scores[ranked[0]] >= TASK_OVERVIEW_MIN_SCORE:
        status_sources = {source for source, (weight, _) in best_by_source.items() if weight[0] == 2}
        required = min(2, top_k, len(status_sources))
        leading_sources = {fragments[index].source for index in ranked[:required]}
        if len(status_sources & leading_sources) == required:
            return ranked

    preferred = [index for _, index in sorted(best_by_source.values(), key=lambda item: item[0], reverse=True)]
    return list(dict.fromkeys([*preferred, *ranked]))[:top_k]


def scoped_task_candidates(fragments: list[Fragment], scopes: tuple[str, ...], top_k: int) -> list[int]:
    by_source: dict[str, list[int]] = {}
    for i, fragment in enumerate(fragments):
        name = PurePosixPath(fragment.source).name.casefold()
        if STATUS_FILE.search(name) or GUIDE_FILE.search(name):
            by_source.setdefault(fragment.source, []).append(i)
    names = list(by_source)
    titles = [re.sub(r"[_\W]+", " ", PurePosixPath(name).name) for name in names]
    # Начало документа часто содержит его тему, а в длинном тексте встречаются смежные проекты.
    introductions = [fragments[by_source[name][0]].text[:320] for name in names]
    docs = ["\n".join(fragments[i].text for i in by_source[name]) for name in names]
    selections = []
    for scope in scopes:
        if not docs:
            break
        title_scores = tfidf_scores(scope, titles)
        scores = 0.3 * tfidf_scores(scope, docs) + 0.7 * tfidf_scores(scope, introductions) + 0.6 * title_scores
        best = int(scores.argmax())
        if scores[best] < 0.05:
            continue
        indexes = by_source[names[best]]
        chunks = [fragments[i].text for i in indexes]
        topic_scores = tfidf_scores(scope, chunks)
        ranked = sorted(
            range(len(chunks)),
            key=lambda i: (
                float(topic_scores[i])
                + 0.07 * min(4, len({cue.casefold() for cue in TASK_ACTION.findall(chunks[i])}))
                + 0.07 * bool(TASK_SIGNAL.search(chunks[i]))
            ),
            reverse=True,
        )
        selections.append([indexes[i] for i in ranked])
    # По одному фрагменту на тему в каждом проходе, чтобы длинный документ не занял весь контекст.
    balanced = [indexes[rank] for rank in range(top_k) for indexes in selections if rank < len(indexes)]
    return list(dict.fromkeys(balanced))[:top_k]


class Retriever:
    def __init__(self, settings: Settings, google: KnowledgeSource, telemetry: Telemetry,
                 *, vectors: LocalVectors | None = None):
        self.settings, self.google, self.telemetry = settings, google, telemetry
        self.vectors = vectors
        self.model = settings.get("EMBEDDINGS_MODEL", "text-embedding-3-small")
        key = settings.get("EMBEDDINGS_API_KEY")
        self.client = AsyncOpenAI(
            api_key=key, base_url=settings.get("EMBEDDINGS_BASE_URL", "https://api.openai.com/v1"),
            timeout=35.0, max_retries=1,
        ) if key else None
        self.top_k = settings.integer("RAG_TOP_K", 5, 1, 12)
        self._drive_syncs: dict[str, asyncio.Lock] = {}
        self._manual_drive_syncs: set[str] = set()
        self._drive_workers: dict[str, asyncio.Task] = {}
        self._drive_idle_timeout = settings.integer("GOOGLE_SYNC_IDLE_TIMEOUT_SECONDS", 75, 1, 600)

    @property
    def mode(self) -> str:
        if self.vectors:
            return "локальный гибридный RAG с резервом TF-IDF"
        return "API embeddings с резервом TF-IDF" if self.client else "локальный TF-IDF"

    def _drive_index_path(self, project_id: str) -> Path:
        return private_path(self.settings.root, "drive_cache", project_id, "index.json")

    def _drive_check_path(self, project_id: str) -> Path:
        return private_path(self.settings.root, "drive_cache", project_id, "check.json")

    @staticmethod
    def _source_key(project: Project) -> str:
        sources = [project.google_drive_folder_id, sorted(set(project.google_drive_file_ids))]
        if project.drive_max_depth != DEFAULT_DRIVE_MAX_DEPTH or project.drive_exclude_folders:
            prefixes = sorted({prefix.casefold() for prefix in project.drive_exclude_folders})
            sources.extend([project.drive_max_depth, prefixes])
        return hashlib.sha256(json.dumps(sources).encode("utf-8")).hexdigest()

    def _read_drive_index(self, project_id: str, project: Project) -> DriveIndex | None:
        if not self.google.connected or not project.has_drive_sources:
            return None
        try:
            index = DriveIndex.model_validate_json(self._drive_index_path(project_id).read_bytes())
            return index if index.source_key == self._source_key(project) else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError, UserError):
            logger.warning("Не удалось прочитать индекс Google Drive. Используется доступная база знаний.")
            return None

    async def drive_status(self, project_id: str, project: Project) -> tuple[int, datetime | None]:
        index = await asyncio.to_thread(self._read_drive_index, project_id, project)
        return (len(index.files), index.synced_at) if index else (0, None)

    async def drive_last_checked(self, project_id: str, project: Project) -> datetime | None:
        if not self.google.connected or not project.has_drive_sources:
            return None
        try:
            data = await asyncio.to_thread(self._drive_check_path(project_id).read_bytes)
            check = DriveCheck.model_validate_json(data)
            return check.checked_at if check.source_key == self._source_key(project) else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError, UserError):
            logger.warning("Не удалось прочитать время фоновой проверки Google Drive.")
            return None

    def _write_drive_index(self, project_id: str, project: Project, download: DriveDownload) -> int | None:
        files = [IndexedFile(file_id=doc.file_id, name=doc.name, text=doc.text, chunks=chunk_text(doc.text))
                 for doc in download.documents]
        index = DriveIndex(source_key=self._source_key(project), synced_at=datetime.now(timezone.utc), files=files,
                           manifest=download.manifest)
        write_private_json(self._drive_index_path(project_id), index.model_dump(mode="json"))
        if self.vectors is not None:
            try:
                return self.vectors.rebuild(project_id, [part for file in files for part in file.chunks])
            except Exception as exc:
                logger.warning("Не удалось обновить векторы. Доступен TF-IDF (%s).", type(exc).__name__)
        return None

    async def _drive_request(
        self, project_id: str, progress: DriveProgress, request: Callable[[], DriveResult],
    ) -> DriveResult:
        if project_id in self._drive_workers:
            raise UserError("Предыдущая синхронизация завершает запрос к Google. Повторите /sync чуть позже.")

        def reap(task: asyncio.Task) -> None:
            if self._drive_workers.get(project_id) is task:
                self._drive_workers.pop(project_id)
            if not task.cancelled():
                task.exception()

        worker = asyncio.create_task(asyncio.to_thread(request))
        self._drive_workers[project_id] = worker
        worker.add_done_callback(reap)
        try:
            while not worker.done():
                updated, stage = progress.latest
                remaining = updated + self._drive_idle_timeout - monotonic()
                if remaining <= 0:
                    progress.stopped.set()
                    logging.getLogger("src.drive_files").warning("%s. Таймаут. %s", project_id, stage)
                    raise UserError(f"Синхронизация прервана по таймауту. Последний этап - {stage}")
                await asyncio.wait({worker}, timeout=remaining)
            return worker.result()
        except asyncio.CancelledError:
            progress.stopped.set()
            raise
        finally:
            if worker.done():
                reap(worker)

    def _drive_progress(self, project_id: str, on_progress: Callable[[str], None] | None = None) -> DriveProgress:
        loop = asyncio.get_running_loop()

        def publish(text: str) -> None:
            logging.getLogger("src.drive_files").info("%s. %s", project_id, text)
            if on_progress is not None:
                loop.call_soon_threadsafe(on_progress, text)

        return DriveProgress(publish)

    async def _download_drive(
        self, project_id: str, project: Project, *, progress: DriveProgress, inventory: DriveInventory | None = None,
    ) -> SyncResult:
        async with self.telemetry.run("Синхронизация базы Google Drive", фон=inventory is not None) as event:
            download = await self._drive_request(
                project_id, progress,
                lambda: self.google.drive_documents(project, progress=progress, inventory=inventory),
            )
            count = len(download.documents)
            phase = "Строю текстовый и векторный индексы" if self.vectors else "Сохраняю индекс"
            progress.update(f"{phase}. Загружено файлов: {count}.")
            write = asyncio.create_task(asyncio.to_thread(self._write_drive_index, project_id, project, download))
            try:
                vectors = await asyncio.shield(write)
            except asyncio.CancelledError:
                await asyncio.gather(write, return_exceptions=True)
                raise
            except OSError:
                raise UserError("Не удалось обновить локальный индекс Google Drive.") from None
            event.update(файлы=count, пропущено=len(download.skipped), векторы=vectors)
            return SyncResult(count, download.skipped, vectors)

    async def sync_drive(
        self, project_id: str, project: Project, *, on_progress: Callable[[str], None] | None = None,
    ) -> SyncResult:
        if project_id in self._manual_drive_syncs:
            raise UserError("Синхронизация этого проекта уже идет.")
        lock = self._drive_syncs.setdefault(project_id, asyncio.Lock())
        self._manual_drive_syncs.add(project_id)
        try:
            if lock.locked() and on_progress is not None:
                on_progress("Ожидаю завершения фоновой проверки Google Drive.")
            async with lock:
                return await self._download_drive(project_id, project, progress=self._drive_progress(project_id, on_progress))
        finally:
            self._manual_drive_syncs.discard(project_id)

    async def check_drive(
        self, project_id: str, project: Project, *, scheduled_at: float | None = None,
    ) -> SyncResult | None:
        if not (self.settings.drive_auto_sync_interval_minutes and self.google.connected and project.has_drive_sources):
            return None
        lock = self._drive_syncs.setdefault(project_id, asyncio.Lock())
        if lock.locked() or project_id in self._manual_drive_syncs or project_id in self._drive_workers:
            return None
        async with lock:
            if scheduled_at is not None:
                lead = scheduled_at - monotonic()
                if lead >= 1:
                    try:
                        await asyncio.to_thread(self.google.prepare_drive_access, int(lead))
                    except Exception as exc:
                        logger.warning("Не удалось заранее обновить токен Google Drive (%s).", type(exc).__name__)
                await asyncio.sleep(max(0, scheduled_at - monotonic()))
            async with self.telemetry.run("Фоновая проверка Google Drive", проект=project_id) as event:
                progress_started = monotonic()
                progress = self._drive_progress(project_id)
                inventory = await self._drive_request(
                    project_id, progress, lambda: self.google.drive_inventory(project, progress=progress),
                )
                checked_at = datetime.now(timezone.utc)
                manifest = inventory.manifest()
                index = await asyncio.to_thread(self._read_drive_index, project_id, project)
                changed = index is None or index.manifest != manifest
                event.update(изменения=changed, файлов=len(manifest), время_проверки=checked_at.isoformat(),
                             проверка_сек=round(monotonic() - progress_started, 3))
                check = DriveCheck(source_key=self._source_key(project), checked_at=checked_at)
                await asyncio.to_thread(write_private_json, self._drive_check_path(project_id), check.model_dump(mode="json"))
                if not changed:
                    return None
                return await self._download_drive(
                    project_id, project, progress=self._drive_progress(project_id), inventory=inventory,
                )

    async def documents(self, project: Project, *, project_id: str | None = None) -> list[KnowledgeDocument]:
        with self.telemetry.span("Загрузка базы знаний") as event:
            path = project.knowledge_path(self.settings.root)
            documents: list[KnowledgeDocument] = list(await asyncio.to_thread(local_knowledge, path))
            documents.extend(await self.google.knowledge(project, self.telemetry))
            if project_id is not None:
                index = await asyncio.to_thread(self._read_drive_index, project_id, project)
                if index:
                    documents.extend(index.files)
                    event["файлы_drive"] = len(index.files)
            event["документы"] = len(documents)
            return documents

    async def embedding_scores(self, query: str, texts: list[str]) -> np.ndarray:
        assert self.client is not None
        with self.telemetry.span("Векторизация RAG", model=self.model, kind="embedding") as event:
            tokens = 0
            vectors = []
            queries = chunk_text(query, size=4500, overlap=200)
            inputs = queries + texts
            for offset in range(0, len(inputs), 64):
                batch = inputs[offset:offset + 64]
                result = await self.client.embeddings.create(model=self.model, input=batch)
                items = sorted(result.data, key=lambda item: item.index)
                if [item.index for item in items] != list(range(len(batch))):
                    raise ValueError("API embeddings вернул неполный пакет.")
                vectors.extend(item.embedding for item in items)
                if result.usage:
                    tokens += result.usage.prompt_tokens
            matrix = np.asarray(vectors)
            if not np.all(np.isfinite(matrix)) or not queries:
                raise ValueError("API embeddings вернул некорректные векторы.")
            event["токены"] = {"input": tokens, "total": tokens}
            return cosine_similarity(matrix[:len(queries)], matrix[len(queries):]).max(axis=0)

    async def search(
        self, query: str, documents: list[KnowledgeDocument], *, task_scopes: tuple[str, ...] | None = None,
        project_id: str | None = None,
    ) -> list[Fragment]:
        with self.telemetry.span("Поиск RAG") as event:
            fragments = []
            for document in documents:
                if isinstance(document, IndexedFile):
                    source, chunks = document.name, document.chunks
                else:
                    source, text = document
                    chunks = chunk_text(text)
                fragments.extend(Fragment(source, part) for part in chunks)
            event["чанки"] = len(fragments)
            if not fragments:
                event.update(режим="пустая база", найдено=0)
                return []
            texts = [item.text for item in fragments]
            event["режим"] = "TF-IDF"
            lexical = await asyncio.to_thread(tfidf_scores, query, texts)
            scores = lexical
            search_type = "tfidf"
            if self.vectors is not None and project_id is not None:
                try:
                    dense = await asyncio.to_thread(self.vectors.scores, project_id, query, texts)
                    scores = reciprocal_rank_fusion(lexical, dense)
                    event["режим"] = "hybrid"
                    search_type = "hybrid"
                except Exception as exc:
                    event["резерв"] = type(exc).__name__
            elif self.client:
                try:
                    scores = await self.embedding_scores(query, texts)
                    event["режим"] = "API embeddings"
                    search_type = "api"
                except Exception:
                    event["резерв"] = "API embeddings недоступен"
            indexes = [index for index in np.argsort(-scores, kind="stable")[:self.top_k] if scores[index] > 0]
            if task_scopes is not None and search_type in {"tfidf", "hybrid"}:
                if task_scopes:
                    scoped = await asyncio.to_thread(scoped_task_candidates, fragments, task_scopes, self.top_k)
                    preferred = list(dict.fromkeys([*scoped, *indexes]))[:self.top_k]
                else:
                    preferred = task_overview_candidates(fragments, lexical, indexes, self.top_k)
                event["приоритетные_файлы"] = preferred != indexes
                indexes = preferred
            ranked = [
                Fragment(fragments[index].source, fragments[index].text, float(scores[index]), search_type)
                for index in indexes
            ]
            event["найдено"] = len(ranked)
            event["тип_поиска"] = search_type
            return ranked

    async def close(self) -> None:
        if self.client:
            await self.client.close()
