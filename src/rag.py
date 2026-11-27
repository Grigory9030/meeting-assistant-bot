import asyncio
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Protocol

import numpy as np
from openai import AsyncOpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import Project, Settings, UserError
from .telemetry import Telemetry


@dataclass(frozen=True)
class Fragment:
    source: str
    text: str
    score: float = 0.0


class KnowledgeSource(Protocol):
    async def knowledge(self, project: Project, telemetry: Telemetry) -> list[tuple[str, str]]: ...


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
        if file.suffix.lower() in {".md", ".txt"} and file.is_file():
            if file.resolve().is_relative_to(path):
                try:
                    documents.append((file.relative_to(path).as_posix(), file.read_text(encoding="utf-8-sig")))
                except (OSError, UnicodeError):
                    raise UserError("Не удалось прочитать локальный справочник в UTF-8.") from None
    return documents


def tfidf_scores(query: str, texts: list[str]) -> np.ndarray:
    if not texts or not re.search(r"\w", query):
        return np.zeros(len(texts))
    scores = np.zeros(len(texts))
    for weight, options in (
        (0.55, {"token_pattern": r"(?u)\b\w+\b", "ngram_range": (1, 2)}),
        (0.45, {"analyzer": "char_wb", "ngram_range": (2, 4)}),
    ):
        vectorizer = TfidfVectorizer(**options)
        try:
            vectors = vectorizer.fit_transform(texts)
        except ValueError:
            continue
        scores += weight * cosine_similarity(vectorizer.transform([query]), vectors)[0]
    return scores


class Retriever:
    def __init__(self, settings: Settings, google: KnowledgeSource, telemetry: Telemetry):
        self.settings, self.google, self.telemetry = settings, google, telemetry
        self.model = settings.get("EMBEDDINGS_MODEL", "text-embedding-3-small")
        key = settings.get("EMBEDDINGS_API_KEY")
        self.client = AsyncOpenAI(
            api_key=key, base_url=settings.get("EMBEDDINGS_BASE_URL", "https://api.openai.com/v1"),
            timeout=35.0, max_retries=1,
        ) if key else None
        self.top_k = settings.integer("RAG_TOP_K", 5, 1, 12)

    @property
    def mode(self) -> str:
        return "API embeddings с резервом TF-IDF" if self.client else "локальный TF-IDF"

    async def documents(self, project: Project) -> list[tuple[str, str]]:
        with self.telemetry.span("Загрузка базы знаний") as event:
            path = project.knowledge_path(self.settings.root)
            documents = await asyncio.to_thread(local_knowledge, path)
            documents.extend(await self.google.knowledge(project, self.telemetry))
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

    async def search(self, query: str, documents: list[tuple[str, str]]) -> list[Fragment]:
        with self.telemetry.span("Поиск RAG") as event:
            fragments = [
                Fragment(source, part)
                for source, text in documents
                for part in chunk_text(text)
            ]
            event["чанки"] = len(fragments)
            if not fragments:
                event.update(режим="пустая база", найдено=0)
                return []
            texts = [item.text for item in fragments]
            event["режим"] = "TF-IDF"
            scores = None
            if self.client:
                try:
                    scores = await self.embedding_scores(query, texts)
                    event["режим"] = "API embeddings"
                except Exception:
                    event["резерв"] = "API embeddings недоступен"
            if scores is None:
                scores = await asyncio.to_thread(tfidf_scores, query, texts)
            ranked = [
                Fragment(fragments[index].source, fragments[index].text, float(scores[index]))
                for index in np.argsort(-scores, kind="stable")[:self.top_k]
                if scores[index] > 0
            ]
            event["найдено"] = len(ranked)
            return ranked

    async def close(self) -> None:
        if self.client:
            await self.client.close()
