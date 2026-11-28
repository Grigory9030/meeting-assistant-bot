from hashlib import sha256
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from zipfile import BadZipFile

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .config import Settings
from .private_store import private_path


logger = logging.getLogger(__name__)
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def reciprocal_rank_fusion(*channels: np.ndarray, k: int = 60, depth: int = 40) -> np.ndarray:
    fused = np.zeros(len(channels[0]))
    for scores in channels:
        order = [i for i in np.argsort(-scores, kind="stable")[:depth] if scores[i] > 0]
        for rank, i in enumerate(order, 1):
            fused[i] += 1 / (k + rank)
    return fused


def chunk_keys(texts: list[str]) -> list[str]:
    return [sha256(text.encode("utf-8")).hexdigest() for text in texts]


class LocalVectors:
    def __init__(self, settings: Settings):
        self.root = settings.root
        self.model_name = settings.get("RAG_LOCAL_EMBEDDING_MODEL", DEFAULT_MODEL)
        self.model = None
        self.lock = Lock()
        self.retry_at = 0.0

    def path(self, project_id: str) -> Path:
        return private_path(self.root, "vector_cache", project_id, "vectors.npz")

    def encode(self, texts: list[str]) -> np.ndarray:
        with self.lock:
            if self.model is None:
                if monotonic() < self.retry_at:
                    raise RuntimeError("Локальная модель пока недоступна.")
                try:
                    from fastembed import TextEmbedding

                    self.model = TextEmbedding(
                        model_name=self.model_name, cache_dir=str(self.root / "private_data" / "embedding_models"),
                        threads=2,
                    )
                except Exception:
                    self.retry_at = monotonic() + 300
                    raise
            vectors = np.asarray(list(self.model.embed(texts, batch_size=32)), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError("Локальная модель вернула некорректные векторы.")
        return vectors

    def read(self, project_id: str) -> dict[str, np.ndarray]:
        try:
            with np.load(self.path(project_id), allow_pickle=False) as data:
                if data["model"].item() != self.model_name:
                    return {}
                vectors, keys = data["vectors"], data["keys"]
                if vectors.ndim != 2 or len(vectors) != len(keys) or not np.isfinite(vectors).all():
                    return {}
                return dict(zip(keys, vectors))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            logger.warning("Кэш векторов недоступен. Векторы будут рассчитаны заново.")
            return {}

    def rebuild(self, project_id: str, texts: list[str]) -> int:
        path = self.path(project_id)
        unique = dict(zip(chunk_keys(texts), texts))
        if not unique:
            path.unlink(missing_ok=True)
            return 0
        cached = self.read(project_id)
        missing = [key for key in unique if key not in cached]
        if missing:
            cached.update(zip(missing, self.encode([unique[key] for key in missing])))
        matrix = np.asarray([cached[key] for key in unique], dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, model=self.model_name, keys=list(unique), vectors=matrix)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return len(matrix)

    def scores(self, project_id: str, query: str, texts: list[str]) -> np.ndarray:
        cached = self.read(project_id)
        keys = chunk_keys(texts)
        unique = dict(zip(keys, texts))
        missing = [key for key in unique if key not in cached]
        encoded = self.encode([query, *(unique[key] for key in missing)])
        cached.update(zip(missing, encoded[1:]))
        matrix = np.asarray([cached[key] for key in keys])
        return cosine_similarity(encoded[:1], matrix)[0]
