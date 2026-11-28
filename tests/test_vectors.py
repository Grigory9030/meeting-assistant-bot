import asyncio
from unittest.mock import MagicMock

import numpy as np

from src.config import Settings
from src.google_sync import GoogleWorkspace
from src.rag import Retriever
from src.telemetry import Telemetry
from src.vectors import LocalVectors, reciprocal_rank_fusion


def test_rrf_balances_lexical_and_dense_ranks():
    fused = reciprocal_rank_fusion(np.array([0.9, 0.3, 0]), np.array([0, 0.5, 0.9]))
    assert int(np.argmax(fused)) == 1
    assert fused[0] == fused[2] == 1 / 61


def test_vector_cache_reuses_only_matching_chunks(tmp_path, monkeypatch):
    vectors = LocalVectors(Settings(tmp_path, {}, {}))
    infer = MagicMock(side_effect=lambda texts: np.array([[len(text), 1] for text in texts], dtype=np.float32))
    monkeypatch.setattr(vectors, "encode", infer)
    assert vectors.rebuild("demo", ["первый", "старый", "первый"]) == 2
    infer.assert_called_once_with(["первый", "старый"])
    assert vectors.rebuild("demo", ["первый", "новый"]) == 2
    infer.assert_called_with(["новый"])
    assert len(vectors.scores("demo", "вопрос", ["первый", "новый"])) == 2
    infer.assert_called_with(["вопрос"])


def test_hybrid_search_and_offline_fallback(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {}, {})
    telemetry = Telemetry(settings)
    vectors = MagicMock()
    vectors.scores.return_value = np.array([0, 0.4, 0.95])
    retriever = Retriever(settings, GoogleWorkspace(settings), telemetry, vectors=vectors)
    docs = [("термины", "Флаер"), ("план", "Листовка для акции"), ("синоним", "Рекламный буклет")]
    monkeypatch.setattr("src.rag.tfidf_scores", lambda *_: np.array([0.9, 0.3, 0]))
    hits = asyncio.run(retriever.search("Флаер", docs, project_id="demo"))
    assert [hit.source for hit in hits] == ["план", "термины", "синоним"]
    assert all(hit.search_type == "hybrid" for hit in hits)
    vectors.scores.side_effect = RuntimeError("нет локальной модели")
    hits = asyncio.run(retriever.search("Флаер", docs, project_id="demo"))
    assert [hit.source for hit in hits] == ["термины", "план"]
    assert all(hit.search_type == "tfidf" for hit in hits)
