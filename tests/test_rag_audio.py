import asyncio
from pathlib import Path
import shutil
import wave

import numpy as np
import pytest

from src.audio import CHUNK_LIMIT, SAMPLE_RATE, join_transcripts, prepare_chunks, split_wav
from src.config import Settings
from src.google_sync import GoogleWorkspace
from src.rag import Retriever, chunk_text, tfidf_scores
from src.render import split_messages
from src.telemetry import Telemetry
from tools.recorder_win import Track, mix


def test_chunk_boundaries_and_overlap():
    text = "Первый абзац: термины и участники.\n\n" + "Следующая фраза описывает задачу. " * 12
    fragments = chunk_text(text, size=80, overlap=16)
    assert len(fragments) > 3
    assert all(fragment in text and len(fragment) <= 80 for fragment in fragments)
    assert fragments[0][:14] == "Первый абзац: "
    assert fragments[0].endswith(fragments[1].split()[0]) or fragments[1].split()[0] in fragments[0][-16:]
    assert chunk_text(" " * 30, size=10, overlap=2) == []
    with pytest.raises(ValueError):
        chunk_text("текст", size=10, overlap=10)


def test_tfidf_cosine_ranking():
    documents = ["Маяк-17 выдача заказов", "настройки терминала Берег-4", "Тимур возвраты"]
    scores = tfidf_scores(documents[0], documents)
    assert scores[0] == pytest.approx(1.0)
    assert int(np.argmax(tfidf_scores("ошибка терминала в берег", documents))) == 1
    assert list(tfidf_scores("", documents)) == [0, 0, 0]


def test_tfidf_matches_russian_task_inflections():
    documents = ["Обсуждение доставки", "План по задачам", "Перечень задач"]
    for query in ("задачи", "задачам", "задач"):
        scores = tfidf_scores(query, documents)
        assert min(scores[1:]) > scores[0] + 0.15


def test_embedding_fallback(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {"EMBEDDINGS_API_KEY": "тест", "RAG_TOP_K": "1"}, {})
    retriever = Retriever(settings, GoogleWorkspace(settings), Telemetry(settings))

    async def failing(*_):
        raise RuntimeError("внешний сервис недоступен")

    monkeypatch.setattr(retriever, "embedding_scores", failing)

    async def run():
        try:
            return await retriever.search("сверка остатков", [
                ("несвязанный", "Курьерское окно"), ("справочник", "Сверка остатков раз в день"),
            ])
        finally:
            await retriever.close()

    hits = asyncio.run(run())
    assert hits[0].source == "справочник"
    assert "резерв" in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8")


def wav_file(path: Path, rate: int, payload: bytes) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(payload)


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as stream:
        return stream.readframes(stream.getnframes())


def test_wav_chunk_cap_and_five_second_overlap(tmp_path):
    frames = np.arange(95, dtype="<i2").tobytes()
    source = tmp_path / "source.wav"
    wav_file(source, 10, frames)
    chunks = list(split_wav(source, tmp_path, limit=184))
    assert len(chunks) == 3
    assert all(chunk.stat().st_size <= 184 for chunk in chunks)
    assert read_wav(chunks[0])[-100:] == read_wav(chunks[1])[:100]
    assert read_wav(chunks[2])[-2:] == frames[-2:]


def test_wasapi_callback_preserves_silence_between_packets(tmp_path):
    path = tmp_path / "track.wav"
    packet = b"\x04\x00" * 10
    with wave.open(str(path), "wb") as stream:
        track = Track(stream, channels=1, rate=100)
        track.started = 1.0
        track.write(packet, 10, 1.1)
        track.write(packet, 10, 1.4)
    assert read_wav(path) == packet + bytes(40) + packet


def test_ffmpeg_mix_and_conversion(tmp_path):
    import os

    ffmpeg = os.environ.get("TEST_FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("Для интеграционного теста нужен FFmpeg.")
    settings = Settings(tmp_path, {"FFMPEG_PATH": ffmpeg}, {})
    pcm = (4 * np.sin(np.arange(8000) / 10) * 1000).astype("<i2").tobytes()
    tracks = [tmp_path / "system.wav", tmp_path / "mic.wav"]
    for track in tracks:
        wav_file(track, 8000, pcm)
    output = tmp_path / "mixed.ogg"
    mix(settings, tracks, [0.0, 0.1], output)
    assert output.read_bytes()[:4] == b"OggS"
    chunks = prepare_chunks(output, tmp_path, settings)
    assert len(chunks) == 1 and chunks[0].stat().st_size <= CHUNK_LIMIT
    with wave.open(str(chunks[0]), "rb") as stream:
        assert stream.getframerate() == SAMPLE_RATE
        assert 1.05 <= stream.getnframes() / SAMPLE_RATE <= 1.15


def test_overlap_and_telegram_message_length():
    assert join_transcripts("Потом обсуждаем новый план.", "обсуждаем новый план, а дальше последствия.") == (
        "Потом обсуждаем новый план, а дальше последствия."
    )
    content = "Блок\n\n" + "🙂" * 4000 + "\nКонец"
    parts = split_messages(content)
    assert "".join(parts) == content
    assert all(len(part.encode("utf-16-le")) // 2 <= 4000 for part in parts)
