import asyncio
from contextlib import contextmanager
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
from openai import RateLimitError
import pytest

from src.audio import Transcriber
from src.config import Model, Settings
from src.drive import DriveDownloader, DriveFile
from src.google_sync import GoogleWorkspace
from src.llm import LLM
from src.telemetry import Telemetry


def test_public_drive_download_confirms_and_streams(tmp_path, monkeypatch):
    seen = []

    def respond(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                '<form id="download-form"><input name="uuid" value="abc"><input name="confirm" value="yes"></form>'
            ))
        return httpx.Response(200, headers={"content-type": "application/octet-stream"}, content=b"OggS-data")

    client_class = httpx.AsyncClient
    monkeypatch.setattr("src.drive.httpx.AsyncClient", lambda **_: client_class(
        transport=httpx.MockTransport(respond),
    ))
    settings = Settings(tmp_path, {}, {})
    downloader = DriveDownloader(settings, GoogleWorkspace(settings))
    path = tmp_path / "audio"
    asyncio.run(downloader.download(DriveFile("abcdEFGH1234"), path))
    assert path.read_bytes() == b"OggS-data"
    assert seen[1].url.params["uuid"] == "abc"
    assert seen[1].url.params["id"] == "abcdEFGH1234"


def test_stt_openai_compatible_requests_and_join(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {"GROQ_API_KEY": "тест", "GROQ_STT_LANGUAGE": "auto"}, {})
    calls = []

    def fake_chunks(source, folder, config):
        assert source == tmp_path / "input"
        paths = [folder / "first.wav", folder / "second.wav"]
        for path in paths:
            path.write_bytes(b"audio")
        return paths

    async def transcribe(**params):
        assert params["file"].read() == b"audio"
        calls.append(params)
        text = ("Лида: К концу дня." if len(calls) == 1 else "к концу дня, если успеем.")
        return SimpleNamespace(text=text)

    client_context = MagicMock()
    client = client_context.__aenter__.return_value
    client.audio.transcriptions.create = transcribe
    constructor = MagicMock(return_value=client_context)
    monkeypatch.setattr("src.audio.prepare_chunks", fake_chunks)
    monkeypatch.setattr("src.audio.AsyncOpenAI", constructor)
    text = asyncio.run(Transcriber(settings, Telemetry(settings)).transcribe(tmp_path / "input"))
    assert constructor.call_args.kwargs["base_url"] == "https://api.groq.com/openai/v1"
    assert all(call["model"] == "whisper-large-v3-turbo" and "language" not in call for call in calls)
    assert text == "Лида: К концу дня, если успеем."
    assert list((tmp_path / "recordings").iterdir()) == []


def test_llm_usage_and_prompt_versions_are_logged_without_payload(tmp_path, monkeypatch):
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    cloud = MagicMock()
    telemetry.cloud = cloud
    client_context = MagicMock()
    client = client_context.__aenter__.return_value
    client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=123, completion_tokens=45, total_tokens=168),
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{}"))],
    ))
    monkeypatch.setattr("src.llm.AsyncOpenAI", MagicMock(return_value=client_context))
    model = Model("https://example.com/v1", "учебная-модель", "тест", json_mode=False)
    raw = asyncio.run(LLM(telemetry).complete(
        "учебный промпт", {"транскрипт": "учебная запись"}, model, "v2_extract@test", "Шаг 1",
    ))
    assert raw == "{}"
    request = client.chat.completions.create.await_args.kwargs
    assert "response_format" not in request
    assert "MeetingReport" in request["messages"][0]["content"]
    event = json.loads(telemetry.path.read_text(encoding="utf-8"))
    assert event["токены"] == {"input": 123, "output": 45, "total": 168}
    assert "учебная запись" not in str(event)
    assert cloud.start_as_current_observation.call_args.kwargs["version"] == "v2_extract@test"
    observation = cloud.start_as_current_observation.return_value.__enter__.return_value
    assert observation.update.call_args.kwargs["usage_details"]["total"] == 168


def test_eval_llm_retries_same_request_after_provider_limit(tmp_path, monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("src.llm.asyncio.sleep", sleep)
    model = Model("https://example.com/v1", "учебная-модель", "тест")
    request = httpx.Request("POST", "https://example.com/v1/chat/completions")
    limited = RateLimitError("Учебный лимит", response=httpx.Response(
        429, request=request, headers={"retry-after": "7.5"},
    ), body=None)
    connection = MagicMock()
    connection.chat.completions.create = AsyncMock(side_effect=[limited, "ответ"])
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    event = {}
    result = asyncio.run(LLM(telemetry, rate_limit_retries=5).request(connection, model, {}, [], event))
    assert result == "ответ"
    assert connection.chat.completions.create.await_args_list[0] == (
        connection.chat.completions.create.await_args_list[1]
    )
    sleep.assert_awaited_once_with(8.0)
    assert event["повторы_429"] == 1


def test_telemetry_flushes_once_after_root_closes_on_success_and_error(tmp_path):
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    telemetry.cloud = MagicMock()
    events = []

    @contextmanager
    def observation(**params):
        events.append(("открытие", params))
        yield MagicMock(trace_id="a" * 32)
        events.append(("закрытие", params["name"]))

    telemetry.cloud.start_as_current_observation.side_effect = observation
    telemetry.cloud.flush.side_effect = lambda: events.append(("flush", None))

    async def run(success):
        async with telemetry.run("Встреча"):
            async with telemetry.run("Разбор"):
                with telemetry.span("Поиск RAG"):
                    pass
            if not success:
                raise ValueError("учебная ошибка приложения")

    asyncio.run(run(True))
    with pytest.raises(ValueError):
        asyncio.run(run(False))

    assert events.count(("flush", None)) == 2
    assert events[5:7] == events[12:14] == [("закрытие", "Встреча"), ("flush", None)]
    rows = [json.loads(row) for row in telemetry.path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["запуск"] == rows[2]["запуск"] == "a" * 32
    assert rows[-1]["ошибка"] == "ValueError"


def test_langfuse_sdk_exports_physical_root_with_nested_steps(tmp_path):
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    telemetry.cloud = Langfuse(
        public_key="pk-lf-unit-test", secret_key="sk-lf-unit-test", base_url="https://example.test",
        tracer_provider=provider, span_exporter=exporter,
    )

    async def run():
        async with telemetry.run("Обработка встречи"):
            async with telemetry.run("Разбор встречи"):
                with telemetry.span("Поиск RAG"):
                    pass
                for name, version in (("Шаг 1", "v2_extract@test"), ("Шаг 2", "v2_verify@test")):
                    with telemetry.span(name, model="учебная-модель", version=version, kind="generation") as step:
                        step["токены"] = {"input": 4, "output": 3, "total": 7}

    try:
        asyncio.run(run())
        spans = {span.name: span for span in exporter.get_finished_spans()}
        root, analysis = spans["Обработка встречи"], spans["Разбор встречи"]
        assert root.parent is None
        assert analysis.parent.span_id == root.context.span_id
        for name in ("Поиск RAG", "Шаг 1", "Шаг 2"):
            assert spans[name].parent.span_id == analysis.context.span_id
            assert spans[name].context.trace_id == root.context.trace_id
        local_ids = {json.loads(line)["запуск"] for line in telemetry.path.read_text(encoding="utf-8").splitlines()}
        assert local_ids == {f"{root.context.trace_id:032x}"}
    finally:
        telemetry.cloud.shutdown()
