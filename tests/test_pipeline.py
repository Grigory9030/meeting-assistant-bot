import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from src.config import Model, Project, Settings
from src.google_sync import GoogleWorkspace
from src.pipeline import InvalidReport, Pipeline, Prompts
from src.rag import Retriever
from src.schemas import MeetingReport
from src.telemetry import Telemetry


ROOT = Path(__file__).resolve().parents[1]
QUOTE = "Тимур: Я выгружу список возвратов."
TRANSCRIPT = f"{QUOTE} Срок согласуем отдельно."
MODEL = Model("https://example.com/v1", "учебная-модель", "тест")


def report_payload(tasks: list[dict]) -> dict:
    return {
        "summary": ["Обсудили возвраты."], "decisions": [], "tasks": tasks,
        "open_questions": [], "risks": [],
    }


def task(quote: str = QUOTE, deadline: str | None = "к пятнице") -> dict:
    return {"owner": "Тимур", "task": "Выгрузить список возвратов", "deadline": deadline,
            "quote": quote, "status": "verified"}


def test_strict_schema():
    report = MeetingReport.model_validate_json(json.dumps(report_payload([task(deadline=None)])))
    assert report.tasks[0].deadline is None
    with pytest.raises(ValidationError):
        MeetingReport.model_validate(report_payload([{**task(), "deadline": 5}]))
    with pytest.raises(ValidationError):
        MeetingReport.model_validate({**report_payload([]), "extra": []})
    with pytest.raises(ValidationError):
        MeetingReport.model_validate(report_payload([{**task(), "status": "guess"}]))


def test_two_steps_with_grounding(tmp_path):
    knowledge = tmp_path / "demo_data"
    knowledge.mkdir()
    (knowledge / "playbook.md").write_text("Тимур анализирует возвраты.", encoding="utf-8")
    project = Project(title="Учебный проект", knowledge_dir="demo_data")
    settings = Settings(tmp_path, {}, {"demo": project})
    telemetry = Telemetry(settings)
    client = AsyncMock()
    client.complete.side_effect = [
        json.dumps(report_payload([task()])),
        json.dumps({**report_payload([task(deadline=None), task("Этой цитаты нет.")]),
                    "verification_notes": ["Срок не назван."]}),
    ]
    retriever = Retriever(settings, GoogleWorkspace(settings), telemetry)
    pipeline = Pipeline(client, retriever, telemetry, Prompts.load(ROOT))
    result = asyncio.run(pipeline.analyze(TRANSCRIPT, project, MODEL))

    first, second = client.complete.await_args_list
    assert "Тимур" in first.args[1]["контекст"][0]["текст"]
    assert second.args[1]["черновик"]["tasks"][0]["deadline"] == "к пятнице"
    assert first.args[1]["транскрипт"] == second.args[1]["транскрипт"] == TRANSCRIPT
    assert first.args[3].startswith("v2_extract@")
    assert second.args[3].startswith("v2_verify@")
    assert len(result.tasks) == 1
    assert result.tasks[0].status == "needs_clarification"
    assert result.tasks[0].quote == QUOTE
    assert len(result.verification_notes) == 2
    log = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert TRANSCRIPT not in log
    assert "Выгрузить список" not in log
    assert "Поиск RAG" in log


def test_baseline_one_call_and_invalid_json(tmp_path):
    project = Project(title="Учебный", knowledge_dir="demo_data")
    settings = Settings(tmp_path, {}, {"demo": project})
    telemetry = Telemetry(settings)
    client = AsyncMock()
    client.complete.return_value = "не JSON"
    retriever = AsyncMock()
    pipeline = Pipeline(client, retriever, telemetry, Prompts.load(ROOT))
    with pytest.raises(InvalidReport, match="схемы JSON"):
        asyncio.run(pipeline.analyze(TRANSCRIPT, project, MODEL, baseline=True))
    client.complete.assert_awaited_once()
    assert client.complete.await_args.args[1] == {"транскрипт": TRANSCRIPT}
    retriever.documents.assert_not_awaited()


def test_long_transcript_verifies_each_part_against_its_source(tmp_path):
    project = Project(title="Учебный", knowledge_dir="demo_data")
    settings = Settings(tmp_path, {}, {"demo": project})
    client, retriever = AsyncMock(), AsyncMock()
    retriever.documents.return_value = []
    retriever.search.return_value = []
    client.complete.return_value = json.dumps(report_payload([]))
    pipeline = Pipeline(client, retriever, Telemetry(settings), Prompts.load(ROOT), segment_size=90)
    text = ("Лида: Встреча началась. Обсудили возвраты и вопросы по терминалу.\n" * 9).strip()
    result = asyncio.run(pipeline.analyze(text, project, MODEL))
    inputs = [call.args[1]["транскрипт"] for call in client.complete.await_args_list]
    assert len(inputs) > 2 and len(inputs) % 2 == 0
    assert all(a == b and a in text and len(a) <= 90 for a, b in zip(inputs[::2], inputs[1::2]))
    assert result.summary == ["Обсудили возвраты."]
