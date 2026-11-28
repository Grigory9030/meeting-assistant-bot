import asyncio
import csv
from datetime import date
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from aiogram import Bot, Dispatcher
from aiogram.types import Update
import pytest

from eval.run_eval import Case, markdown, score
from src.bot import MeetingBot
from src.config import Project, Settings, UserError
from src.drive import ConfirmForm, DriveFile, parse_drive_link
from src.google_sync import GoogleWorkspace, HEADERS, extract_doc_text, open_tasks
from src.inbox import Job, enqueue
from src.schemas import MeetingReport, MeetingTask
from src.state import State
from src.telemetry import Telemetry


ROOT = Path(__file__).resolve().parents[1]
TASK = MeetingTask(
    task="=Сверить остатки", owner="Тимур", deadline=None,
    quote="Тимур: Сверю остатки.", status="needs_clarification",
)


def test_drive_links_and_public_confirmation():
    assert parse_drive_link("файл https://drive.google.com/file/d/abcdEFGH1234/view?resourcekey=0-Abcdef_123") == (
        DriveFile("abcdEFGH1234", "0-Abcdef_123")
    )
    assert parse_drive_link("заметки https://drive.google.com.example.com/file/d/abcdEFGH1234/view") is None
    with pytest.raises(UserError):
        parse_drive_link("https://drive.google.com/drive/folders/abcdEFGH1234")
    confirm = ConfirmForm()
    confirm.feed('<form id="download-form"><input name="uuid" value="123"/><input name="id" value="подмена"></form>')
    assert confirm.fields == {"uuid": "123"}


def test_google_read_formats():
    assert extract_doc_text({"body": {"content": [{"textRun": {"content": "строка\n"}}]}}) == "строка\n"
    values = [HEADERS + ["Статус задачи"], ["", "", "Закрытая", "", "", "", "", "Готово"],
              ["", "", "Проверить выручку", "Нина", "завтра"]]
    assert open_tasks(values) == [
        ("Google Sheets", "Открытая задача: Проверить выручку. Ответственный: Нина. Срок: завтра")
    ]


def test_csv_confirmation_state_and_duplicate_protection(tmp_path):
    state = State(tmp_path / "logs" / "state.sqlite3")
    settings = Settings(tmp_path, {}, {})
    google = GoogleWorkspace(settings)
    project = Project(title="Учебный", knowledge_dir="demo_data")
    day = date(2026, 11, 27)
    key = state.create(10, 10, "demo", day, [TASK])
    assert not (tmp_path / "logs" / "saved_tasks.csv").exists()
    assert state.take(key, 11, 10, "save") == ("missing", None)
    assert state.take(key, 10, 11, "save") == ("missing", None)
    status, approval = state.take(key, 10, 10, "save")
    assert status == "claimed" and approval.tasks == [TASK]
    assert state.take(key, 10, 10, "save") == ("saving", None)

    async def save_twice():
        for _ in range(2):
            await google.save("demo", project, approval.tasks, key, day)

    asyncio.run(save_twice())
    state.finish(key, True)
    assert state.take(key, 10, 10, "save") == ("saved", None)
    with (tmp_path / "logs" / "saved_tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
        header, row = list(csv.reader(stream))
    assert header == HEADERS
    assert row[1:5] == ["demo", "'=Сверить остатки", "Тимур", ""]
    assert row[-1].endswith(f"[ID: {key}:1]")
    another = state.create(10, 10, "demo", day, [TASK])
    assert state.take(another, 10, 10, "cancel") == ("cancelled", None)
    assert state.take(another, 10, 10, "save") == ("cancelled", None)


def test_google_append_uses_raw_and_skips_existing(tmp_path, monkeypatch):
    google = GoogleWorkspace(Settings(tmp_path, {}, {}))
    project = Project(title="Учебный", knowledge_dir="demo_data")
    sheet = MagicMock()
    sheet.row_values.return_value = HEADERS
    sheet.col_values.return_value = ["цитата\n[ID: 1:1]"]
    monkeypatch.setattr(google, "sheet", lambda _: sheet)
    first = ["", "", "уже есть", "", "", "", "другая цитата\n[ID: 1:1]"]
    second = ["", "", "новая", "", "", "", "другая цитата\n[ID: 1:2]"]
    google.write_sheet(project, [first, second])
    sheet.append_rows.assert_called_once_with(
        [second], value_input_option="RAW", insert_data_option="INSERT_ROWS", table_range="A:G",
    )


@pytest.mark.parametrize(("project_id", "notice"), [
    ("demo", "В демо-режиме задачи попадут в локальный файл logs/saved_tasks.csv."),
    ("work", "Google Таблица для проекта не подключена - задачи сохранятся "
             "в локальный файл logs/saved_tasks.csv."),
])
def test_whitelist_and_approval_normal_entry_points(tmp_path, project_id, notice):
    settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10", "DEEPSEEK_API_KEY": "тест"},
                        {project_id: Project(title="Учебный", knowledge_dir="demo_data")})
    runtime = MagicMock()
    runtime.settings = settings
    runtime.telemetry = Telemetry(settings)
    runtime.google = GoogleWorkspace(settings)
    runtime.pipeline.analyze = AsyncMock(return_value=MeetingReport(
        summary=["Обсудили остатки."], decisions=[], tasks=[TASK], open_questions=[], risks=[],
    ))
    app = MeetingBot(runtime)
    app.state.set_mode(10, "meeting")
    app.state.set_preference(10, "project_id", project_id)
    dp = Dispatcher()
    dp.include_router(app.router())

    def message(user_id, chat_type, message_id):
        return {
            "message_id": message_id, "date": 1_700_000_000,
            "chat": {"id": user_id, "type": chat_type},
            "from": {"id": user_id, "is_bot": False, "first_name": "Тест"},
            "text": TASK.quote,
        }

    async def run():
        bot = Bot("123456:TEST")
        send = AsyncMock(return_value=True)
        bot.session = send
        await dp.feed_update(bot, Update.model_validate({"update_id": 1, "message": message(11, "private", 1)}))
        await dp.feed_update(bot, Update.model_validate({"update_id": 2, "message": message(10, "group", 2)}))
        runtime.pipeline.analyze.assert_not_awaited()
        await dp.feed_update(bot, Update.model_validate({"update_id": 3, "message": message(10, "private", 3)}))
        runtime.pipeline.analyze.assert_awaited_once()
        assert not (tmp_path / "logs" / "saved_tasks.csv").exists()
        sent = [call.args[1] for call in send.await_args_list]
        prompt = next(item for item in sent if getattr(item, "reply_markup", None))
        assert prompt.text == f"Сохранить задачи этого разбора?\n{notice}"
        data = prompt.reply_markup.inline_keyboard[0][0].callback_data
        callback = {
            "id": "callback", "chat_instance": "chat", "data": data,
            "from": {"id": 10, "is_bot": False, "first_name": "Тест"},
            "message": message(10, "private", 3),
        }
        await dp.feed_update(bot, Update.model_validate({"update_id": 4, "callback_query": callback}))
        assert (tmp_path / "logs" / "saved_tasks.csv").is_file()

    asyncio.run(run())


def test_inbox_and_synthetic_evaluation(tmp_path):
    settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10"}, {})
    directory = tmp_path / "recordings"
    directory.mkdir()
    filename = "meeting_20261127_100000_abcd0001.ogg"
    (directory / filename).write_bytes(b"OggS")
    ready = enqueue(settings, Job(filename=filename, user_id=10))
    assert Job.model_validate_json(ready.read_bytes()).source(settings) == directory / filename
    with pytest.raises(UserError):
        enqueue(settings, Job(filename="../секрет.ogg", user_id=10))
    cases = [Case.model_validate(item) for item in json.loads(
        (ROOT / "eval" / "dataset.json").read_text(encoding="utf-8")
    )]
    assert len(cases) == 15 and sum(case.challenge for case in cases) == 5
    case = next(case for case in cases if case.id == "11")
    task = TASK.model_copy(update={"task": "Подготовить список возвратов", "deadline": "пятница",
                                  "quote": "Тимур, подготовь отдельный список возвратов по вечерним заказам."})
    report = MeetingReport(summary=[], decisions=[], tasks=[task], open_questions=[], risks=[])
    assert score(case, report).extracted == 1
    assert score(case, report).hallucinated == 1
    assert "Реальные цифры появятся" in markdown()
