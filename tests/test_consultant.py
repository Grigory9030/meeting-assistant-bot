import asyncio
from datetime import datetime, timezone
import json
from unittest.mock import AsyncMock, MagicMock

from aiogram import Bot, Dispatcher
from aiogram.types import Message, Update

from src.bot import MeetingBot
from src.config import Model, Project, ROOT, Settings
from src.consultant import Consultant, GENERAL_SOURCE, NO_DATA, cited_indexes, task_scopes
from src.google_sync import GoogleWorkspace
from src.llm import AgentTurn, LLM, ToolCall
from src.rag import Fragment, Retriever, SyncResult
from src.schemas import ConsultantReply, MeetingReport
from src.state import State
from src.telemetry import Telemetry
from src.web import WebItem


PROJECT = Project(title="Учебный проект", knowledge_dir="demo_data")
MODEL = Model("https://example.test/v1", "учебная-модель", "тест")


def make_consultant(tmp_path, *, trace_content=False):
    folder = tmp_path / "prompts"
    folder.mkdir()
    (folder / "consultant_v1.txt").write_bytes((ROOT / "prompts" / "consultant_v1.txt").read_bytes())
    settings = Settings(tmp_path, {"LANGFUSE_CONSULTANT_CONTENT": str(trace_content)}, {"demo": PROJECT})
    telemetry = Telemetry(settings)
    retriever = Retriever(settings, GoogleWorkspace(settings), telemetry)
    client = AsyncMock()
    client.complete.return_value = '{"answer":"Отгрузка по вторникам.","source_ids":[1]}'

    async def agent_turn(messages, model, version, *, tools, required, step):
        payload = json.loads(messages[1]["content"])
        if step == 1 and tools:
            calls = []
            for index, definition in enumerate(tools):
                name = definition["function"]["name"]
                if name == "fetch_webpage" and not payload["ссылки"]:
                    continue
                if name == "search_web" and not payload["внешний вопрос"]:
                    continue
                args = {"url": payload["ссылки"][0]} if name == "fetch_webpage" else {"query": payload["вопрос"]}
                calls.append(ToolCall(str(index), name, json.dumps(args)))
            return AgentTurn(calls=tuple(calls))
        payload["фрагменты"] = [
            item for msg in messages if msg["role"] == "tool"
            for item in json.loads(msg["content"]).get("фрагменты", [])
        ]
        if not payload["фрагменты"] and payload["маршрут"] == "RAG":
            return AgentTurn(json.dumps({"answer": NO_DATA}))
        return AgentTurn(await client.complete(messages[0]["content"], payload, model, version, "Итог"))

    client.agent_turn.side_effect = agent_turn
    return Consultant(settings, retriever, client, telemetry), client, telemetry


def test_memory_is_bounded_per_user_and_project_and_clear_resets_only_one(tmp_path):
    consultant, client, telemetry = make_consultant(tmp_path)
    knowledge = tmp_path / "demo_data"
    knowledge.mkdir()
    (knowledge / "график.txt").write_text("График отгрузки по вторникам.", encoding="utf-8")

    async def run():
        for index in range(7):
            answer = await consultant.answer(10, "demo", PROJECT, MODEL, f"График отгрузки: вопрос {index}?")
            assert answer.endswith("Источники\n- график.txt")
        history = client.complete.await_args.args[1]["история"]
        assert len(history) == 10
        assert history[0]["текст"] == "График отгрузки: вопрос 1?"
        await consultant.answer(20, "demo", PROJECT, MODEL, "График отгрузки для другого пользователя?")
        assert client.complete.await_args.args[1]["история"] == []
        await consultant.answer(10, "other", PROJECT, MODEL, "Что с графиком другого проекта?")
        assert client.complete.await_args.args[1]["история"] == []
        consultant.clear(10, "demo")
        await consultant.answer(10, "demo", PROJECT, MODEL, "График после очистки?")
        assert client.complete.await_args.args[1]["история"] == []
        assert len(consultant.histories[(20, "demo")]) == len(consultant.histories[(10, "other")]) == 2

    asyncio.run(run())
    log = telemetry.path.read_text(encoding="utf-8")
    assert "История диалога" in log and "источники" in log
    assert "График после очистки?" not in log and "Отгрузка по вторникам." not in log


def test_archive_sources_are_private_and_unknown_citations_are_rejected(tmp_path):
    consultant, client, _ = make_consultant(tmp_path)
    date = datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
    consultant.archive.save("demo", 10, date, "На созвоне согласовали график отгрузки по вторникам.")
    assert consultant.archive.documents("demo", 20) == []
    assert consultant.archive.documents("other", 10) == []

    async def run():
        result = await consultant.answer(10, "demo", PROJECT, MODEL, "Какой график отгрузки согласовали?")
        assert "Созвон 2026-11-27" in result
        client.complete.return_value = '{"answer":"Неподтвержденный ответ","source_ids":[99]}'
        assert await consultant.answer(10, "demo", PROJECT, MODEL, "Какой график?") == NO_DATA
        assert await consultant.answer(20, "demo", PROJECT, MODEL, "Какой график?") == NO_DATA

    asyncio.run(run())
    assert client.complete.await_count == 2


def test_task_overview_passes_one_actionable_chunk_from_each_status_file(tmp_path):
    consultant, client, _ = make_consultant(tmp_path)
    docs = [
        ("Archive.txt", "Что у нас не закрыто? Какие у нас задачи? Вопросы из старого опросника."),
        ("01_Support_Status.md", "Список участников.\n\n" + "Предыстория. " * 90
         + "\n\nВ работе проверка возвратов."),
        ("02_Release_Status.md", "Следующий шаг - подготовить релиз."),
        ("Guide.md", "Правила работы с заявками."),
    ]
    consultant.retriever.documents = AsyncMock(return_value=docs)
    client.complete.return_value = '{"answer":"Проверить возвраты и подготовить релиз.","source_ids":[1,2]}'

    async def run():
        for question in ("Какие у нас задачи?", "Давай пройдемся по задачам. Что у нас не закрыто?"):
            response = await consultant.answer(10, "demo", PROJECT, MODEL, question)
            selected = client.complete.await_args.args[1]["фрагменты"][:2]
            assert {f["файл"] for f in selected} == {"01_Support_Status.md", "02_Release_Status.md"}
            assert any("проверка возвратов" in f["фрагмент"] for f in selected)
            assert response.endswith("\n- " + "\n- ".join(f["файл"] for f in selected))
        unrelated = await consultant.answer(20, "demo", PROJECT, MODEL, "✈️")
        assert unrelated == NO_DATA

    asyncio.run(run())
    assert client.complete.await_count == 2


def test_scoped_task_search_covers_both_topics(tmp_path):
    question = "Какие у нас сейчас открытые задачи по Atlas и по подготовке обучения?"
    scopes = task_scopes(question)
    assert scopes == ("atlas", "подготовке обучения")
    assert task_scopes("Что у нас сейчас не закрыто?") == ()
    assert task_scopes("Почему не обновился отчет Atlas?") is None
    settings = Settings(tmp_path, {}, {})
    retriever = Retriever(settings, GoogleWorkspace(settings), Telemetry(settings))
    docs = [
        ("Archive.txt", question),
        ("02_Atlas_Status", "Рабочий статус Atlas. В работе - проверить отчет для заказчика."),
        ("03_Training_Status", "Статус подготовки обучения. Следующий шаг - заполнить учебный план."),
        ("Playbook.md", "Проверить шаблоны открытых задач."),
    ]
    hits = asyncio.run(retriever.search(question, docs, task_scopes=scopes))
    assert [hit.source for hit in hits[:2]] == ["02_Atlas_Status", "03_Training_Status"]


def test_citations_keep_valid_ids_and_recover_only_unambiguous_verbatim_quotes():
    fragments = [
        Fragment("Atlas_Status", "Перед запуском\nпроверить отчет для заказчика."),
        Fragment("Training_Status", "Заполнить учебный план с расписанием."),
        Fragment("Training_Guide", "Заполнить учебный план с расписанием. Дополнительно проверить ссылки."),
    ]
    reply = ConsultantReply(
        answer="Проверить отчет и расписание.", source_ids=[0, 3, 99],
        source_quotes=["Перед запуском проверить отчет для заказчика.", "Заполнить учебный план с расписанием."],
    )
    assert cited_indexes(reply, fragments) == [2, 0]
    assert cited_indexes(ConsultantReply(answer="Проверить отчет", source_ids=[99]), fragments) == []


def test_clear_during_request_drops_late_answer_and_flushes_trace(tmp_path):
    consultant, client, telemetry = make_consultant(tmp_path, trace_content=True)
    telemetry.cloud = MagicMock()
    consultant.retriever.search = AsyncMock(return_value=[Fragment("регламент.md", "Локальный регламент")])

    async def run():
        ready, finish = asyncio.Event(), asyncio.Event()

        async def delayed(*_args, **_kwargs):
            ready.set()
            await finish.wait()
            return '{"answer":"Ответ из регламента","source_ids":[1]}'

        client.complete.side_effect = delayed
        work = asyncio.create_task(consultant.answer(10, "demo", PROJECT, MODEL, "Вопрос об архиве"))
        await ready.wait()
        consultant.clear(10, "demo")
        finish.set()
        assert await work is None

    asyncio.run(run())
    assert (10, "demo") not in consultant.histories
    telemetry.cloud.flush.assert_called_once()
    root = telemetry.cloud.start_as_current_observation.call_args_list[0].kwargs
    assert root["input"] == {"история": [], "вопрос": "Вопрос об архиве"}
    assert "Вопрос об архиве" not in telemetry.path.read_text(encoding="utf-8")


def test_consultant_uses_its_schema_and_generates_a_trace(tmp_path, monkeypatch):
    from types import SimpleNamespace

    consultant, _, telemetry = make_consultant(tmp_path)
    telemetry.cloud = MagicMock()
    context = MagicMock()
    api = context.__aenter__.return_value
    def response(content, calls):
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4, total_tokens=16),
            choices=[SimpleNamespace(finish_reason="tool_calls" if calls else "stop",
                                     message=SimpleNamespace(content=content, tool_calls=calls))],
        )

    call = SimpleNamespace(id="search", type="function",
                           function=SimpleNamespace(name="search_knowledge_base",
                                                    arguments='{"query":"Когда проверка?"}'))
    api.chat.completions.create = AsyncMock(side_effect=[
        response(None, [call]), response('{"answer":"Задачу проверяют во вторник.","source_ids":[1]}', []),
    ])
    monkeypatch.setattr("src.llm.AsyncOpenAI", MagicMock(return_value=context))
    consultant.client = LLM(telemetry)
    consultant.retriever.search = AsyncMock(return_value=[Fragment("регламент.md", "Проверка во вторник")])
    answer = asyncio.run(consultant.answer(10, "demo", PROJECT, MODEL, "Когда проверка?"))

    assert answer.endswith("Источники\n- регламент.md")
    system_prompt = api.chat.completions.create.await_args.kwargs["messages"][0]["content"]
    assert "ConsultantReply" in system_prompt and "MeetingReport" not in system_prompt
    observations = [call.kwargs for call in telemetry.cloud.start_as_current_observation.call_args_list]
    generation = next(item for item in observations if item["name"] == "Шаг агента")
    assert generation["model"] == MODEL.name and generation["version"].startswith("consultant_v1@")
    assert generation["as_type"] == "generation"
    telemetry.cloud.flush.assert_called_once()


def test_telegram_mode_clear_voice_sync_and_status_use_normal_handlers(tmp_path):
    settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10", "DEEPSEEK_API_KEY": "тест"}, {"demo": PROJECT})
    runtime = MagicMock()
    runtime.settings = settings
    runtime.telemetry = Telemetry(settings)
    runtime.google = GoogleWorkspace(settings)
    runtime.consultant.answer = AsyncMock(return_value="Ответ из регламента.")
    runtime.retriever.sync_drive = AsyncMock(return_value=SyncResult(1, [("фото.png", "формат не поддерживается")]))
    synced = datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
    runtime.retriever.drive_status = AsyncMock(return_value=(1, synced))
    runtime.retriever.drive_last_checked = AsyncMock(return_value=None)
    runtime.stt.transcribe = AsyncMock(return_value="Какой срок?")
    runtime.pipeline.analyze = AsyncMock(return_value=MeetingReport(
        summary=["Разобрали сроки."], decisions=[], tasks=[], open_questions=[], risks=[],
    ))
    app = MeetingBot(runtime)
    dispatcher = Dispatcher()
    dispatcher.include_router(app.router())

    def message(index, **payload):
        return {"message_id": index, "date": 1700000000, "chat": {"id": 10, "type": "private"},
                "from": {"id": 10, "is_bot": False, "first_name": "Тест"}, **payload}

    async def run():
        async with Bot("123456:TEST") as bot:
            send = AsyncMock(return_value=True)
            old_session = bot.session
            bot.session = send
            send.close = AsyncMock()

            async def download(media, destination, timeout):
                assert media.file_id == "voice-file"
                destination.write_bytes(b"data")

            bot.download = AsyncMock(side_effect=download)

            async def update(index, **payload):
                await dispatcher.feed_update(bot, Update.model_validate({"update_id": index, **payload}))

            try:
                assert State(app.state.path).mode(10) == "auto"
                await update(1, message=message(1, text="00:01 Разобрали встречу"))
                runtime.pipeline.analyze.assert_awaited_once()
                assert [item for item in app.archive.documents("demo", 10) if item[1] == "00:01 Разобрали встречу"]
                await update(2, message=message(2, text="/mode"))
                markup = next(call.args[1].reply_markup for call in send.await_args_list
                              if getattr(call.args[1], "reply_markup", None))
                assert [row[0].text for row in markup.inline_keyboard] == ["Авто", "Разбор встреч", "Консультант"]
                await update(3, callback_query={
                    "id": "mode-select", "chat_instance": "chat", "from": message(2)["from"],
                    "message": message(2, text="Текущий режим"), "data": markup.inline_keyboard[2][0].callback_data,
                })
                assert State(app.state.path).mode(10) == "consultant"
                link = "https://drive.google.com/file/d/abcdef123456/view"
                await update(4, message=message(4, text=link))
                assert runtime.consultant.answer.await_args.args[-1] == link
                runtime.drive.download.assert_not_called()
                await update(5, message=message(5, voice={
                    "file_id": "voice-file", "file_unique_id": "unique-voice", "duration": 3, "file_size": 4,
                }))
                runtime.stt.transcribe.assert_awaited_once()
                assert runtime.consultant.answer.await_args.args[-1] == "Какой срок?"
                await update(6, message=message(6, text="/clear"))
                runtime.consultant.clear.assert_called_once_with(10, "demo")
                await update(7, message=message(7, text="/sync"))
                assert runtime.retriever.sync_drive.await_args.args == ("demo", PROJECT)
                assert callable(runtime.retriever.sync_drive.await_args.kwargs["on_progress"])
                await update(8, message=message(8, text="/status"))
                messages = " ".join(getattr(call.args[1], "text", "") or "" for call in send.await_args_list)
                assert "Режим: Консультант" in messages and "27.11.2026 15:00" in messages
                assert "фото.png: формат не поддерживается" in messages and "файлов в индексе - 1" in messages
                await update(9, callback_query={
                    "id": "meeting-select", "chat_instance": "chat", "from": message(2)["from"],
                    "message": message(2, text="Текущий режим"), "data": markup.inline_keyboard[1][0].callback_data,
                })
                await update(10, message=message(10, text="Еще одна встреча"))
                assert runtime.pipeline.analyze.await_count == 2
            finally:
                await old_session.close()

    asyncio.run(run())


def test_public_routes_leave_private_documents_and_history_out_of_web_search(tmp_path):
    consultant, client, telemetry = make_consultant(tmp_path)
    consultant.retriever.documents = AsyncMock(return_value=[("план.md", "Срок проверки - пятница")])
    consultant.web.search = AsyncMock(return_value=[
        WebItem("https://example.org/release", "Релиз", "Вышла версия 2.0."),
    ])
    consultant.web.read = AsyncMock(return_value=WebItem("https://example.org/guide", "Инструкция", "Текст инструкции."))

    async def run():
        client.complete.return_value = '{"answer":"Срок - пятница.","source_ids":[1]}'
        reply = await consultant.answer(10, "demo", PROJECT, MODEL, "Какой у нас срок проверки?")
        assert reply.endswith("- план.md")
        consultant.web.search.assert_not_awaited()

        client.complete.return_value = '{"answer":"JOIN объединяет строки по условию."}'
        reply = await consultant.answer(10, "demo", PROJECT, MODEL, "Объясни SQL JOIN")
        assert reply.endswith(GENERAL_SOURCE)
        payload = client.complete.await_args.args[1]
        assert payload["фрагменты"] == payload["история"] == []
        consultant.retriever.documents.assert_awaited_once()

        client.complete.return_value = '{"answer":"Вышла версия 2.0.","source_ids":[1]}'
        reply = await consultant.answer(10, "demo", PROJECT, MODEL, "Расскажи новости о Python")
        assert reply.endswith("- https://example.org/release")
        assert client.complete.await_args.args[1]["история"] == []
        consultant.retriever.documents.assert_awaited_once()

        client.complete.return_value = '{"answer":"На странице инструкция.","source_ids":[1]}'
        reply = await consultant.answer(10, "demo", PROJECT, MODEL, "Прочитай https://example.org/guide")
        assert reply.endswith("- https://example.org/guide")
        consultant.web.read.assert_awaited_once_with("https://example.org/guide")

        client.complete.return_value = (
            '{"project":{"answer":"Секретный выдуманный срок.","source_ids":[2]},'
            '"web":{"answer":"Вышла версия 2.0.","source_ids":[2]}}'
        )
        reply = await consultant.answer(
            10, "demo", PROJECT, MODEL, "Какой у нас срок проверки и найди новости о Python",
        )
        consultant.web.search.assert_awaited_with("найди новости о Python")
        assert NO_DATA in reply and "выдуманный" not in reply
        assert "Источники - База проекта" in reply and "Источники - Интернет" in reply
        assert reply.endswith("- https://example.org/release")

    asyncio.run(run())
    text = telemetry.path.read_text(encoding="utf-8")
    assert all(f'"маршрут": "{route}"' in text for route in ("RAG", "web", "general", "RAG+web"))


def test_telegram_sync_shows_progress_and_status_remains_available(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10", "DEEPSEEK_API_KEY": "тест"}, {"demo": PROJECT})
    runtime = MagicMock()
    runtime.settings = settings
    runtime.telemetry = Telemetry(settings)
    runtime.google = GoogleWorkspace(settings)
    runtime.retriever.drive_status = AsyncMock(return_value=(329, None))
    runtime.retriever.drive_last_checked = AsyncMock(return_value=None)
    app = MeetingBot(runtime)
    update = Message.model_validate({"message_id": 1, "date": 1700000000, "chat": {"id": 10, "type": "private"}})
    message = MagicMock()
    message.from_user.id = 10
    message.answer = AsyncMock(return_value=update)
    message.answer_document = AsyncMock()
    status = MagicMock()
    status.from_user.id = 10
    status.answer = AsyncMock()
    monkeypatch.setattr("src.bot.SYNC_PROGRESS_INTERVAL", 0.01)

    async def run():
        shown, finish = asyncio.Event(), asyncio.Event()

        async def edit(text):
            if "Файл 7/320" in text:
                shown.set()

        async def sync(_project, _config, *, on_progress):
            on_progress("Файл 7/320 - отчет.pdf. Загрузка из Google Drive.")
            await finish.wait()
            return SyncResult(329, [(f"Файл без текстового источника {i}.jpg", "формат не поддерживается")
                                    for i in range(771)])

        edit_call = AsyncMock(side_effect=edit)
        monkeypatch.setattr(Message, "edit_text", edit_call)
        runtime.retriever.sync_drive = AsyncMock(side_effect=sync)
        job = asyncio.create_task(app.sync_drive(message))
        try:
            await asyncio.wait_for(shown.wait(), 1)
            message.answer.assert_awaited_once_with("Начинаю синхронизацию Google Drive.")
            await asyncio.wait_for(app.status(status), 1)
            assert "файлов в индексе - 329" in status.answer.await_args.args[0]
            assert not job.done()
        finally:
            finish.set()
            await job
        assert "Пропущено: 771" in edit_call.await_args.args[0]
        result = message.answer_document.await_args.args[0]
        assert result.filename == "sync-report.txt"
        assert "Файл без текстового источника 770.jpg" in result.data.decode()

    asyncio.run(run())
