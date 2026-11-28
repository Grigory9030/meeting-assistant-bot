import asyncio
from datetime import datetime, timezone
import json
from unittest.mock import AsyncMock, MagicMock

from aiogram import Bot, Dispatcher
from aiogram.types import Update
import pytest

from src.agent import MAX_AGENT_STEPS, TASK_REQUEST, AgentLoop
from src.bot import MeetingBot
from src.config import Model, Project, ROOT, Settings
from src.consultant import Consultant
from src.llm import AgentTurn, NativeToolsUnavailable, ToolCall
from src.rag import Retriever
from src.schemas import ConsultantReply
from src.telemetry import Telemetry


MODEL = Model("https://example.test/v1", "тестовая-модель", "test-key")


def test_agent_can_search_then_read_a_source(tmp_path):
    client = AsyncMock()
    client.agent_turn.side_effect = [
        AgentTurn(calls=(ToolCall("1", "search_web", '{"query":"Релиз SDK"}'),)),
        AgentTurn(calls=(ToolCall("2", "fetch_webpage", '{"url":"https://example.org/release"}'),)),
    ]
    client.complete.return_value = '{"answer":"Версия 2.","source_ids":[1]}'
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    execute = AsyncMock(return_value={"фрагменты": [{"id": 1, "url": "https://example.org/release"}]})
    result = asyncio.run(AgentLoop(client, telemetry).run(
        "Промпт", {"маршрут": "web"}, MODEL, "test", ConsultantReply, execute,
    ))
    assert result.steps == 3 and result.tools == ["search_web", "fetch_webpage"]
    assert ConsultantReply.model_validate_json(result.content).source_ids == [1]
    assert [msg["tool_call_id"] for msg in client.agent_turn.await_args.args[0] if msg["role"] == "tool"] == ["1", "2"]


def test_agent_falls_back_to_json_inside_budget(tmp_path):
    client = AsyncMock()
    client.agent_turn.side_effect = NativeToolsUnavailable
    client.complete.side_effect = [
        '{"calls":[{"name":"search_knowledge_base","arguments":{"query":"Регламент"}}]}',
        '{"answer":"Есть инструкция.","source_ids":[1]}',
    ]
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    execute = AsyncMock(return_value={"фрагменты": [{"id": 1, "фрагмент": "Инструкция"}]})
    result = asyncio.run(AgentLoop(client, telemetry).run(
        "Промпт", {"маршрут": "RAG"}, MODEL, "test", ConsultantReply, execute,
    ))
    assert result.protocol == "json" and result.steps == 3
    assert result.tools == ["search_knowledge_base"]
    assert ConsultantReply.model_validate_json(result.content).answer == "Есть инструкция."
    assert client.complete.await_args.args[1]["фрагменты"][0]["id"] == 1


def test_agent_repairs_plain_text_final_with_one_structured_request(tmp_path):
    client = AsyncMock()
    client.agent_turn.side_effect = [
        AgentTurn(calls=(ToolCall("1", "search_web", '{"query":"Релиз SDK"}'),)),
        AgentTurn("Версия 2. Источник: https://example.org/release"),
    ]
    client.complete.return_value = '{"answer":"Версия 2.","source_ids":[1]}'
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    execute = AsyncMock(return_value={"фрагменты": [{"id": 1, "фрагмент": "Версия 2"}]})
    result = asyncio.run(AgentLoop(client, telemetry).run(
        "Промпт", {"маршрут": "web"}, MODEL, "test", ConsultantReply, execute,
    ))
    assert result.steps == 3 and result.tools == ["search_web"]
    assert ConsultantReply.model_validate_json(result.content).source_ids == [1]
    client.complete.assert_awaited_once()


def test_agent_limits_steps_and_repeated_tool_calls(tmp_path):
    client = AsyncMock()
    client.agent_turn.return_value = AgentTurn(calls=(
        ToolCall("1", "search_web", '{"query":"Релиз SDK"}'),
        ToolCall("2", "propose_task", '{"title":"Записать без спроса"}'),
    ))
    client.complete.return_value = ""
    telemetry = Telemetry(Settings(tmp_path, {}, {}))
    execute = AsyncMock(return_value={"фрагменты": []})
    result = asyncio.run(AgentLoop(client, telemetry).run(
        "Промпт", {"маршрут": "web"}, MODEL, "test", ConsultantReply, execute,
    ))
    assert result.limited and result.steps == MAX_AGENT_STEPS
    assert client.agent_turn.await_count + client.complete.await_count == MAX_AGENT_STEPS
    client.complete.assert_awaited_once()
    execute.assert_awaited_once()
    assert execute.await_args.args[0] == "search_web"


def test_task_intent_recognizes_spoken_variants_and_ignores_mentions():
    for phrase in (
        "Запиши задачу.",
        "Добавь новую тестовую задачу.",
        "Можешь, пожалуйста, создать мне задачу?",
    ):
        assert TASK_REQUEST.match(phrase)
    for phrase in ("Запиши ссылку на задачу.", "Запиши что он отменил задачу.", 'Что значит "создай задачу"?'):
        assert not TASK_REQUEST.match(phrase)


@pytest.mark.parametrize(("action", "voice"), [("save", False), ("cancel", False), ("cancel", True)])
def test_agent_task_only_saves_after_confirmation(tmp_path, action, voice):
    project = Project(title="Учебный проект", knowledge_dir="demo_data")
    settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10", "DEEPSEEK_API_KEY": "test-key"}, {"demo": project})
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "consultant_v1.txt").write_bytes((ROOT / "prompts" / "consultant_v1.txt").read_bytes())
    runtime = MagicMock()
    runtime.settings = settings
    runtime.telemetry = Telemetry(settings)
    runtime.google.has_sheet.return_value = False
    runtime.google.save = AsyncMock(return_value="CSV")
    retriever = Retriever(settings, runtime.google, runtime.telemetry)
    retriever.documents = AsyncMock(return_value=[])
    client = AsyncMock()
    owner = "Испытанов Примеров" if voice else "Ирина"
    client.agent_turn.return_value = AgentTurn(calls=(
        ToolCall("draft", "propose_task", json.dumps({
            "title": "Сверить чеклист", "owner": owner, "deadline": None if voice else "до пятницы",
        })),
    ))
    runtime.consultant = Consultant(settings, retriever, client, runtime.telemetry)
    app = MeetingBot(runtime)
    dp = Dispatcher()
    dp.include_router(app.router())
    sender = {"id": 10, "is_bot": False, "first_name": "Тест"}
    message = {"message_id": 1, "date": datetime(2026, 11, 27, tzinfo=timezone.utc),
               "chat": {"id": 10, "type": "private"}, "from": sender}
    if voice:
        message["voice"] = {"file_id": "voice", "file_unique_id": "sample", "duration": 9}
        runtime.stt.transcribe = AsyncMock(
            return_value=f'Запиши тестовую задачу "Сверить чеклист". Исполнитель {owner}.',
        )
    else:
        message["text"] = "Запиши задачу: сверить чеклист до пятницы, ответственный Ирина"

    async def run():
        async with Bot("123456:TEST") as bot:
            session = bot.session
            send = AsyncMock(return_value=True)
            send.close = AsyncMock()
            bot.session = send
            await session.close()
            if voice:
                async def download(_media, destination, timeout):
                    destination.write_bytes(b"audio")
                bot.download = AsyncMock(side_effect=download)
            await dp.feed_update(bot, Update.model_validate({"update_id": 1, "message": message}))
            card = next(call.args[1] for call in send.await_args_list
                        if getattr(call.args[1], "reply_markup", None))
            assert "Сверить чеклист" in card.text and owner in card.text
            assert ("не указан" if voice else "до пятницы") in card.text
            if voice:
                runtime.stt.transcribe.assert_awaited_once()
            tools = client.agent_turn.await_args.kwargs["tools"]
            assert [item["function"]["name"] for item in tools] == ["propose_task"]
            retriever.documents.assert_not_awaited()
            buttons = card.reply_markup.inline_keyboard
            assert [row[0].text for row in buttons] == ["Подтвердить запись", "Отмена"]
            runtime.google.save.assert_not_awaited()
            data = buttons[0 if action == "save" else 1][0].callback_data
            for index in (2, 3):
                await dp.feed_update(bot, Update.model_validate({
                    "update_id": index, "callback_query": {
                        "id": str(index), "chat_instance": "chat", "data": data, "from": sender, "message": message,
                    },
                }))
            if action == "save":
                runtime.google.save.assert_awaited_once()
                task, = runtime.google.save.await_args.args[2]
                assert task.owner == "Ирина" and task.deadline == "до пятницы"
            else:
                runtime.google.save.assert_not_awaited()

    asyncio.run(run())
