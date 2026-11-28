from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import json
import re

from pydantic import BaseModel, Field, ValidationError

from .config import Model
from .llm import LLM, NativeToolsUnavailable, ToolCall
from .schemas import Line, StrictModel
from .telemetry import Telemetry


MAX_AGENT_STEPS = 4
MAX_TOOLS_PER_STEP = 2


class QueryArgs(StrictModel):
    query: Line


class PageArgs(StrictModel):
    url: str = Field(min_length=1, max_length=2048)


class TaskDraft(StrictModel):
    title: str = Field(min_length=1, max_length=350)
    owner: str | None = Field(default=None, max_length=100)
    deadline: str | None = Field(default=None, max_length=100)
    details: str | None = Field(default=None, max_length=450)


TASK_REQUEST = re.compile(
    r"^\s*(?:(?:пожалуйста|можешь|можно)[\s,]+){0,2}"
    r"(?:запиши|записать|создай|создать|добавь|добавить|зафиксируй|зафиксировать|поставь|поставить)"
    r"(?:[\s,]+(?:мне|пожалуйста|еще|ещё|одну|[а-яё-]{1,30}ую)){0,4}[\s,]+задач[уи]\b",
    re.IGNORECASE,
)


TOOL_SPECS = {
    "search_knowledge_base": (QueryArgs, "Найти подтверждения в базе активного проекта."),
    "search_web": (QueryArgs, "Найти публичные источники по внешней части вопроса."),
    "fetch_webpage": (PageArgs, "Прочитать публичную страницу по ссылке пользователя или из веб-поиска."),
    "propose_task": (TaskDraft, "Подготовить черновик задачи по явной просьбе пользователя. Записи не происходит."),
}
ROUTE_TOOLS = {
    "RAG": ("search_knowledge_base",),
    "web": ("search_web", "fetch_webpage"),
    "RAG+web": ("search_knowledge_base", "search_web", "fetch_webpage"),
    "general": (),
    "task": ("propose_task",),
}


def json_content(content: str) -> str:
    content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.IGNORECASE | re.DOTALL)
    content = content.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.IGNORECASE | re.DOTALL)
    return match[1] if match else content


class JSONToolCall(StrictModel):
    name: str
    arguments: dict


class JSONDecision(StrictModel):
    calls: list[JSONToolCall] = Field(default_factory=list, max_length=MAX_TOOLS_PER_STEP)
    answer: dict | None = None


def matches_schema(raw: str, schema: type[BaseModel]) -> bool:
    try:
        schema.model_validate_json(raw)
    except ValidationError:
        return False
    return True


@dataclass
class AgentResult:
    content: str = ""
    steps: int = 0
    tools: list[str] = field(default_factory=list)
    protocol: str = "tools"
    limited: bool = False


class AgentLoop:
    def __init__(self, client: LLM, telemetry: Telemetry):
        self.client = client
        self.telemetry = telemetry

    async def run(
        self, prompt: str, payload: dict, model: Model, version: str, schema: type[BaseModel],
        execute: Callable[[str, BaseModel], Awaitable[dict]],
    ) -> AgentResult:
        result = AgentResult()
        allowed = ROUTE_TOOLS[payload["маршрут"]]
        definitions = [
            {"type": "function", "function": {"name": name, "description": TOOL_SPECS[name][1],
                                             "parameters": TOOL_SPECS[name][0].model_json_schema()}}
            for name in allowed
        ]
        system = prompt + "\n\nСхема итогового JSON:\n" + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        observations: list[dict] = []
        executed: dict[tuple[str, str], dict] = {}
        finish = not allowed
        for step in range(1, MAX_AGENT_STEPS + 1):
            result.steps = step
            if finish or (step == MAX_AGENT_STEPS and payload["маршрут"] != "task"):
                context = [fragment for item in observations for fragment in item["результат"].get("фрагменты", [])
                           if "фрагмент" in fragment]
                final = await self.client.complete(
                    prompt + "\nИнструменты уже отработали. Верни только итоговый JSON по схеме.",
                    {**payload, "фрагменты": context}, model, version, "Итог агента",
                    schema=schema, max_tokens=2400,
                )
                final = json_content(final)
                if matches_schema(final, schema):
                    result.content = final
                    return result
                finish = True
                continue
            if result.protocol == "tools":
                try:
                    turn = await self.client.agent_turn(
                        messages, model, version, tools=definitions,
                        required=not observations, step=step,
                    )
                except NativeToolsUnavailable:
                    result.protocol = "json"
                    continue
                calls, final = turn.calls[:4], json_content(turn.content)
                if calls:
                    messages.append({"role": "assistant", "content": None, "tool_calls": [
                        {"id": call.id, "type": "function",
                         "function": {"name": call.name, "arguments": call.arguments}} for call in calls
                    ]})
            else:
                raw = await self.client.complete(
                    system + "\nДля вызова верни calls с полями name и arguments. Для итога верни answer.",
                    {**payload, "инструменты": definitions, "результаты": observations}, model, version,
                    "Шаг агента JSON", schema=JSONDecision, max_tokens=2400,
                )
                try:
                    choice = JSONDecision.model_validate_json(json_content(raw))
                except ValidationError:
                    continue
                calls = tuple(ToolCall(str(i), item.name, json.dumps(item.arguments, ensure_ascii=False))
                              for i, item in enumerate(choice.calls))
                final = json.dumps(choice.answer, ensure_ascii=False) if choice.answer is not None else ""
            if not calls:
                if final and observations:
                    if matches_schema(final, schema):
                        result.content = final
                        return result
                    finish = True
                continue
            for i, call in enumerate(calls):
                data = {"ошибка": "Вызов недоступен в этом режиме или превышен лимит инструментов за шаг."}
                if i < MAX_TOOLS_PER_STEP and call.name in allowed and len(call.arguments) <= 6000:
                    try:
                        args = TOOL_SPECS[call.name][0].model_validate_json(call.arguments)
                    except ValidationError:
                        data = {"ошибка": "Аргументы не соответствуют схеме инструмента."}
                    else:
                        key = (call.name, args.model_dump_json())
                        if key not in executed:
                            with self.telemetry.span("Инструмент агента", инструмент=call.name, шаг=step) as event:
                                executed[key] = await execute(call.name, args)
                                result.tools.append(call.name)
                                event["успех"] = "ошибка" not in executed[key]
                        data = executed[key]
                observations.append({"инструмент": call.name, "результат": data})
                if result.protocol == "tools":
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(data, ensure_ascii=False)})
                if call.name == "propose_task" and data.get("черновик"):
                    return result
                if data.get("фрагменты") and (
                    payload["маршрут"] == "RAG" or
                    (payload["маршрут"] == "web" and call.name == "fetch_webpage")
                ):
                    finish = True
        result.limited = True
        return result
