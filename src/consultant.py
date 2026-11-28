import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import re

from pydantic import ValidationError

from .agent import AgentLoop, PageArgs, QueryArgs, TASK_REQUEST, TaskDraft
from .config import Model, Project, Settings, UserError
from .llm import LLM
from .private_store import MeetingArchive
from .rag import Fragment, Retriever, chunk_text, tfidf_scores
from .render import editorial
from .routing import ConsultRoute, classify_question
from .schemas import ConsultantReply, MixedConsultantReply
from .telemetry import Telemetry
from .web import WebSearch


NO_DATA = "В базе знаний активного проекта нет данных для ответа."
NO_WEB_DATA = "В интернете не удалось найти подтверждение для ответа. Попробуйте уточнить запрос или прислать другую ссылку."
GENERAL_SOURCE = "Общие знания модели (данных в базе проекта нет)"
HISTORY_LIMIT = 10
QUESTION_LIMIT = 12000
TASK_OVERVIEW = re.compile(
    r"(?:какие (?:(?:у нас|сейчас) )*(?:(?:открытые|текущие|незакрытые) )?задачи(?: у нас)?"
    r"|что (?:(?:у нас|сейчас|еще) )*(?:не закрыто|в работе|открыто|осталось сделать)(?: у нас)?"
    r"|(?:(?:покажи|перечисли|назови|дай) (?:мне )?)?(?:список )?(?:открытые|открытых|текущие|текущих|"
    r"незакрытые|незакрытых) задач[аи]?)(?: по (?P<scopes>.+))?"
)


def task_scopes(question: str) -> tuple[str, ...] | None:
    sentences = re.split(r"[.!?\n]+", question.casefold().replace("ё", "е"))
    for sentence in sentences:
        match = TASK_OVERVIEW.fullmatch(" ".join(sentence.split()))
        if match:
            scopes = match["scopes"]
            return tuple(re.split(r"\s+и\s+по\s+", scopes)) if scopes else ()
    return None


def cited_indexes(reply: ConsultantReply, fragments: list[Fragment]) -> list[int]:
    indexes = [source_id - 1 for source_id in reply.source_ids if 1 <= source_id <= len(fragments)]
    if reply.source_quotes:
        texts = [" ".join(editorial(fragment.text).split()).casefold() for fragment in fragments]
        for quote in reply.source_quotes:
            needle = " ".join(editorial(quote).split()).casefold()
            if len(needle) < 20:
                continue
            matches = [i for i, text in enumerate(texts) if needle in text]
            if len({fragments[i].source for i in matches}) == 1:
                indexes.append(matches[0])
    return list(dict.fromkeys(indexes))


def grounded_part(
    reply: ConsultantReply | None, fragments: list[Fragment], allowed: Collection[int],
) -> tuple[str, list[str]]:
    if reply is None:
        return "", []
    candidate = reply.answer.strip()
    if candidate in {"", NO_DATA, NO_WEB_DATA}:
        return "", []
    sources = list(dict.fromkeys(fragments[i].source for i in cited_indexes(reply, fragments) if i in allowed))
    return (editorial(candidate), sources) if sources else ("", [])


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    route: str

    def payload(self) -> dict[str, str]:
        return {"роль": self.role, "текст": self.text}


class Consultant:
    def __init__(
        self, settings: Settings, retriever: Retriever, client: LLM, telemetry: Telemetry,
    ):
        self.retriever = retriever
        self.client = client
        self.telemetry = telemetry
        self.web = WebSearch(settings, telemetry)
        self.archive = MeetingArchive(settings.root)
        self.prompt = (settings.root / "prompts" / "consultant_v1.txt").read_text(encoding="utf-8").strip()
        self.version = f"consultant_v1@{sha256(self.prompt.encode('utf-8')).hexdigest()[:10]}"
        self.trace_content = settings.get("LANGFUSE_CONSULTANT_CONTENT").lower() in {"1", "true", "yes"}
        self.histories: dict[tuple[int, str], deque[Turn]] = {}

    def clear(self, user_id: int, project_id: str) -> None:
        self.histories.pop((user_id, project_id), None)

    async def answer(
        self, user_id: int, project_id: str, project: Project, model: Model, question: str,
        *, on_proposal: Callable[[TaskDraft, str], Awaitable[None]] | None = None,
    ) -> str | None:
        question = question.strip()
        if not question:
            raise UserError("Пришлите вопрос текстом или голосовым сообщением.")
        if len(question) > QUESTION_LIMIT:
            raise UserError("Сократите вопрос до 12 000 символов.")
        scope = (user_id, project_id)
        history = self.histories.setdefault(scope, deque(maxlen=HISTORY_LIMIT))
        route = ConsultRoute("task") if TASK_REQUEST.match(question) else classify_question(question)
        history_for_route = [turn for turn in history if turn.route == route.name or
                             (route.project_query and turn.route in {"RAG", "RAG+web"})]
        turns = [turn.payload() for turn in history_for_route]
        cloud_io = {"input": {"история": turns, "вопрос": question}} if self.trace_content else None
        async with self.telemetry.run(
            "Ответ консультанта", model=model.name, version=self.version, cloud_io=cloud_io, маршрут=route.name,
        ) as event:
            with self.telemetry.span(
                "История диалога", сообщений=len(turns), роли=[turn.role for turn in history_for_route],
            ):
                related = [turn.text for turn in history_for_route if turn.role == "пользователь"][-2:]
            fragments: list[Fragment] = []
            kinds: list[str] = []
            identifiers: dict[tuple[str, str, str], int] = {}
            known_links = set(route.links)
            methods: set[str] = set()
            providers: set[str] = set()
            documents = None
            web_result = None
            draft = None

            def register(items: list[Fragment], kind: str) -> dict:
                entries = []
                maximum = 6 if route.name == "RAG+web" else 12
                for item in items:
                    key = (kind, item.source, item.text)
                    entry = {"файл" if kind == "project" else "url": item.source}
                    if key in identifiers:
                        entry["id"] = identifiers[key]
                    else:
                        if kinds.count(kind) >= maximum:
                            continue
                        fragments.append(item)
                        kinds.append(kind)
                        identifiers[key] = len(fragments)
                        entry.update(id=len(fragments), фрагмент=item.text)
                    entries.append(entry)
                return {"фрагменты": entries}

            async def execute(name: str, args: QueryArgs | PageArgs | TaskDraft) -> dict:
                nonlocal documents, draft, web_result
                if name == "search_knowledge_base" and isinstance(args, QueryArgs):
                    first_search = documents is None
                    if first_search:
                        documents = await self.retriever.documents(project, project_id=project_id)
                        documents.extend(await asyncio.to_thread(self.archive.documents, project_id, user_id))
                    scopes = task_scopes(route.project_query) if first_search else None
                    query = route.project_query if scopes is not None else (
                        "\n".join([route.project_query, *related]) if first_search else args.query
                    )
                    hits = await self.retriever.search(query, documents, project_id=project_id, task_scopes=scopes)
                    methods.update({item.search_type for item in hits if item.search_type} or {"tfidf"})
                    return register(hits, "project")
                if name == "search_web" and isinstance(args, QueryArgs):
                    if not route.web_query:
                        return {"ошибка": "Для ссылки используйте инструмент чтения страницы."}
                    # Во внешний сервис уходит только выделенная из запроса внешняя часть.
                    if web_result is None:
                        results = await self.web.search(route.web_query)
                        known_links.update(item.url for item in results)
                        providers.update(item.provider for item in results if item.provider)
                        web_result = register([Fragment(item.url, f"{item.title}\n{item.text}") for item in results], "web")
                        return web_result
                    return {"ранее_переданные_id": [item["id"] for item in web_result["фрагменты"]]}
                if name == "fetch_webpage" and isinstance(args, PageArgs):
                    if args.url not in known_links:
                        return {"ошибка": "Можно читать ссылки из вопроса и результатов веб-поиска."}
                    page = await self.web.read(args.url)
                    if page is None:
                        return {"ошибка": "Не удалось прочитать публичную страницу."}
                    chunks = chunk_text(page.text, size=1800, overlap=160)
                    scores = tfidf_scores(question, chunks)
                    best = [0, *sorted(range(1, len(chunks)), key=lambda i: scores[i], reverse=True)[:1]]
                    return register([Fragment(page.url, chunks[i]) for i in best], "web")
                if name == "propose_task" and isinstance(args, TaskDraft) and route.name == "task" and args.title.strip():
                    draft = args
                    return {"черновик": True}
                return {"ошибка": "Инструмент недоступен для этого запроса."}

            schema = MixedConsultantReply if route.name == "RAG+web" else ConsultantReply
            result = await AgentLoop(self.client, self.telemetry).run(
                self.prompt, {"вопрос": question, "история": turns, "маршрут": route.name,
                              "внешний вопрос": route.web_query, "ссылки": route.links,
                              "дата запроса": date.today().isoformat()},
                model, self.version, schema, execute,
            )
            summary = {"шаги": result.steps, "инструменты": result.tools, "тип_поиска": sorted(methods),
                       "веб_провайдеры": sorted(providers), "протокол": result.protocol, "лимит": result.limited}
            event.update(summary)
            with self.telemetry.span("Сводка агента", **summary):
                pass
            project_ids = {i for i, kind in enumerate(kinds) if kind == "project"}
            web_ids = set(range(len(kinds))) - project_ids
            event.update(найдено=len(fragments), фрагменты_базы=len(project_ids), фрагменты_интернета=len(web_ids))
            project_sources, web_sources = [], []
            answer = NO_WEB_DATA if route.name == "web" else NO_DATA
            try:
                if route.name == "RAG+web":
                    mixed = MixedConsultantReply.model_validate_json(result.content) if result.content else None
                    internal, project_sources = grounded_part(mixed.project if mixed else None, fragments, project_ids)
                    external, web_sources = grounded_part(mixed.web if mixed else None, fragments, web_ids)
                    answer = f"База проекта\n{internal or NO_DATA}\n\nИнтернет\n{external or NO_WEB_DATA}"
                elif route.name == "task":
                    answer = ("Черновик задачи готов. Запись требует подтверждения." if draft else
                              "Не удалось подготовить черновик. Укажите задачу одним сообщением.")
                elif route.name == "general":
                    reply = ConsultantReply.model_validate_json(result.content) if result.content else None
                    answer = editorial(reply.answer.strip()) if reply else "Не удалось сформулировать ответ."
                elif result.content and fragments:
                    reply = ConsultantReply.model_validate_json(result.content)
                    grounded, names = grounded_part(reply, fragments, range(len(fragments)))
                    answer = grounded or answer
                    if route.name == "web":
                        web_sources = names
                    else:
                        project_sources = names
            except ValidationError:
                raise UserError("Модель вернула ответ вне схемы. Повторите вопрос.") from None
            project_sources = [editorial(name) for name in project_sources]
            sources = project_sources + web_sources
            event["источники"] = len(sources)
            if cloud_io is not None:
                cloud_io["output"] = {"ответ": answer, "источники": sources}

        if self.histories.get(scope) is not history:
            return None
        if draft is not None and on_proposal is not None:
            await on_proposal(draft, question)
        rendered = answer
        if route.name == "general":
            rendered += f"\n\nИсточники\n- {GENERAL_SOURCE}"
        elif route.name == "RAG+web":
            for label, names in (("База проекта", project_sources), ("Интернет", web_sources)):
                items = "\n".join(f"- {name}" for name in names) or "- Подтверждение не найдено."
                rendered += f"\n\nИсточники - {label}\n{items}"
        elif sources:
            rendered += "\n\nИсточники\n" + "\n".join(f"- {name}" for name in sources)
        history.extend([Turn("пользователь", question, route.name), Turn("консультант", answer, route.name)])
        return rendered
