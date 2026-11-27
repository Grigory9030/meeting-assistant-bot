import asyncio
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import re

from pydantic import ValidationError

from .config import Model, Project, Settings, UserError
from .llm import LLM
from .private_store import MeetingArchive
from .rag import Fragment, Retriever
from .render import editorial
from .schemas import ConsultantReply
from .telemetry import Telemetry


NO_DATA = "В базе знаний активного проекта нет данных для ответа."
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


@dataclass(frozen=True)
class Turn:
    role: str
    text: str

    def payload(self) -> dict[str, str]:
        return {"роль": self.role, "текст": self.text}


class Consultant:
    def __init__(
        self, settings: Settings, retriever: Retriever, client: LLM, telemetry: Telemetry,
    ):
        self.retriever = retriever
        self.client = client
        self.telemetry = telemetry
        self.archive = MeetingArchive(settings.root)
        self.prompt = (settings.root / "prompts" / "consultant_v1.txt").read_text(encoding="utf-8").strip()
        self.version = f"consultant_v1@{sha256(self.prompt.encode('utf-8')).hexdigest()[:10]}"
        self.trace_content = settings.get("LANGFUSE_CONSULTANT_CONTENT").lower() in {"1", "true", "yes"}
        self.histories: dict[tuple[int, str], deque[Turn]] = {}

    def clear(self, user_id: int, project_id: str) -> None:
        self.histories.pop((user_id, project_id), None)

    async def answer(
        self, user_id: int, project_id: str, project: Project, model: Model, question: str,
    ) -> str | None:
        question = question.strip()
        if not question:
            raise UserError("Пришлите вопрос текстом или голосовым сообщением.")
        if len(question) > QUESTION_LIMIT:
            raise UserError("Сократите вопрос до 12 000 символов.")
        scope = (user_id, project_id)
        history = self.histories.setdefault(scope, deque(maxlen=HISTORY_LIMIT))
        turns = [turn.payload() for turn in history]
        cloud_io = {"input": {"история": turns, "вопрос": question}} if self.trace_content else None
        async with self.telemetry.run(
            "Ответ консультанта", model=model.name, version=self.version, cloud_io=cloud_io,
        ) as event:
            with self.telemetry.span(
                "История диалога", сообщений=len(turns), роли=[turn.role for turn in history],
            ):
                related = [turn.text for turn in history if turn.role == "пользователь"][-2:]
            documents = await self.retriever.documents(project, project_id=project_id)
            documents.extend(await asyncio.to_thread(self.archive.documents, project_id, user_id))
            scopes = task_scopes(question)
            query = question if scopes is not None else "\n".join([question, *related])
            fragments = await self.retriever.search(query, documents, task_scopes=scopes)
            event["найдено"] = len(fragments)
            event["причина_ответа"] = "нет фрагментов"
            answer, sources = NO_DATA, []
            if fragments:
                context = [
                    {"id": index, "файл": fragment.source, "фрагмент": fragment.text}
                    for index, fragment in enumerate(fragments, start=1)
                ]
                raw = await self.client.complete(
                    self.prompt, {"вопрос": question, "история": turns, "фрагменты": context},
                    model, self.version, "LLM консультанта", schema=ConsultantReply,
                )
                try:
                    reply = ConsultantReply.model_validate_json(raw)
                except ValidationError:
                    raise UserError("Модель вернула ответ вне схемы. Повторите вопрос.") from None
                event["id_от_модели"] = len(reply.source_ids)
                candidate = reply.answer.strip()
                indexes = cited_indexes(reply, fragments) if candidate and candidate != NO_DATA else []
                if indexes:
                    sources = list(dict.fromkeys(editorial(fragments[i].source) for i in indexes))
                    answer = editorial(candidate)
                    event["причина_ответа"] = "ответ с источниками"
                else:
                    event["причина_ответа"] = ("модель сообщила о нехватке данных" if candidate == NO_DATA
                                              else "ответ без проверяемых ссылок")
            event["источники"] = len(sources)
            if cloud_io is not None:
                cloud_io["output"] = {"ответ": answer, "источники": sources}

        if self.histories.get(scope) is not history:
            return None
        rendered = answer
        if sources:
            rendered += "\n\nИсточники\n" + "\n".join(f"- {name}" for name in sources)
        history.extend([Turn("пользователь", question), Turn("консультант", answer)])
        return rendered
