from dataclasses import dataclass
import hashlib
from pathlib import Path

from pydantic import ValidationError

from .config import Model, Project, UserError
from .llm import ReportClient
from .rag import Retriever, chunk_text
from .schemas import MeetingReport
from .telemetry import Telemetry


class InvalidReport(UserError):
    """Модель вернула ответ вне схемы."""


@dataclass(frozen=True)
class Prompts:
    baseline: str
    extract: str
    verify: str

    @classmethod
    def load(cls, root: Path) -> "Prompts":
        folder = root / "prompts"
        return cls(*[
            (folder / f"{name}.txt").read_text(encoding="utf-8").strip()
            for name in ("v1_baseline", "v2_extract", "v2_verify")
        ])


def parse_report(raw: str, step: str) -> MeetingReport:
    try:
        return MeetingReport.model_validate_json(raw)
    except ValidationError:
        raise InvalidReport(f"{step}: модель вернула ответ вне схемы JSON. Повторите разбор.") from None


def enforce_quotes(report: MeetingReport, transcript: str) -> MeetingReport:
    tasks = []
    notes = list(report.verification_notes)
    for task in report.tasks:
        if not task.quote.strip() or task.quote not in transcript:
            notes.append("Задача исключена: подтверждающая цитата отсутствует в транскрипте.")
            continue
        if task.owner is None or task.deadline is None:
            task = task.model_copy(update={"status": "needs_clarification"})
        tasks.append(task)
    return report.model_copy(update={"tasks": tasks, "verification_notes": notes})


def merge_reports(reports: list[MeetingReport]) -> MeetingReport:
    def combine(field: str) -> list[str]:
        return list(dict.fromkeys(item for report in reports for item in getattr(report, field)))

    summary = combine("summary")
    if len(summary) > 5:
        summary = [summary[round(index * (len(summary) - 1) / 4)] for index in range(5)]
    tasks = {}
    for report in reports:
        for item in report.tasks:
            key = tuple((value or "").strip().casefold()
                        for value in (item.task.rstrip("."), item.owner, item.deadline))
            previous = tasks.get(key)
            if previous is None or item.status == "needs_clarification":
                tasks[key] = item
    return MeetingReport(
        summary=summary, decisions=combine("decisions"), tasks=list(tasks.values()),
        open_questions=combine("open_questions"), risks=combine("risks"),
        verification_notes=combine("verification_notes"),
    )


class Pipeline:
    def __init__(
        self, client: ReportClient, retriever: Retriever, telemetry: Telemetry,
        prompts: Prompts, segment_size: int = 18000,
    ):
        self.client = client
        self.retriever = retriever
        self.telemetry = telemetry
        self.prompts = prompts
        self.segment_size = segment_size

    async def call(self, name: str, prompt: str, payload: dict, model: Model, step: str) -> MeetingReport:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:10]
        version = f"{name}@{digest}"
        raw = await self.client.complete(prompt, payload, model, version, step)
        with self.telemetry.span("Проверка JSON", model=model.name, version=version):
            return parse_report(raw, step)

    async def analyze(
        self, transcript: str, project: Project, model: Model, *,
        baseline: bool = False, project_id: str | None = None,
    ) -> MeetingReport:
        if not transcript.strip():
            raise UserError("Транскрипт пуст.")
        async with self.telemetry.run(
            "Разбор встречи", model=model.name, вариант="v1_baseline" if baseline else "v2_pipeline",
        ) as event:
            if baseline:
                return await self.call(
                    "v1_baseline", self.prompts.baseline, {"транскрипт": transcript}, model, "Базовый промпт",
                )
            documents = await self.retriever.documents(project, project_id=project_id)
            reports = []
            for segment in chunk_text(transcript, self.segment_size, min(700, self.segment_size // 5)):
                context = [
                    {"источник": item.source, "текст": item.text}
                    for item in await self.retriever.search(segment, documents, project_id=project_id)
                ]
                payload = {"транскрипт": segment, "контекст": context}
                draft = await self.call("v2_extract", self.prompts.extract, payload, model, "Шаг 1")
                checked = await self.call(
                    "v2_verify", self.prompts.verify,
                    {**payload, "черновик": draft.model_dump()}, model, "Шаг 2",
                )
                reports.append(enforce_quotes(checked, segment))
            report = merge_reports(reports)
            event.update(фрагменты=len(reports), задачи=len(report.tasks))
            return report
