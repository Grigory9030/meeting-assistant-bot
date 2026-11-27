import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.config import ROOT, Project, Settings, UserError
from src.pipeline import InvalidReport
from src.runtime import Runtime
from src.schemas import MeetingReport


class GoldTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: list[list[str]] = Field(min_length=1)
    owners: list[str] | None
    deadlines: list[str] | None


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    challenge: bool
    transcript: str
    tasks: list[GoldTask]
    forbidden: list[str]


@dataclass(frozen=True)
class Score:
    extracted: int
    hallucinated: int
    claims: int


@dataclass
class Metrics:
    attempts: int = 0
    valid: int = 0
    failures: int = 0
    gold: int = 0
    extracted: int = 0
    hallucinated: int = 0
    claims: int = 0
    seconds: float = 0.0
    challenge_hallucinated: int = 0
    challenge_claims: int = 0


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[\w]+|[%]", text))


def match_task(text: str, gold: GoldTask) -> bool:
    return all(any(normalize(alias) in text for alias in group) for group in gold.match)


def matching(case: Case, report: MeetingReport) -> dict[int, int]:
    edges = [
        [index for index, gold in enumerate(case.tasks) if match_task(normalize(task.task), gold)]
        for task in report.tasks
    ]
    assigned: dict[int, int] = {}

    def assign(predicted: int, visited: set[int]) -> bool:
        for gold in edges[predicted]:
            if gold in visited:
                continue
            visited.add(gold)
            if gold not in assigned or assign(assigned[gold], visited):
                assigned[gold] = predicted
                return True
        return False

    for predicted in range(len(report.tasks)):
        assign(predicted, set())
    return {predicted: gold for gold, predicted in assigned.items()}


def score(case: Case, report: MeetingReport) -> Score:
    matches = matching(case, report)
    hallucinated = claims = 0
    for index, item in enumerate(report.tasks):
        gold = case.tasks[matches[index]] if index in matches else None
        claims += 2
        hallucinated += gold is None
        hallucinated += not item.quote.strip() or item.quote not in case.transcript
        for field, value in (("owners", item.owner), ("deadlines", item.deadline)):
            if value is not None:
                claims += 1
                accepted = getattr(gold, field) if gold else None
                hallucinated += not accepted or normalize(value) not in {normalize(alias) for alias in accepted}
    forbidden = [normalize(text) for text in case.forbidden]
    for line in report.summary + report.decisions + report.open_questions + report.risks:
        claims += 1
        hallucinated += any(phrase in normalize(line) for phrase in forbidden)
    return Score(len(matches), hallucinated, claims)


def percent(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}%" if total else "н/д"


def markdown(rows: list[tuple[str, str, Metrics]] | None = None) -> str:
    lines = [
        "# Side-by-side оценка", "",
        "Датасет: 15 синтетических фрагментов, включая 5 провокационных кейсов.", "",
    ]
    if rows is None:
        lines.extend(["Шаблон. Реальные цифры появятся после прогона с API-ключами.", ""])
    else:
        lines.extend(["Результаты API-прогона на синтетическом датасете.", ""])
    lines.extend([
        "| Вариант | Модель | Валидный JSON | Полнота задач | Додумки | Додумки в провокациях | Среднее время, с | Сбои API |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    if rows is None:
        lines.extend([
            "| v1_baseline | Выбранный пресет | н/д | н/д | н/д | н/д | н/д | н/д |",
            "| v2_pipeline | Тот же пресет | н/д | н/д | н/д | н/д | н/д | н/д |",
        ])
    else:
        for label, model, data in rows:
            safe_model = re.sub(r"[^\w./:+-]", "_", model)
            latency = f"{data.seconds / data.attempts:.2f}" if data.attempts else "н/д"
            lines.append(
                f"| {label} | {safe_model} | {percent(data.valid, data.attempts)} | "
                f"{percent(data.extracted, data.gold)} | {percent(data.hallucinated, data.claims)} | "
                f"{percent(data.challenge_hallucinated, data.challenge_claims)} | "
                f"{latency} | {data.failures}/{data.attempts} |"
            )
    lines.extend([
        "", "Валидность и задержка считаются по всем кейсам. Для v2 валидны оба шага.",
        "Время измеряется от начала разбора кейса до расчета метрик, включая ожидание повторов API.",
        "Полнота учитывает все эталонные задачи, включая кейсы с ошибками API.",
        "Додумки считаются по проверяемым утверждениям в валидных ответах.",
        "В задачах проверяются действие, цитата и заполненные поля ответственного и срока.",
        "В других разделах проверяются заранее размеченные ошибочные формулировки.",
        "Метрика выявляет размеченные ошибки. Перефразирование и новые выдумки требуют ручной проверки.",
        "Оба варианта получают одинаковый транскрипт. Разница отражает совместный эффект RAG и верификации.", "",
    ])
    return "\n".join(lines)


async def evaluate(
    runtime: Runtime, cases: list[Case], variants: list[tuple[str, str, bool]], *, case_delay: float = 0,
) -> list[tuple[str, str, Metrics]]:
    settings = runtime.settings
    rows = []
    # Для оценки всегда используем синтетическую базу, даже если локально переопределен demo.
    demo = Project(title="Северная Линия", knowledge_dir="demo_data")
    for label, alias, baseline in variants:
        model = settings.model(alias)
        metrics = Metrics()
        for index, case in enumerate(cases, start=1):
            metrics.attempts += 1
            metrics.gold += len(case.tasks)
            start = perf_counter()
            async with runtime.telemetry.run("Кейс оценки", model=model.name, вариант=label, кейс=case.id) as event:
                try:
                    report = await runtime.pipeline.analyze(case.transcript, demo, model, baseline=baseline)
                except InvalidReport:
                    event["результат"] = "невалидный JSON"
                except UserError:
                    metrics.failures += 1
                    event["результат"] = "сбой обработки"
                else:
                    result = score(case, report)
                    metrics.valid += 1
                    metrics.extracted += result.extracted
                    metrics.hallucinated += result.hallucinated
                    metrics.claims += result.claims
                    if case.challenge:
                        metrics.challenge_hallucinated += result.hallucinated
                        metrics.challenge_claims += result.claims
                    event.update(результат="валидный JSON", задачи=result.extracted, додумки=result.hallucinated)
                finally:
                    metrics.seconds += perf_counter() - start
            print(f"{label}, пример {index}/{len(cases)}: {event['результат']}.", flush=True)
            if case_delay and index < len(cases):
                await asyncio.sleep(case_delay)
        rows.append((label, model.name, metrics))
    return rows


async def live(output: Path, compare_models: bool, model_presets: list[str], case_delay: float) -> None:
    settings = Settings.load()
    variants = [(f"v2_pipeline / {alias}", alias, False) for alias in model_presets]
    if not compare_models:
        alias = settings.default_model
        variants = [("v1_baseline", alias, True), ("v2_pipeline", alias, False)]
    for _, alias, _ in variants:
        model = settings.model(alias)
        if not (model.key and model.base_url and model.name):
            raise UserError(f"Для прогона заполните настройки пресета {alias.upper()} в .env.")
    cases = TypeAdapter(list[Case]).validate_json((ROOT / "eval" / "dataset.json").read_bytes())
    runtime = Runtime.build(settings, rate_limit_retries=5)
    try:
        if compare_models and len({settings.model(alias).name for _, alias, _ in variants}) == len(variants):
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(evaluate(runtime, cases, [variant], case_delay=case_delay))
                         for variant in variants]
            rows = [row for task in tasks for row in task.result()]
        else:
            rows = await evaluate(runtime, cases, variants, case_delay=case_delay)
        output.write_text(markdown(rows), encoding="utf-8")
        if not any(data.valid for _, _, data in rows):
            raise UserError("Таблица записана, но API-прогон не дал ни одного валидного ответа. Проверьте настройки.")
    finally:
        await runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение вариантов разбора на синтетическом датасете.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-models", action="store_true", help="сравнить два пресета на v2")
    modes.add_argument("--template", action="store_true", help="создать шаблон без запросов к API")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "results_sample.md", help="путь к таблице")
    parser.add_argument("--model-presets", nargs=2, choices=("deepseek", "qwen", "custom"),
                        default=["deepseek", "qwen"], help="два пресета для --compare-models")
    parser.add_argument("--case-delay", type=float, default=0.0, help="пауза между кейсами в секундах")
    args = parser.parse_args()
    if not 0 <= args.case_delay <= 60:
        parser.error("Пауза должна составлять от 0 до 60 секунд.")
    if args.compare_models and len(set(args.model_presets)) != 2:
        parser.error("Для сравнения укажите два разных пресета.")
    try:
        if args.template:
            args.output.write_text(markdown(), encoding="utf-8")
        else:
            asyncio.run(live(args.output, args.compare_models, args.model_presets, args.case_delay))
        print(f"Сравнение записано: {args.output}")
        return 0
    except (UserError, OSError) as exc:
        print(str(exc) if isinstance(exc, UserError) else "Не удалось создать таблицу оценки.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
