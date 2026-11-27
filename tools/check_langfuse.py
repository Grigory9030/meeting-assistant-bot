import asyncio
from datetime import datetime, timedelta, timezone
import logging
import sys

import httpx

from src.config import Settings, UserError
from src.telemetry import Telemetry


TRACE_NAME = "Проверка Langfuse - meeting_assistant_bot"
STEPS = {"Шаг 1": ("v2_extract@test", 16), "Шаг 2": ("v2_verify@test", 21)}
MODEL = "synthetic-meeting-model"


async def check(settings: Settings) -> None:
    telemetry = Telemetry(settings)
    cloud = telemetry.cloud
    if cloud is None:
        raise UserError("Укажите ключи Langfuse и проверьте адрес проекта.")
    since = datetime.now(timezone.utc) - timedelta(minutes=1)
    async with telemetry.run(TRACE_NAME, вход="синтетическая проверка"):
        trace_id = cloud.get_current_trace_id()
        if not trace_id:
            raise UserError("SDK не создал идентификатор трейса.")
        with telemetry.span("Поиск RAG") as rag:
            rag["найдено"] = 1
        for name, (version, total) in STEPS.items():
            with telemetry.span(name, kind="generation", model=MODEL, version=version) as generation:
                generation["токены"] = {"input": total - 5, "output": 5, "total": total}

    print(f"Трейс: {TRACE_NAME}\nTrace ID: {trace_id}", flush=True)
    await verify(telemetry, settings, trace_id, since)
    if url := await asyncio.to_thread(cloud.get_trace_url, trace_id=trace_id):
        print(f"Ссылка: {url}")


async def verify(telemetry: Telemetry, settings: Settings, trace_id: str, since: datetime) -> None:
    expected = {TRACE_NAME, "Поиск RAG", *STEPS}
    params = {
        "traceId": trace_id,
        "fromStartTime": since.isoformat(),
        "fields": "core,basic,model,usage,trace_context",
        "limit": 20,
    }
    async with httpx.AsyncClient(
        auth=(settings.get("LANGFUSE_PUBLIC_KEY"), settings.get("LANGFUSE_SECRET_KEY")),
        timeout=10.0,
    ) as client:
        for attempt in range(10):
            response = await client.get(f"{telemetry.base_url}/api/public/v2/observations", params=params)
            if not response.is_success:
                raise UserError(f"Langfuse Observations API вернул HTTP {response.status_code}.")
            rows = {row["name"]: row for row in response.json()["data"]}
            if expected <= rows.keys():
                break
            if attempt < 9:
                await asyncio.sleep(2)
        else:
            raise UserError("Langfuse API пока не вернул все ожидаемые наблюдения.")

    root = rows[TRACE_NAME]
    if not root.get("isRootObservation") or any(
        rows[name].get("parentObservationId") != root["id"] for name in expected - {TRACE_NAME}
    ):
        raise UserError("Langfuse вернул некорректное дерево наблюдений.")
    if any(row.get("traceName") != TRACE_NAME for row in rows.values()):
        raise UserError("В Langfuse не подтверждено имя трейса.")
    for name, (version, total) in STEPS.items():
        row = rows[name]
        if row.get("version") != version or row.get("model") != MODEL:
            raise UserError("В Langfuse не подтверждены версия промпта и модель.")
        if (row.get("usageDetails") or {}).get("total") != total:
            raise UserError("В Langfuse не подтверждено число токенов.")
    print("API подтвердил корневой трейс, три вложенных шага, модель, версии промптов и токены.")


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        asyncio.run(check(Settings.load()))
    except UserError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except httpx.HTTPError as exc:
        print(f"Не удалось проверить подключение к Langfuse ({type(exc).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
