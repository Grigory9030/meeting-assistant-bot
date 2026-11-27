import asyncio
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
from time import perf_counter
from typing import Iterator
from uuid import uuid4

from .config import Settings


logger = logging.getLogger(__name__)
_run_id: ContextVar[str | None] = ContextVar("meeting_run_id", default=None)


class Telemetry:
    def __init__(self, settings: Settings):
        self.path = settings.root / "logs" / "events.jsonl"
        self.cloud = None
        self.base_url = (
            settings.get("LANGFUSE_BASE_URL") or settings.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
        ).rstrip("/")
        public = settings.get("LANGFUSE_PUBLIC_KEY")
        secret = settings.get("LANGFUSE_SECRET_KEY")
        if public and secret:
            try:
                from langfuse import Langfuse

                self.cloud = Langfuse(
                    public_key=public, secret_key=secret,
                    base_url=self.base_url,
                )
            except Exception as exc:
                logger.warning("Не удалось настроить Langfuse (%s). Используется локальный журнал.",
                               type(exc).__name__)

    @asynccontextmanager
    async def run(self, name: str, **metadata):
        root = _run_id.get() is None
        try:
            with self.span(name, **metadata) as event:
                yield event
        finally:
            if root:
                await self.flush_async()

    @contextmanager
    def span(
        self, name: str, *, model: str = "", version: str = "", kind: str = "span",
        cloud_io: dict | None = None,
        **metadata,
    ) -> Iterator[dict]:
        start = perf_counter()
        current = _run_id.get()
        run_id = current or uuid4().hex
        observation = context = None
        output: dict = {}
        error = ""
        cloud_errors: dict[str, str] = {}
        if self.cloud:
            context = ExitStack()
            try:
                from langfuse import propagate_attributes

                params = {"name": name, "as_type": kind, "metadata": metadata}
                if cloud_io is not None and "input" in cloud_io:
                    params["input"] = cloud_io["input"]
                if version:
                    params["version"] = version
                if model and kind in {"generation", "embedding"}:
                    params["model"] = model
                observation = context.enter_context(self.cloud.start_as_current_observation(**params))
                if current is None:
                    trace_id = observation.trace_id
                    if isinstance(trace_id, str) and trace_id:
                        run_id = trace_id
                    context.enter_context(propagate_attributes(trace_name=name))
            except Exception as exc:
                cloud_errors["открытие"] = type(exc).__name__
                logger.warning("Не удалось открыть событие Langfuse (%s).", type(exc).__name__)
        token = _run_id.set(run_id)
        try:
            yield output
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            event = {
                "время": datetime.now(timezone.utc).isoformat(),
                "запуск": run_id,
                "событие": name,
                "модель": model or None,
                "версия_промпта": version or None,
                "задержка_сек": round(perf_counter() - start, 4),
                "ошибка": error or None,
                **metadata,
                **output,
            }
            if observation is not None:
                try:
                    details = {"output": {k: v for k, v in output.items() if k != "токены"}}
                    if cloud_io is not None and "output" in cloud_io:
                        details["output"] = cloud_io["output"]
                    if error:
                        details.update(level="ERROR", status_message=error)
                    if "токены" in output and kind in {"generation", "embedding"}:
                        details["usage_details"] = output["токены"]
                    observation.update(**details)
                except Exception as exc:
                    cloud_errors["обновление"] = type(exc).__name__
                    logger.warning("Не удалось обновить событие Langfuse (%s).", type(exc).__name__)
            if context is not None:
                try:
                    context.close()
                except Exception as exc:
                    cloud_errors["закрытие"] = type(exc).__name__
                    logger.warning("Не удалось закрыть событие Langfuse (%s).", type(exc).__name__)
            if cloud_errors:
                event["ошибки_langfuse"] = cloud_errors
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            except OSError:
                logger.warning("Не удалось записать локальный журнал.")
            finally:
                _run_id.reset(token)

    async def flush_async(self) -> None:
        if self.cloud:
            try:
                await asyncio.to_thread(self.cloud.flush)
            except Exception as exc:
                logger.warning("Не удалось отправить буфер Langfuse (%s).", type(exc).__name__)
