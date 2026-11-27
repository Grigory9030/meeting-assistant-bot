import asyncio
import json
import logging
from typing import Protocol

from openai import APIError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel

from .config import Model, UserError
from .schemas import MeetingReport
from .telemetry import Telemetry


logger = logging.getLogger(__name__)


class ReportClient(Protocol):
    async def complete(self, prompt: str, payload: dict, model: Model, version: str, step: str) -> str: ...


class LLM:
    def __init__(self, telemetry: Telemetry, rate_limit_retries: int = 0):
        self.telemetry = telemetry
        self.rate_limit_retries = rate_limit_retries

    async def request(self, client: AsyncOpenAI, model: Model, options: dict, messages: list, event: dict):
        for attempt in range(1 + self.rate_limit_retries):
            try:
                return await client.chat.completions.create(model=model.name, messages=messages, **options)
            except RateLimitError as exc:
                if attempt >= self.rate_limit_retries:
                    raise
                try:
                    delay = float(exc.response.headers.get("retry-after", "0"))
                except ValueError:
                    delay = 0
                if delay > 120:
                    raise
                delay = max(delay + 0.5, min(60, 3 * 2**attempt))
                event["повторы_429"] = attempt + 1
                logger.warning("Лимит API для %s. Повтор запроса через %.1f с.", model.name, delay)
                await asyncio.sleep(delay)

    async def complete(
        self, prompt: str, payload: dict, model: Model, version: str, step: str, *,
        schema: type[BaseModel] = MeetingReport,
    ) -> str:
        if not (model.key and model.name and model.base_url):
            raise UserError("Заполните ключ, адрес и название выбранной модели в .env.")
        with self.telemetry.span(step, model=model.name, version=version, kind="generation") as event:
            options: dict = {"max_tokens": 4500, "temperature": 0}
            if model.json_mode:
                options["response_format"] = {"type": "json_object"}
            if model.extra_body:
                options["extra_body"] = model.extra_body
            system = prompt + "\n\nСхема JSON:\n" + json.dumps(schema.model_json_schema(), ensure_ascii=False)
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            try:
                async with AsyncOpenAI(api_key=model.key, base_url=model.base_url,
                                       timeout=150.0, max_retries=0 if self.rate_limit_retries else 1) as client:
                    result = await self.request(client, model, options, messages, event)
            except APIError as exc:
                event["ошибка_api"] = type(exc).__name__
                raise UserError("Модель не ответила. Проверьте ключ, адрес, лимиты и имя модели.") from None
            if result.usage:
                event["токены"] = {
                    "input": result.usage.prompt_tokens,
                    "output": result.usage.completion_tokens,
                    "total": result.usage.total_tokens,
                }
            if not result.choices or result.choices[0].finish_reason in {"length", "content_filter"}:
                event["причина"] = result.choices[0].finish_reason if result.choices else "нет варианта"
                return ""
            return result.choices[0].message.content or ""
