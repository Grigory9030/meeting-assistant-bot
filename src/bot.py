import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BotCommand, BufferedInputFile, CallbackQuery, ErrorEvent, InlineKeyboardButton,
    InlineKeyboardMarkup, Message,
)

from .audio import TELEGRAM_LIMIT
from .config import Settings, UserError
from .drive import parse_drive_link
from .inbox import Job
from .render import editorial, render, split_messages
from .runtime import Runtime
from .state import State


logger = logging.getLogger(__name__)
HELP = (
    "Отправьте голосовое, аудио, видео или кружок до 20 МБ. "
    "Для большой записи отправьте ссылку на файл Google Drive. "
    "Текст и файлы TXT или MD идут сразу в разбор.\n\n"
    "/project - выбрать проект и базу знаний\n"
    "/model - выбрать модель\n"
    "/status - показать настройки\n"
    "/help - показать эту справку\n\n"
    "Задачи сохраняются после вашего подтверждения под разбором."
)
ATTACHMENTS = F.voice | F.audio | F.video | F.video_note | F.document
MEDIA_EXTENSIONS = {".ogg", ".mp3", ".wav", ".m4a", ".mp4", ".mov", ".webm", ".mkv", ".aac", ".flac"}
TEXT_LIMIT = 1_000_000


def keyboard(rows: list[tuple[str, str]]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=title, callback_data=data)] for title, data in rows
    ])


def private_message(event: Message | CallbackQuery) -> Message | None:
    message = event if isinstance(event, Message) else event.message
    return message if isinstance(message, Message) and message.chat.type == ChatType.PRIVATE else None


class Whitelist(BaseMiddleware):
    def __init__(self, allowed: frozenset[int]):
        self.allowed = allowed

    async def __call__(self, handler, event, data):
        if not private_message(event) or not event.from_user or event.from_user.id not in self.allowed:
            if isinstance(event, CallbackQuery):
                await event.answer("Доступ закрыт.", show_alert=True)
            elif private_message(event):
                await event.answer("Доступ закрыт. Обратитесь к владельцу бота.")
            return None
        return await handler(event, data)


class MeetingBot:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self.settings = runtime.settings
        self.allowed = self.settings.allowed_users
        self.default_model = self.settings.default_model
        try:
            self.zone = ZoneInfo(self.settings.get("TIMEZONE", "Europe/Moscow"))
        except ZoneInfoNotFoundError:
            raise UserError("Укажите TIMEZONE в формате Europe/Moscow.") from None
        self.state = State(self.settings.root / "logs" / "state.sqlite3")
        self.active: set[int] = set()
        self.capacity = asyncio.Semaphore(self.settings.integer("MAX_CONCURRENT_RUNS", 2, 1, 10))

    def selection(self, user_id: int) -> tuple[str, str]:
        project, model = self.state.preferences(user_id)
        return project if project in self.settings.projects else "demo", model or self.default_model

    def router(self) -> Router:
        router = Router()
        access = Whitelist(self.allowed)
        router.message.outer_middleware(access)
        router.callback_query.outer_middleware(access)
        router.message.register(self.help, Command("start", "help"))
        router.message.register(self.project, Command("project"))
        router.message.register(self.model, Command("model"))
        router.message.register(self.status, Command("status"))
        router.message.register(self.attachment, ATTACHMENTS)
        router.message.register(self.text, F.text)
        router.message.register(self.unsupported)
        router.callback_query.register(self.choose, F.data.startswith("choose:"))
        router.callback_query.register(self.approve, F.data.startswith("approve:"))
        return router

    async def help(self, message: Message) -> None:
        await message.answer(f"Ваш Telegram ID: {message.from_user.id}\n\n{HELP}")

    async def unsupported(self, message: Message) -> None:
        await message.answer("Пришлите текст, аудио, видео или ссылку Google Drive. Справка в /help.")

    async def project(self, message: Message, command: CommandObject) -> None:
        if command.args:
            await message.answer(self.set_choice(message.from_user.id, "project_id", command.args.strip()))
            return
        selected, _ = self.selection(message.from_user.id)
        choices = [(f"{key} - {editorial(project.title)}"[:100], f"choose:project_id:{key}")
                   for key, project in list(self.settings.projects.items())[:30]]
        await message.answer(
            f"Активный проект: {selected}. Выберите проект или укажите его ID после /project.",
            reply_markup=keyboard(choices),
        )

    async def model(self, message: Message, command: CommandObject) -> None:
        if command.args:
            await message.answer(self.set_choice(message.from_user.id, "model_alias", command.args.strip().lower()))
            return
        _, selected = self.selection(message.from_user.id)
        await message.answer(f"Активная модель: {selected}. Выберите пресет.", reply_markup=keyboard([
            ("DeepSeek", "choose:model_alias:deepseek"), ("Qwen", "choose:model_alias:qwen"),
            ("Свой провайдер", "choose:model_alias:custom"),
        ]))

    def set_choice(self, user_id: int, key: str, value: str) -> str:
        if key == "project_id":
            if value not in self.settings.projects:
                return "Такого проекта нет. Откройте /project."
            self.state.set_preference(user_id, key, value)
            return f"Активный проект: {value}."
        if key == "model_alias":
            try:
                model = self.settings.model(value)
            except UserError as exc:
                return str(exc)
            if not (model.key and model.base_url and model.name):
                return f"Заполните настройки {value.upper()} в .env и перезапустите бота."
            self.state.set_preference(user_id, key, value)
            return f"Активная модель: {editorial(model.name)}."
        return "Кнопка недействительна."

    async def choose(self, query: CallbackQuery) -> None:
        parts = query.data.split(":", 2)
        if len(parts) != 3:
            await query.answer("Кнопка недействительна.")
            return
        await query.answer(self.set_choice(query.from_user.id, parts[1], parts[2]), show_alert=True)

    async def status(self, message: Message) -> None:
        project_id, alias = self.selection(message.from_user.id)
        project, model = self.settings.projects[project_id], self.settings.model(alias)
        docs = bool(self.runtime.google.connected and project.google_doc_id)
        sheets = self.runtime.google.has_sheet(project)
        langfuse = "настроен и локальный журнал включен" if self.runtime.telemetry.cloud else "локальный JSON-журнал"
        await message.answer("\n".join([
            f"Активный проект: {project_id} - {editorial(project.title)}",
            f"Модель: {editorial(model.name or alias)}",
            f"RAG: {self.runtime.retriever.mode}",
            f"Локальная база: {project.knowledge_dir}",
            f"Google API: {'сервисный аккаунт настроен' if self.runtime.google.connected else 'локальный режим'}",
            f"Google Docs: {'настроен' if docs else 'локальный справочник'}",
            f"Google Sheets: {'настроен' if sheets else 'локальный CSV'}",
            f"Langfuse: {langfuse}",
        ]))

    async def text(self, message: Message, bot: Bot) -> None:
        transcript = message.text
        if transcript.startswith("/"):
            await self.unsupported(message)
            return

        async def load(folder: Path) -> str:
            link = parse_drive_link(transcript)
            if link is None:
                return transcript
            target = folder / "drive_media"
            with self.runtime.telemetry.span("Скачивание Google Drive"):
                await self.runtime.drive.download(link, target)
            return await self.runtime.stt.transcribe(target)

        await self.process(bot, message.from_user.id, message.chat.id, load, "Текст или Drive")

    async def attachment(self, message: Message, bot: Bot) -> None:
        media = message.voice or message.audio or message.video or message.video_note or message.document
        suffix = Path(getattr(media, "file_name", None) or "").suffix.lower()
        file_limit = TEXT_LIMIT if suffix in {".txt", ".md"} else TELEGRAM_LIMIT
        if message.document and suffix not in MEDIA_EXTENSIONS | {".txt", ".md"}:
            await message.answer("Формат файла не поддерживается. Доступные входы указаны в /help.")
            return
        if media.file_size is not None and media.file_size > file_limit:
            await message.answer("Файл слишком большой. Для медиа пришлите ссылку Google Drive.")
            return

        async def load(folder: Path) -> str:
            target = folder / "telegram_media"
            try:
                await bot.download(media, destination=target, timeout=90)
            except TelegramAPIError:
                raise UserError("Не удалось скачать вложение. Для медиа можно использовать Google Drive.") from None
            if target.stat().st_size > file_limit:
                raise UserError("Файл превышает допустимый размер.")
            if suffix in {".txt", ".md"}:
                try:
                    return target.read_text(encoding="utf-8-sig")
                except UnicodeError:
                    raise UserError("Сохраните текстовый файл в UTF-8.") from None
            return await self.runtime.stt.transcribe(target)

        await self.process(bot, message.from_user.id, message.chat.id, load, "Вложение Telegram")

    async def process(
        self, bot: Bot, user_id: int, chat_id: int, load: Callable[[Path], Awaitable[str]],
        source: str, job: Job | None = None,
    ) -> None:
        if user_id in self.active:
            if job:
                raise BlockingIOError()
            await bot.send_message(chat_id, "Предыдущая запись еще обрабатывается.")
            return
        self.active.add(user_id)
        try:
            project_id, alias = self.selection(user_id)
            if job:
                project_id, alias = job.project_id or project_id, job.model_alias or alias
            project = self.settings.projects.get(project_id)
            if project is None:
                raise UserError("Проект записи отсутствует в конфигурации.")
            model = self.settings.model(alias)
            if not (model.key and model.name and model.base_url):
                raise UserError("Заполните ключ выбранной модели в .env и перезапустите бота.")
            await bot.send_message(chat_id, "Запись принята. Готовлю разбор.")
            async with self.capacity:
                directory = self.settings.root / "recordings"
                directory.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix="incoming-", dir=directory) as folder:
                    async with self.runtime.telemetry.run("Обработка встречи", модель_разбора=model.name, вход=source):
                        transcript = await load(Path(folder))
                        if len(transcript) > TEXT_LIMIT:
                            raise UserError("Транскрипт превышает лимит в 1 000 000 символов.")
                        report = await self.runtime.pipeline.analyze(transcript, project, model)
            for part in split_messages(render(report, project.title)):
                await bot.send_message(chat_id, part)
            await bot.send_document(chat_id, BufferedInputFile(transcript.encode("utf-8"), "transcript.txt"),
                                    caption="Полный транскрипт")
            if report.tasks:
                approval = self.state.create(user_id, chat_id, project_id, datetime.now(self.zone).date(), report.tasks)
                prompt = "Сохранить задачи этого разбора?"
                if not self.runtime.google.has_sheet(project):
                    prompt += "\nВ демо-режиме задачи попадут в локальный файл logs/saved_tasks.csv."
                await bot.send_message(chat_id, prompt, reply_markup=keyboard([
                    ("Записать задачи в Google Sheets", f"approve:save:{approval}"),
                    ("Отмена", f"approve:cancel:{approval}"),
                ]))
        except UserError as exc:
            await bot.send_message(chat_id, str(exc))
        except TelegramAPIError:
            raise
        except Exception as exc:
            logger.error("Сбой обработки встречи: %s", type(exc).__name__)
            await bot.send_message(chat_id, "Не удалось обработать запись. Попробуйте отправить ее еще раз.")
        finally:
            self.active.discard(user_id)

    async def approve(self, query: CallbackQuery) -> None:
        data = query.data.split(":", 2)
        if len(data) != 3 or data[1] not in {"save", "cancel"}:
            await query.answer("Кнопка недействительна.")
            return
        _, action, approval_id = data
        message = private_message(query)
        if message is None:
            await query.answer("Используйте личный чат с ботом.")
            return
        status, approval = self.state.take(approval_id, query.from_user.id, message.chat.id, action)
        if approval is None:
            replies = {
                "missing": "Запрос устарел или недоступен.",
                "saved": "Задачи уже сохранены.",
                "cancelled": "Запись отменена.",
                "saving": "Задачи уже сохраняются.",
            }
            await query.answer(replies[status])
            if status == "cancelled":
                await self.remove_buttons(message)
            return
        try:
            await query.answer("Сохраняю задачи.")
            project = self.settings.projects.get(approval.project_id)
            if project is None:
                raise UserError("Проект удален из конфигурации.")
            with self.runtime.telemetry.span("Подтвержденная запись задач", задачи=len(approval.tasks)):
                worker = asyncio.create_task(self.runtime.google.save(
                    approval.project_id, project, approval.tasks, approval_id, approval.meeting_date,
                ))
                try:
                    destination = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    result = (await asyncio.gather(worker, return_exceptions=True))[0]
                    self.state.finish(approval_id, isinstance(result, str))
                    raise
        except Exception as exc:
            self.state.finish(approval_id, False)
            text = str(exc) if isinstance(exc, UserError) else "Запись не подтверждена. Повторите попытку."
            await message.answer(text)
            return
        self.state.finish(approval_id, True)
        await self.remove_buttons(message)
        await message.answer(f"Сохранено задач: {len(approval.tasks)}. Место записи: {destination}.")

    @staticmethod
    async def remove_buttons(message: Message) -> None:
        try:
            await message.edit_reply_markup(reply_markup=None)
        except TelegramAPIError:
            logger.warning("Не удалось убрать кнопки завершенного запроса.")

    async def consume_inbox(self, bot: Bot) -> None:
        inbox = self.settings.root / "recordings" / "inbox"
        inbox.mkdir(parents=True, exist_ok=True)
        for interrupted in inbox.glob("*.working"):
            interrupted.replace(interrupted.with_suffix(".json"))
        while True:
            for pending in sorted(inbox.glob("*.json")):
                try:
                    job = Job.model_validate_json(pending.read_bytes())
                    if job.user_id not in self.allowed:
                        raise UserError("Получатель отсутствует в списке доступа.")
                    source = job.source(self.settings)
                except (ValueError, UserError, OSError):
                    pending.replace(pending.with_suffix(".failed"))
                    logger.warning("Локальная очередь содержит неверное задание.")
                    continue
                if job.user_id in self.active:
                    continue
                working = pending.with_suffix(".working")
                pending.replace(working)

                async def load(_folder: Path) -> str:
                    return await self.runtime.stt.transcribe(source)

                try:
                    await self.process(bot, job.user_id, job.user_id, load, "Рекордер Windows", job=job)
                except BlockingIOError:
                    working.replace(pending)
                except TelegramAPIError:
                    working.replace(working.with_suffix(".failed"))
                    logger.warning("Результат локальной записи не доставлен в Telegram.")
                else:
                    working.unlink()
            await asyncio.sleep(2)


async def handle_error(event: ErrorEvent) -> bool:
    logger.error("Сбой Telegram: %s", type(event.exception).__name__)
    return True


async def main() -> None:
    settings = Settings.load()
    if not settings.get("TELEGRAM_BOT_TOKEN") or not settings.allowed_users:
        raise UserError("Заполните TELEGRAM_BOT_TOKEN и ALLOWED_USER_IDS в .env.")
    runtime = Runtime.build(settings)
    try:
        meeting_bot = MeetingBot(runtime)
        dispatcher = Dispatcher()
        dispatcher.include_router(meeting_bot.router())
        dispatcher.errors.register(handle_error)
        async with Bot(token=settings.get("TELEGRAM_BOT_TOKEN")) as bot:
            await bot.set_my_commands([
                BotCommand(command="start", description="Начать работу"),
                BotCommand(command="help", description="Справка"),
                BotCommand(command="project", description="Выбор проекта"),
                BotCommand(command="model", description="Выбор модели"),
                BotCommand(command="status", description="Настройки и подключения"),
            ])
            inbox = asyncio.create_task(meeting_bot.consume_inbox(bot))
            logger.warning("Бот запущен. Ожидаю сообщения.")
            try:
                await dispatcher.start_polling(bot, close_bot_session=False, tasks_concurrency_limit=30)
            finally:
                inbox.cancel()
                await asyncio.gather(inbox, return_exceptions=True)
    finally:
        await runtime.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        asyncio.run(main())
    except (UserError, TelegramAPIError, ValueError) as exc:
        logger.error("%s", str(exc) if isinstance(exc, UserError)
                     else "Не удалось запустить бота. Проверьте токен, подключение и настройки.")
        raise SystemExit(1) from None
