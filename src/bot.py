import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BotCommand, BufferedInputFile, CallbackQuery, ErrorEvent, InlineKeyboardButton,
    InlineKeyboardMarkup, Message,
)

from .agent import TaskDraft
from .audio import TELEGRAM_LIMIT
from .config import Project, Settings, UserError
from .drive import parse_drive_link
from .inbox import Job
from .private_store import MeetingArchive
from .render import editorial, render, split_messages
from .routing import meeting_text
from .schemas import MeetingTask
from .runtime import Runtime
from .state import MODES, State


logger = logging.getLogger(__name__)
HELP = (
    "В режиме \"Авто\" аудио, видео, кружки, TXT, MD, записи Google Drive, длинные транскрипты "
    "и пересланные голосовые идут в разбор. Обычные голосовые длиннее минуты тоже идут в разбор. "
    "Вопросы, веб-ссылки и обычные голосовые до минуты идут консультанту. "
    "Для медиа больше 20 МБ отправьте ссылку Google Drive.\n\n"
    "/mode - переключить режим\n"
    "/clear - очистить историю диалога активного проекта\n"
    "/sync - обновить базу знаний из Google Drive\n"
    "/project - выбрать проект и базу знаний\n"
    "/model - выбрать модель\n"
    "/status - показать настройки\n"
    "/help - показать эту справку\n\n"
    "Задачи сохраняются после вашего подтверждения под разбором."
)
ATTACHMENTS = F.voice | F.audio | F.video | F.video_note | F.document
FORWARD_FIELDS = (
    "forward_origin", "forward_date", "forward_from", "forward_from_chat", "forward_from_message_id",
    "forward_sender_name", "forward_signature",
)
MEDIA_EXTENSIONS = {".ogg", ".mp3", ".wav", ".m4a", ".mp4", ".mov", ".webm", ".mkv", ".aac", ".flac"}
TEXT_LIMIT = 1_000_000
SYNC_PROGRESS_INTERVAL = 8
DRIVE_AUTO_SYNC_START_DELAY = 20
DRIVE_AUTO_SYNC_AUTH_LEAD = 5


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
        self.drive_auto_sync_minutes = self.settings.drive_auto_sync_interval_minutes
        try:
            self.zone = ZoneInfo(self.settings.get("TIMEZONE", "Europe/Moscow"))
        except ZoneInfoNotFoundError:
            raise UserError("Укажите TIMEZONE в формате Europe/Moscow.") from None
        self.state = State(self.settings.root / "logs" / "state.sqlite3")
        self.archive = MeetingArchive(self.settings.root)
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
        router.message.register(self.mode, Command("mode"))
        router.message.register(self.clear, Command("clear"))
        router.message.register(self.sync_drive, Command("sync"))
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
        if self.state.mode(message.from_user.id) == "consultant":
            await message.answer("Пришлите вопрос текстом или голосовым сообщением. Справка в /help.")
        else:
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

    async def mode(self, message: Message) -> None:
        selected = MODES[self.state.mode(message.from_user.id)]
        choices = [(label, f"choose:mode:{mode}") for mode, label in MODES.items()]
        await message.answer(f"Текущий режим: {selected}. Выберите режим.", reply_markup=keyboard(choices))

    async def clear(self, message: Message) -> None:
        project_id, _ = self.selection(message.from_user.id)
        self.runtime.consultant.clear(message.from_user.id, project_id)
        await message.answer("История диалога активного проекта очищена.")

    async def auto_sync_drive(self) -> None:
        if not self.drive_auto_sync_minutes or not self.runtime.google.connected:
            return
        interval = self.drive_auto_sync_minutes * 60
        scheduled_at = monotonic() + DRIVE_AUTO_SYNC_START_DELAY
        while True:
            await asyncio.sleep(max(0, scheduled_at - DRIVE_AUTO_SYNC_AUTH_LEAD - monotonic()))
            project_ids = await asyncio.to_thread(lambda: {self.selection(user_id)[0] for user_id in self.allowed})
            for project_id in sorted(project_ids):
                project = self.settings.projects[project_id]
                if project.has_drive_sources:
                    try:
                        await self.runtime.retriever.check_drive(project_id, project, scheduled_at=scheduled_at)
                    except Exception as exc:
                        logger.warning("Фоновая проверка Google Drive не завершилась (%s).", type(exc).__name__)
            scheduled_at = max(monotonic(), scheduled_at + interval)

    async def sync_drive(self, message: Message) -> None:
        project_id, _ = self.selection(message.from_user.id)
        project = self.settings.projects[project_id]
        progress_message = await message.answer("Начинаю синхронизацию Google Drive.")
        started_at = monotonic()
        stage = "Подключаюсь к Google Drive."

        def on_progress(text: str) -> None:
            nonlocal stage
            stage = editorial(" ".join(text.split()))

        async def edit(text: str) -> bool:
            if not isinstance(progress_message, Message):
                return False
            try:
                async with asyncio.timeout(8):
                    await progress_message.edit_text(text)
                return True
            except (TelegramAPIError, TimeoutError):
                return False

        async def show_progress() -> None:
            while True:
                await asyncio.sleep(SYNC_PROGRESS_INTERVAL)
                elapsed = int(monotonic() - started_at)
                await edit(f"Синхронизация Google Drive. Прошло {elapsed} с.\n{stage[:2000]}")

        progress_task = asyncio.create_task(show_progress())
        attachment = None
        try:
            result = await self.runtime.retriever.sync_drive(project_id, project, on_progress=on_progress)
        except UserError as exc:
            final = editorial(str(exc))
        except Exception as exc:
            logger.error("Сбой синхронизации Drive: %s", type(exc).__name__)
            final = "Не удалось завершить синхронизацию. Ход обработки записан в logs/drive_sync.log."
        else:
            summary = (f"Индекс Google Drive обновлен. Загружено файлов: {result.indexed}.\n"
                       f"Пропущено: {len(result.skipped)}.")
            if result.vectors is not None:
                summary += f"\nВекторов в индексе: {result.vectors}."
            lines = [summary, *(f"- {editorial(name)}: {editorial(reason)}" for name, reason in result.skipped)]
            report = "\n".join(lines)
            if len(split_messages(report, 3500)) > 1:
                final = summary + "\nСписок пропущенных файлов в отчете."
                attachment = BufferedInputFile(report.encode("utf-8"), "sync-report.txt")
            else:
                final = report
        finally:
            progress_task.cancel()
            await asyncio.gather(progress_task, return_exceptions=True)
        if not await edit(final):
            await message.answer(final)
        if attachment is not None:
            await message.answer_document(attachment)

    def set_choice(self, user_id: int, key: str, value: str) -> str:
        if key == "mode" and value in MODES:
            self.state.set_mode(user_id, value)
            return f"Активный режим: {MODES[value]}."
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
        (count, synced), checked = await asyncio.gather(
            self.runtime.retriever.drive_status(project_id, project),
            self.runtime.retriever.drive_last_checked(project_id, project),
        )
        synced_text = synced.astimezone(self.zone).strftime("%d.%m.%Y %H:%M:%S") if synced else "еще не было"
        checked_text = checked.astimezone(self.zone).strftime("%d.%m.%Y %H:%M:%S") if checked else "еще не было"
        if self.drive_auto_sync_minutes == 0:
            auto_sync = "отключена (0 мин)"
        elif not self.runtime.google.connected or not project.has_drive_sources:
            auto_sync = f"каждые {self.drive_auto_sync_minutes} мин. Drive не настроен"
        else:
            auto_sync = f"каждые {self.drive_auto_sync_minutes} мин"
        langfuse = "настроен и локальный журнал включен" if self.runtime.telemetry.cloud else "локальный JSON-журнал"
        await message.answer("\n".join([
            f"Активный проект: {project_id} - {editorial(project.title)}",
            f"Режим: {MODES[self.state.mode(message.from_user.id)]}",
            f"Модель: {editorial(model.name or alias)}",
            f"RAG: {self.runtime.retriever.mode}",
            f"Локальная база: {project.knowledge_dir}",
            f"Google API: {'сервисный аккаунт настроен' if self.runtime.google.connected else 'локальный режим'}",
            f"Google Docs: {'настроен' if docs else 'локальный справочник'}",
            f"Google Sheets: {'настроен' if sheets else 'локальный CSV'}",
            f"Google Drive: файлов в индексе - {count}",
            f"Автосинхронизация Drive: {auto_sync}. Последняя проверка: {checked_text}. "
            f"Последнее обновление индекса: {synced_text}.",
            f"Langfuse: {langfuse}",
        ]))

    async def text(self, message: Message, bot: Bot) -> None:
        transcript = message.text
        if transcript.startswith("/"):
            await self.unsupported(message)
            return
        mode = self.state.mode(message.from_user.id)
        if mode == "auto":
            try:
                link = parse_drive_link(transcript)
            except UserError as exc:
                await message.answer(str(exc))
                return
            if not meeting_text(transcript, drive=link is not None):
                mode = "consultant"
        if mode == "consultant":
            await self.consult(bot, message.from_user.id, message.chat.id, transcript)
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
        mode = self.state.mode(message.from_user.id)
        consultant = mode == "consultant"
        if mode == "auto" and message.voice is not None and message.voice.duration <= 60:
            forwarded = message.is_automatic_forward or any(
                getattr(message, field, None) is not None for field in FORWARD_FIELDS
            )
            consultant = not forwarded
        if consultant and message.voice is None:
            await self.unsupported(message)
            return
        media = message.voice or message.audio or message.video or message.video_note or message.document
        suffix = Path(getattr(media, "file_name", None) or "").suffix.lower()
        file_limit = TEXT_LIMIT if suffix in {".txt", ".md"} else TELEGRAM_LIMIT
        if message.document and suffix not in MEDIA_EXTENSIONS | {".txt", ".md"}:
            await message.answer("Формат файла не поддерживается. Доступные входы указаны в /help.")
            return
        if media.file_size is not None and media.file_size > file_limit:
            text = ("Голосовое сообщение больше 20 МБ. Пришлите вопрос текстом."
                    if consultant else "Файл слишком большой. Для медиа пришлите ссылку Google Drive.")
            await message.answer(text)
            return

        async def load(folder: Path) -> str:
            target = folder / "telegram_media"
            try:
                await bot.download(media, destination=target, timeout=90)
            except TelegramAPIError:
                text = ("Не удалось скачать голосовое сообщение. Пришлите вопрос текстом."
                        if consultant else "Не удалось скачать вложение. Для медиа можно использовать Google Drive.")
                raise UserError(text) from None
            if target.stat().st_size > file_limit:
                raise UserError("Файл превышает допустимый размер.")
            if suffix in {".txt", ".md"}:
                try:
                    return target.read_text(encoding="utf-8-sig")
                except UnicodeError:
                    raise UserError("Сохраните текстовый файл в UTF-8.") from None
            return await self.runtime.stt.transcribe(target)

        if consultant:
            await self.consult(bot, message.from_user.id, message.chat.id, load)
        else:
            await self.process(bot, message.from_user.id, message.chat.id, load, "Вложение Telegram")

    async def consult(
        self, bot: Bot, user_id: int, chat_id: int, query: str | Callable[[Path], Awaitable[str]],
    ) -> None:
        if user_id in self.active:
            await bot.send_message(chat_id, "Предыдущий запрос еще обрабатывается.")
            return
        self.active.add(user_id)
        try:
            project_id, alias = self.selection(user_id)
            project, model = self.settings.projects[project_id], self.settings.model(alias)
            draft_shown = False

            async def show_draft(draft: TaskDraft, question: str) -> None:
                nonlocal draft_shown
                await self.send_task_draft(bot, user_id, chat_id, project_id, project, draft, question)
                draft_shown = True

            async with self.capacity:
                if isinstance(query, str):
                    answer = await self.runtime.consultant.answer(
                        user_id, project_id, project, model, query, on_proposal=show_draft,
                    )
                else:
                    directory = self.settings.root / "recordings"
                    directory.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(prefix="question-", dir=directory) as folder:
                        async with self.runtime.telemetry.run("Голосовой вопрос консультанта"):
                            question = await query(Path(folder))
                            answer = await self.runtime.consultant.answer(
                                user_id, project_id, project, model, question, on_proposal=show_draft,
                            )
            if answer and not draft_shown:
                for part in split_messages(answer):
                    await bot.send_message(chat_id, part)
        except UserError as exc:
            await bot.send_message(chat_id, str(exc))
        except TelegramAPIError:
            raise
        except Exception as exc:
            logger.error("Сбой консультанта: %s", type(exc).__name__)
            await bot.send_message(chat_id, "Не удалось ответить на вопрос. Попробуйте еще раз.")
        finally:
            self.active.discard(user_id)

    async def send_task_draft(
        self, bot: Bot, user_id: int, chat_id: int, project_id: str, project: Project, draft: TaskDraft, question: str,
    ) -> None:
        title = editorial(draft.title.strip())
        details = editorial((draft.details or "").strip())
        owner = editorial((draft.owner or "").strip()) or None
        deadline = editorial((draft.deadline or "").strip()) or None
        task = MeetingTask(task=f"{title}\n{details}" if details else title, owner=owner, deadline=deadline,
                           quote=question[:1600], status="needs_clarification")
        approval = self.state.create(user_id, chat_id, project_id, datetime.now(self.zone).date(), [task])
        destination = "Google Sheets" if self.runtime.google.has_sheet(project) else "локальный CSV"
        lines = ["Черновик задачи", f"Задача: {title}", f"Ответственный: {owner or 'не указан'}",
                 f"Срок: {deadline or 'не указан'}"]
        if details:
            lines.append(f"Детали: {details}")
        lines.append(f"Место записи после подтверждения: {destination}.")
        await bot.send_message(chat_id, "\n".join(lines), reply_markup=keyboard([
            ("Подтвердить запись", f"approve:save:{approval}"),
            ("Отмена", f"approve:cancel:{approval}"),
        ]))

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
                        report = await self.runtime.pipeline.analyze(transcript, project, model, project_id=project_id)
                        try:
                            await asyncio.to_thread(self.archive.save, project_id, user_id, datetime.now(self.zone), transcript)
                        except (OSError, UserError):
                            logger.warning("Не удалось добавить транскрипт в локальный архив.")
            for part in split_messages(render(report, project.title)):
                await bot.send_message(chat_id, part)
            await bot.send_document(chat_id, BufferedInputFile(transcript.encode("utf-8"), "transcript.txt"),
                                    caption="Полный транскрипт")
            if report.tasks:
                approval = self.state.create(user_id, chat_id, project_id, datetime.now(self.zone).date(), report.tasks)
                prompt = "Сохранить задачи этого разбора?"
                if not self.runtime.google.has_sheet(project):
                    if project_id == "demo":
                        prompt += "\nВ демо-режиме задачи попадут в локальный файл logs/saved_tasks.csv."
                    else:
                        prompt += ("\nGoogle Таблица для проекта не подключена - задачи сохранятся "
                                   "в локальный файл logs/saved_tasks.csv.")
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
    log_directory = settings.root / "logs"
    try:
        log_directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_directory / "drive_sync.log", maxBytes=2_000_000,
                                      backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        drive_log = logging.getLogger("src.drive_files")
        drive_log.addHandler(handler)
        drive_log.setLevel(logging.INFO)
        drive_log.propagate = False
    except OSError:
        logger.warning("Не удалось открыть локальный журнал синхронизации.")
    runtime = Runtime.build(settings, rate_limit_retries=1)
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
                BotCommand(command="mode", description="Переключить режим"),
                BotCommand(command="clear", description="Очистить историю диалога"),
                BotCommand(command="sync", description="Обновить базу из Google Drive"),
                BotCommand(command="status", description="Настройки и подключения"),
            ])
            inbox = asyncio.create_task(meeting_bot.consume_inbox(bot))
            auto_sync = asyncio.create_task(meeting_bot.auto_sync_drive())
            logger.warning("Бот запущен. Ожидаю сообщения.")
            try:
                await dispatcher.start_polling(bot, close_bot_session=False, tasks_concurrency_limit=30)
            finally:
                inbox.cancel()
                auto_sync.cancel()
                await asyncio.gather(inbox, auto_sync, return_exceptions=True)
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
