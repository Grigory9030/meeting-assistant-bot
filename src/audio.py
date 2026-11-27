import asyncio
from collections.abc import Iterator
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

from openai import APIError, AsyncOpenAI

from .config import Settings, UserError
from .telemetry import Telemetry


CHUNK_LIMIT = 18_000_000
TELEGRAM_LIMIT = 20_000_000
OVERLAP_SECONDS = 5
SAMPLE_RATE = 16000
WORD = re.compile(r"\w+", re.UNICODE)


def run_ffmpeg(settings: Settings, args: list[str]) -> None:
    executable = settings.get("FFMPEG_PATH", "ffmpeg")
    if not shutil.which(executable):
        raise UserError("FFmpeg не найден. Добавьте его в PATH или задайте FFMPEG_PATH.")
    try:
        result = subprocess.run(
            [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise UserError("Не удалось запустить FFmpeg или истекло время обработки.") from None
    if result.returncode:
        raise UserError("FFmpeg не смог обработать файл. Проверьте формат и наличие аудиодорожки.")


def normalize_audio(source: Path, target: Path, settings: Settings) -> None:
    limit = settings.integer("MAX_AUDIO_HOURS", 4, 1, 12) * 3600
    run_ffmpeg(settings, [
        "-protocol_whitelist", "file",
        "-format_whitelist", "ogg,mp3,wav,mov,matroska,webm,aac,flac,mpegts,avi",
        "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-t", str(limit + 1), str(target),
    ])
    with wave.open(str(target), "rb") as audio:
        if audio.getnframes() > limit * audio.getframerate():
            raise UserError(f"Запись длиннее допустимого предела в {limit // 3600} ч.")


def split_wav(
    source: Path, folder: Path, limit: int = CHUNK_LIMIT, overlap: int = OVERLAP_SECONDS,
) -> Iterator[Path]:
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
        frame_bytes = audio.getnchannels() * audio.getsampwidth()
        max_frames, overlap_frames = (limit - 44) // frame_bytes, rate * overlap
        if max_frames <= overlap_frames or overlap < 0:
            raise ValueError("Лимит фрагмента должен вмещать перекрытие.")
        for index, start in enumerate(range(0, audio.getnframes(), max_frames - overlap_frames)):
            path = folder / f"chunk_{index:03}.wav"
            audio.setpos(start)
            frames = audio.readframes(max_frames)
            with wave.open(str(path), "wb") as target:
                (channels, sample_width, rate, *_) = audio.getparams()
                target.setnchannels(channels)
                target.setsampwidth(sample_width)
                target.setframerate(rate)
                target.writeframes(frames)
            if path.stat().st_size > limit:
                raise UserError("Аудиофрагмент превышает допустимый размер.")
            yield path
            if start + max_frames >= audio.getnframes():
                break


def join_transcripts(left: str, right: str) -> str:
    if not left or not right:
        return left or right
    tail = list(WORD.finditer(left))[-28:]
    head = list(WORD.finditer(right))[:28]
    suffix = [word.group().casefold() for word in tail]
    prefix = [word.group().casefold() for word in head]
    for length in range(min(len(tail), len(head)), 2, -1):
        if suffix[-length:] == prefix[:length]:
            remainder = right[head[length - 1].end():]
            if not WORD.search(remainder):
                return left
            return left[:tail[-1].end()] + remainder
    return left + "\n" + right


def prepare_chunks(source: Path, folder: Path, settings: Settings) -> list[Path]:
    normalized = folder / "normalized.wav"
    normalize_audio(source, normalized, settings)
    files = list(split_wav(normalized, folder))
    normalized.unlink()
    return files


class Transcriber:
    def __init__(self, settings: Settings, telemetry: Telemetry):
        self.settings, self.telemetry = settings, telemetry

    async def transcribe(self, source: Path) -> str:
        key = self.settings.get("GROQ_API_KEY")
        if not key:
            raise UserError("Для распознавания аудио заполните GROQ_API_KEY в .env.")
        model = self.settings.get("GROQ_STT_MODEL", "whisper-large-v3-turbo")
        language = self.settings.get("GROQ_STT_LANGUAGE", "ru")
        folder = self.settings.root / "recordings"
        folder.mkdir(parents=True, exist_ok=True)
        with self.telemetry.span("Транскрибация", model=model) as event:
            with TemporaryDirectory(prefix="stt-", dir=folder) as temp:
                with self.telemetry.span("FFmpeg и нарезка") as conversion:
                    worker = asyncio.create_task(asyncio.to_thread(prepare_chunks, source, Path(temp), self.settings))
                    try:
                        chunks = await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        await asyncio.gather(worker, return_exceptions=True)
                        raise
                    conversion["фрагменты"] = len(chunks)
                transcript = ""
                async with AsyncOpenAI(
                    api_key=key, base_url="https://api.groq.com/openai/v1",
                    timeout=180.0, max_retries=1,
                ) as client:
                    for index, path in enumerate(chunks, start=1):
                        with self.telemetry.span("Groq STT", model=model, kind="generation", фрагмент=index) as chunk:
                            try:
                                with path.open("rb") as audio:
                                    options = {"language": language} if language != "auto" else {}
                                    result = await client.audio.transcriptions.create(
                                        model=model, file=audio, temperature=0, **options,
                                    )
                            except APIError as exc:
                                chunk["ошибка_api"] = type(exc).__name__
                                raise UserError("Groq не распознал фрагмент. Проверьте ключ и лимиты.") from None
                            usage = getattr(result, "usage", None)
                            if usage and getattr(usage, "type", None) == "tokens":
                                chunk["токены"] = {
                                    "input": usage.input_tokens, "output": usage.output_tokens,
                                    "total": usage.total_tokens,
                                }
                            transcript = join_transcripts(transcript, result.text.strip())
                if not transcript.strip():
                    raise UserError("Речь в записи не распознана.")
                event["фрагменты"] = len(chunks)
                return transcript
