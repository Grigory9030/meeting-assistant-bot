import argparse
import asyncio
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4
import wave

from src.audio import run_ffmpeg
from src.config import Settings, UserError
from src.inbox import Job, enqueue
from src.render import render
from src.runtime import Runtime


BLOCK = 1024


def list_devices(audio) -> None:
    for index in range(audio.get_device_count()):
        device = audio.get_device_info_by_index(index)
        if device["maxInputChannels"]:
            role = "Системный звук" if device.get("isLoopbackDevice") else "Вход"
            print(f'{index}: {role} - {device["name"]}')


class Track:
    def __init__(self, output: wave.Wave_write, channels: int, rate: int):
        self.output = output
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        self.frame_bytes = channels * 2
        self.rate = rate
        self.started = 0.0
        self.error: Exception | None = None

    def write(self, payload: bytes, frame_count: int, timestamp: float) -> None:
        # WASAPI может пропускать пакеты, когда на выходе нет воспроизведения.
        # Вставка тишины по времени сохраняет синхронизацию со второй дорожкой.
        missing = round((timestamp - self.started) * self.rate) - frame_count - self.output.getnframes()
        if missing > self.rate * 0.15:
            silence = bytes(self.rate * self.frame_bytes)
            while missing > 0:
                frames = min(missing, self.rate)
                self.output.writeframesraw(silence[:frames * self.frame_bytes])
                missing -= frames
        self.output.writeframesraw(payload)

    def callback(self, keep_running: int, abort: int):
        def receive(payload, frames, _timing, _status):
            try:
                self.write(payload, frames, perf_counter())
            except Exception as exc:
                self.error = exc
                return None, abort
            return None, keep_running

        return receive


def mix(settings: Settings, paths: list[Path], starts: list[float], result: Path) -> None:
    args = []
    filters = []
    for index, path in enumerate(paths):
        delay = round((starts[index] - min(starts)) * 1000)
        args.extend(["-i", str(path)])
        filters.append(f"[{index}:a]aresample=48000,aformat=channel_layouts=mono,adelay={delay}:all=1[a{index}]")
    filters.append("[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0:normalize=1[mix]")
    run_ffmpeg(settings, [
        *args, "-filter_complex", ";".join(filters), "-map", "[mix]",
        "-c:a", "libopus", "-application", "voip", "-vbr", "off", "-b:a", "32k", str(result),
    ])


def record(settings: Settings, args: argparse.Namespace) -> Path | None:
    if sys.platform != "win32":
        raise UserError("Этот рекордер использует WASAPI и работает на Windows.")
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        raise UserError("Установите зависимости рекордера из requirements.txt.") from None

    folder = settings.root / "recordings"
    name = f"meeting_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    paths = [folder / f"{name}_{role}.wav" for role in ("system", "mic")]
    output = folder / f"{name}.ogg"
    temporary = folder / f"{name}.partial.ogg"
    tracks: list[Track] = []
    try:
        with ExitStack() as stack:
            audio = stack.enter_context(pyaudio.PyAudio())
            if args.list_devices:
                list_devices(audio)
                return None
            folder.mkdir(parents=True, exist_ok=True)
            loopback = (
                audio.get_default_wasapi_loopback() if args.loopback_index is None
                else audio.get_device_info_by_index(args.loopback_index)
            )
            host = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
            mic_index = args.mic_index if args.mic_index is not None else host["defaultInputDevice"]
            if mic_index < 0 and args.mic_index is None:
                mic_index = audio.get_default_input_device_info()["index"]
            microphone = audio.get_device_info_by_index(mic_index)
            if not loopback.get("isLoopbackDevice") or microphone.get("isLoopbackDevice"):
                raise UserError("Выберите устройство WASAPI Loopback и отдельный микрофон.")
            with ExitStack() as capture:
                streams = []
                for device, path, channels in (
                    (loopback, paths[0], int(loopback["maxInputChannels"])),
                    (microphone, paths[1], 1),
                ):
                    rate = int(device["defaultSampleRate"])
                    output_wav = stack.enter_context(wave.open(str(path), "wb"))
                    track = Track(output_wav, channels, rate)
                    tracks.append(track)
                    stream = audio.open(
                        format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
                        input_device_index=int(device["index"]), frames_per_buffer=BLOCK, start=False,
                        stream_callback=track.callback(pyaudio.paContinue, pyaudio.paAbort),
                    )
                    capture.callback(stream.close)
                    streams.append(stream)
                for track, stream in zip(tracks, streams):
                    track.started = perf_counter()
                    stream.start_stream()
                print("Записываю системный звук и микрофон. Нажмите Enter или Ctrl+C для сохранения.")
                try:
                    input()
                except (KeyboardInterrupt, EOFError):
                    print()
            if any(track.error for track in tracks) or not tracks[1].output.getnframes():
                raise UserError("Не удалось записать дорожки. Проверьте устройства и повторите запись.")
            if not tracks[0].output.getnframes():
                tracks[0].output.writeframesraw(bytes(tracks[0].frame_bytes))
        mix(settings, paths, [track.started for track in tracks], temporary)
        temporary.replace(output)
        return output
    except (OSError, ValueError) as exc:
        raise UserError(
            f"Не удалось открыть или прочитать аудиоустройство ({type(exc).__name__}). "
            "Проверьте индексы через --list-devices."
        ) from None
    finally:
        for path in [*paths, temporary]:
            path.unlink(missing_ok=True)


async def run_local(settings: Settings, audio: Path, project_id: str, alias: str) -> None:
    runtime = Runtime.build(settings)
    try:
        async with runtime.telemetry.run("Локальный разбор записи"):
            transcript = await runtime.stt.transcribe(audio)
            project = settings.projects[project_id]
            report = await runtime.pipeline.analyze(transcript, project, settings.model(alias), project_id=project_id)
        text_path = audio.with_suffix(".txt")
        report_path = audio.with_suffix(".md")
        text_path.write_text(transcript, encoding="utf-8")
        report_path.write_text(render(report, project.title) + "\n", encoding="utf-8")
        print(f"Транскрипт: {text_path}\nРазбор: {report_path}")
    finally:
        await runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Запись системного звука и микрофона Windows.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list-devices", action="store_true", help="показать устройства ввода")
    modes.add_argument("--local", action="store_true", help="прогнать запись через локальный пайплайн")
    modes.add_argument("--send", type=int, metavar="USER_ID", help="передать запись боту на этом ПК")
    parser.add_argument("--mic-index", type=int, help="индекс микрофона")
    parser.add_argument("--loopback-index", type=int, help="индекс устройства WASAPI Loopback")
    parser.add_argument("--project", help="ID проекта")
    parser.add_argument("--model", choices=("deepseek", "qwen", "custom"), help="пресет модели")
    args = parser.parse_args()
    try:
        settings = Settings.load()
        if args.project and args.project not in settings.projects:
            raise UserError("Указанного проекта нет в конфигурации.")
        if args.send is not None and args.send not in settings.allowed_users:
            raise UserError("Получатель должен входить в ALLOWED_USER_IDS.")
        alias = args.model or settings.default_model
        if args.local:
            model = settings.model(alias)
            if not (model.key and model.base_url and model.name and settings.get("GROQ_API_KEY")):
                raise UserError("Для локального разбора заполните GROQ_API_KEY и параметры модели.")
        path = record(settings, args)
        if path:
            print(f"Запись сохранена: {path}")
            if args.send is not None:
                enqueue(settings, Job(filename=path.name, user_id=args.send,
                                      project_id=args.project, model_alias=args.model))
                print("Запись в очереди. Запущенный бот пришлет разбор в личный чат.")
            if args.local:
                asyncio.run(run_local(settings, path, args.project or "demo", alias))
        return 0
    except (UserError, OSError) as exc:
        print(str(exc) if isinstance(exc, UserError) else "Не удалось сохранить локальный файл.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
