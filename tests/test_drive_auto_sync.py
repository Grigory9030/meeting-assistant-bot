import asyncio
from datetime import datetime, timezone
from threading import Event
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot import MeetingBot
from src.config import Project, Settings
from src.drive_files import DriveDocument, DriveDownload, DriveInventory
from src.private_store import write_private_json
from src.rag import DriveCheck, DriveIndex, Retriever
from src.telemetry import Telemetry


PROJECT_ID = "demo"
PROJECT = Project(title="Учебный проект", knowledge_dir="demo_data", google_drive_folder_id="training")
OLD_TIME = "2026-10-01T09:00:00Z"
NEW_TIME = "2026-10-01T10:00:00Z"


def inventory(*entries):
    return DriveInventory({
        identifier: (name, {"id": identifier, "name": name, "mimeType": "text/plain", "modifiedTime": modified})
        for identifier, name, modified in entries
    }, [])


ORIGINAL = ("file-one", "Инструкция.txt", OLD_TIME)


def download(snapshot):
    return DriveDownload([
        DriveDocument(identifier, label, f"Текст документа {identifier}")
        for identifier, (label, _) in snapshot.files.items()
    ], [], snapshot.manifest())


@pytest.fixture
def drive(tmp_path):
    settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10,20"}, {PROJECT_ID: PROJECT})
    google = MagicMock()
    google.connected = True
    google.has_sheet.return_value = False
    telemetry = Telemetry(settings)
    vectors = MagicMock()
    vectors.rebuild.return_value = 1
    snapshot = inventory(ORIGINAL)
    google.drive_inventory.return_value = snapshot
    google.drive_documents.side_effect = (
        lambda _project, *, progress, inventory: download(snapshot if inventory is None else inventory)
    )
    retriever = Retriever(settings, google, telemetry, vectors=vectors)
    return settings, google, telemetry, retriever, vectors


def test_unchanged_drive_updates_only_check_time_and_manual_sync_still_forces_refresh(drive):
    _, google, telemetry, retriever, vectors = drive

    async def run():
        await retriever.sync_drive(PROJECT_ID, PROJECT)
        before = await retriever.drive_status(PROJECT_ID, PROJECT)
        cached_path = retriever._drive_index_path(PROJECT_ID)
        before_bytes = cached_path.read_bytes()
        assert await retriever.drive_last_checked(PROJECT_ID, PROJECT) is None
        assert await retriever.check_drive(PROJECT_ID, PROJECT) is None
        assert cached_path.read_bytes() == before_bytes
        assert await retriever.drive_status(PROJECT_ID, PROJECT) == before
        assert await retriever.drive_last_checked(PROJECT_ID, PROJECT) is not None
        google.drive_documents.assert_called_once()
        vectors.rebuild.assert_called_once()
        assert '"изменения": false' in telemetry.path.read_text(encoding="utf-8")
        await retriever.sync_drive(PROJECT_ID, PROJECT)
        assert google.drive_documents.call_count == vectors.rebuild.call_count == 2

    asyncio.run(run())


def test_background_initializes_manifest_for_existing_cache(drive):
    _, google, _, retriever, _ = drive
    index_path = retriever._drive_index_path(PROJECT_ID)
    write_private_json(index_path, {
        "source_key": retriever._source_key(PROJECT), "synced_at": OLD_TIME, "files": [],
    })

    async def run():
        assert retriever._read_drive_index(PROJECT_ID, PROJECT).manifest is None
        result = await retriever.check_drive(PROJECT_ID, PROJECT)
        assert result is not None and result.indexed == 1
        assert await retriever.check_drive(PROJECT_ID, PROJECT) is None
        google.drive_documents.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize("entries", [
    (("file-one", "Инструкция.txt", NEW_TIME),),
    (ORIGINAL, ("file-two", "Памятка.txt", OLD_TIME)),
    (),
    (("file-one", "Справочник.txt", OLD_TIME),),
])
def test_changed_manifest_triggers_download_and_vectors(drive, entries):
    _, google, _, retriever, vectors = drive
    changed = inventory(*entries)

    async def run():
        await retriever.sync_drive(PROJECT_ID, PROJECT)
        google.drive_inventory.return_value = changed
        updated = await retriever.check_drive(PROJECT_ID, PROJECT)
        assert updated is not None and updated.indexed == len(entries)
        assert google.drive_documents.call_args.kwargs["inventory"] is changed
        assert google.drive_documents.call_count == vectors.rebuild.call_count == 2
        index = retriever._read_drive_index(PROJECT_ID, PROJECT)
        assert index.manifest == changed.manifest()
        assert {file.file_id for file in index.files} == {item[0] for item in entries}
        assert await retriever.check_drive(PROJECT_ID, PROJECT) is None

    asyncio.run(run())


def test_manual_and_auto_sync_share_the_project_lock(drive):
    _, google, _, retriever, _ = drive
    entered, release = Event(), Event()
    snapshot = inventory(ORIGINAL)

    def wait_for_check(*_args, **_kwargs):
        entered.set()
        assert release.wait(3)
        return snapshot

    async def run():
        await retriever.sync_drive(PROJECT_ID, PROJECT)
        google.drive_inventory.side_effect = wait_for_check
        automatic = asyncio.create_task(retriever.check_drive(PROJECT_ID, PROJECT))
        assert await asyncio.to_thread(entered.wait, 2)
        progress = []
        manual = asyncio.create_task(retriever.sync_drive(PROJECT_ID, PROJECT, on_progress=progress.append))
        try:
            await asyncio.sleep(0)
            assert not manual.done()
            assert progress == ["Ожидаю завершения фоновой проверки Google Drive."]
            google.drive_documents.assert_called_once()
            assert await asyncio.wait_for(retriever.drive_status(PROJECT_ID, PROJECT), timeout=0.5)
            assert await retriever.check_drive(PROJECT_ID, PROJECT) is None
            google.drive_inventory.assert_called_once()
        finally:
            release.set()
            await automatic
            await manual
        assert google.drive_documents.call_count == 2
        assert google.drive_documents.call_args.kwargs["inventory"] is None

    asyncio.run(run())


def test_zero_interval_disables_metadata_checks_and_the_background_loop(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {"DRIVE_AUTO_SYNC_INTERVAL_MINUTES": "0"}, {PROJECT_ID: PROJECT})
    runtime = MagicMock(settings=settings)
    runtime.google.connected = True
    runtime.retriever = Retriever(settings, runtime.google, Telemetry(settings))
    app = MeetingBot(runtime)
    sleep = AsyncMock()
    monkeypatch.setattr("src.bot.asyncio.sleep", sleep)

    async def run():
        assert app.drive_auto_sync_minutes == 0
        assert await runtime.retriever.check_drive(PROJECT_ID, PROJECT) is None
        await app.auto_sync_drive()
        runtime.google.drive_inventory.assert_not_called()
        sleep.assert_not_awaited()

    asyncio.run(run())


def test_background_cycle_waits_and_checks_shared_selected_project_once(drive, monkeypatch):
    settings, google, telemetry, _, _ = drive
    selected = PROJECT.model_copy(update={"title": "Дополнительная база"})
    settings = Settings(settings.root, {**settings.values, "DRIVE_AUTO_SYNC_INTERVAL_MINUTES": "2"},
                        {PROJECT_ID: PROJECT, "training": selected})
    runtime = MagicMock(settings=settings, google=google, telemetry=telemetry)
    runtime.retriever.check_drive = AsyncMock()
    app = MeetingBot(runtime)
    for user_id in app.allowed:
        app.state.set_preference(user_id, "project_id", "training")
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError])
    monkeypatch.setattr("src.bot.asyncio.sleep", sleep)
    monkeypatch.setattr("src.bot.monotonic", lambda: 10)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app.auto_sync_drive())
    assert [call.args[0] for call in sleep.await_args_list] == [15, 135]
    runtime.retriever.check_drive.assert_awaited_once_with("training", selected, scheduled_at=30)


def test_auto_check_prepares_access_and_waits_for_scheduled_time(drive, monkeypatch):
    _, google, _, retriever, _ = drive
    snapshot = inventory(ORIGINAL)
    order = []

    async def sleep(seconds):
        order.append(("sleep", seconds))

    def list_metadata(_project, *, progress):
        order.append(("metadata", None))
        return snapshot

    monkeypatch.setattr("src.rag.monotonic", lambda: 10)
    monkeypatch.setattr("src.rag.asyncio.sleep", sleep)
    google.prepare_drive_access.side_effect = lambda timeout: order.append(("auth", timeout))
    google.drive_inventory.side_effect = list_metadata

    async def run():
        await retriever.sync_drive(PROJECT_ID, PROJECT)
        assert await retriever.check_drive(PROJECT_ID, PROJECT, scheduled_at=15) is None

    asyncio.run(run())
    assert order == [("auth", 5), ("sleep", 5), ("metadata", None)]


def test_status_displays_interval_and_distinct_check_and_update_times(drive):
    settings, google, telemetry, retriever, _ = drive
    runtime = MagicMock(settings=settings, google=google, telemetry=telemetry, retriever=retriever)
    app = MeetingBot(runtime)
    source_key = retriever._source_key(PROJECT)
    indexed = datetime(2026, 10, 1, 9, 13, tzinfo=timezone.utc)
    checked = datetime(2026, 10, 1, 10, 20, tzinfo=timezone.utc)
    index = DriveIndex(source_key=source_key, synced_at=indexed, files=[], manifest={})
    check = DriveCheck(source_key=source_key, checked_at=checked)
    write_private_json(retriever._drive_index_path(PROJECT_ID), index.model_dump(mode="json"))
    write_private_json(retriever._drive_check_path(PROJECT_ID), check.model_dump(mode="json"))
    message = MagicMock()
    message.from_user.id = 10
    message.answer = AsyncMock()

    asyncio.run(app.status(message))
    response = message.answer.await_args.args[0]
    assert ("Автосинхронизация Drive: каждые 60 мин. Последняя проверка: 01.10.2026 13:20:00. "
            "Последнее обновление индекса: 01.10.2026 12:13:00.") in response
