import asyncio
from io import BytesIO
import json
from threading import Event
from unittest.mock import MagicMock

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from src.config import Project, Settings, UserError
from src.drive_files import (
    FOLDER, GOOGLE_DOC, GOOGLE_SHEET, DriveDocument, DriveDownload, child_files, collect_drive_documents,
    download_file, extract_file, scan_drive_files,
)
from src.google_sync import GoogleWorkspace
from src.rag import IndexedFile, Retriever
from src.telemetry import Telemetry


def word_bytes():
    document = Document()
    document.add_paragraph("Регламент работы")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Срок"
    table.rows[0].cells[1].text = "Среда"
    with BytesIO() as stream:
        document.save(stream)
        return stream.getvalue()


def pdf_bytes():
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 30 100 Td (PDF policy) Tj ET")
    page[NameObject("/Contents")] = content
    with BytesIO() as stream:
        writer.write(stream)
        return stream.getvalue()


def test_binary_parsing_keeps_text_tables_and_pdf_pages():
    assert extract_file(word_bytes(), ".docx") == "Регламент работы\nСрок | Среда"
    assert extract_file(pdf_bytes(), ".pdf") == "PDF policy"
    assert extract_file("Режим UTF-16".encode("utf-16"), ".txt") == "Режим UTF-16"


def item(key, name, mime="application/octet-stream"):
    return {"id": key, "name": name, "mimeType": mime}


def test_drive_settings_keep_dotenv_sources_in_demo(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_DRIVE_FOLDER_ID", raising=False)
    monkeypatch.delenv("GOOGLE_DRIVE_FILE_IDS", raising=False)
    (tmp_path / ".env").write_text("GOOGLE_DRIVE_FOLDER_ID=demo_folder\nGOOGLE_DRIVE_FILE_IDS=first, second\n")
    private = tmp_path / "private_data"
    private.mkdir()
    (private / "projects.json").write_text(json.dumps({
        "work": {"title": "Рабочий", "knowledge_dir": "private_data/work",
                 "google_drive_folder_id": "", "google_drive_file_ids": ["work_file"]},
    }), encoding="utf-8")
    projects = Settings.load(tmp_path).projects
    assert projects["demo"].google_drive_folder_id == "demo_folder"
    assert projects["demo"].google_drive_file_ids == ("first", "second")
    assert projects["work"].google_drive_folder_id is None
    assert projects["work"].google_drive_file_ids == ("work_file",)


def test_drive_listing_exports_pagination_and_depth(monkeypatch):
    api = MagicMock()
    folders = {
        ("root", None): {"files": [item("nested", "Первый уровень", FOLDER), item("plain", "инструкция.txt")],
                         "nextPageToken": "page2"},
        ("root", "page2"): {"files": [item("doc", "Правила", GOOGLE_DOC), item("sheet", "График", GOOGLE_SHEET),
                                      item("video", "запись.mp4", "video/mp4")]},
        ("nested", None): {"files": [item("second", "Второй уровень", FOLDER), item("word", "чеклист.docx")]},
        ("second", None): {"files": [item("third", "Третий уровень", FOLDER), item("pdf", "справка.pdf")]},
    }

    def list_files(**kwargs):
        folder_id = kwargs["q"].split("'")[1]
        return MagicMock(execute=MagicMock(return_value=folders[(folder_id, kwargs["pageToken"])]))

    def get_file(**kwargs):
        key = kwargs["fileId"]
        entry = item("root", "Корень", FOLDER) if key == "root" else item("extra", "шаблон.md")
        return MagicMock(execute=MagicMock(return_value=entry))

    api.list.side_effect = list_files
    api.get.side_effect = get_file
    api.export_media.return_value.execute.return_value = "Текст Google Docs".encode()
    payloads = {"plain": "Простой файл".encode(), "word": word_bytes(),
                "pdf": pdf_bytes(), "extra": b"# Markdown"}
    monkeypatch.setattr("src.drive_files.download_file", lambda _files, key: payloads[key])
    sheets = MagicMock(return_value="Лист: Первый\nПлан | Пятница")
    project = Project(title="Учебная база", knowledge_dir="demo_data", google_drive_folder_id="root",
                      google_drive_file_ids=["doc", "plain", "extra"])
    inventory = scan_drive_files(api, project)
    api.export_media.assert_not_called()
    sheets.assert_not_called()
    assert "modifiedTime" in api.list.call_args.kwargs["fields"]
    docs, skipped = collect_drive_documents(api, project, sheets, inventory=inventory)
    results = {doc.file_id: doc for doc in docs}
    assert set(results) == set(payloads) | {"doc", "sheet"}
    assert results["pdf"].name == "Первый уровень/Второй уровень/справка.pdf"
    assert results["word"].text == "Регламент работы\nСрок | Среда"
    assert results["doc"].text == "Текст Google Docs"
    api.export_media.assert_called_once_with(fileId="doc", mimeType="text/plain")
    sheets.assert_called_once_with("sheet")
    assert {name for name, _ in skipped} == {"Первый уровень/Второй уровень/Третий уровень", "запись.mp4"}
    assert api.list.call_count == 4


@pytest.mark.parametrize("depth, expected_folders", [(0, ["root"]), (2, ["root", "kept"])])
def test_drive_respects_depth_and_case_insensitive_folder_prefixes(depth, expected_folders):
    api = MagicMock()
    root = [
        item("root_doc", "Status", GOOGLE_DOC), item("excluded", "TrainingArchive январь", FOLDER),
        item("kept", "Текущие документы", FOLDER),
    ]
    folders = {"root": root, "kept": [item("nested_doc", "Guide", GOOGLE_DOC)]}

    def list_files(**kwargs):
        folder_id = kwargs["q"].split("'")[1]
        return MagicMock(execute=MagicMock(return_value={"files": folders[folder_id]}))

    api.list.side_effect = list_files
    api.get.return_value.execute.return_value = item("root", "Корень", FOLDER)
    api.export_media.return_value.execute.return_value = "Рабочий документ".encode()
    project = Project(title="Проект", knowledge_dir="private_data/work", google_drive_folder_id="root",
                      drive_max_depth=depth, drive_exclude_folders=[" trainingArchive "])

    inventory = scan_drive_files(api, project, verify_root=False)
    api.get.assert_not_called()
    docs, skipped = collect_drive_documents(api, project, MagicMock(), inventory=inventory)
    assert [call.kwargs["q"].split("'")[1] for call in api.list.call_args_list] == expected_folders
    assert [doc.name for doc in docs] == (["Status"] if depth == 0 else ["Status", "Текущие документы/Guide"])
    assert ("TrainingArchive январь", "папка исключена по префиксу имени") in skipped


def test_empty_metadata_list_requires_visible_root():
    api = MagicMock()
    api.list.return_value.execute.return_value = {"files": []}
    api.get.return_value.execute.return_value = {"trashed": True, "mimeType": FOLDER}
    project = Project(title="Учебная база", knowledge_dir="demo_data", google_drive_folder_id="root")
    with pytest.raises(UserError, match="доступную папку"):
        scan_drive_files(api, project, verify_root=False)
    api.get.assert_called_once_with(fileId="root", fields="mimeType,trashed", supportsAllDrives=True)


def test_sync_refreshes_cache_and_preserves_last_good_index_on_failure(tmp_path, monkeypatch):
    project = Project(title="Рабочая база", knowledge_dir="demo_data", google_drive_folder_id="root")
    settings = Settings(tmp_path, {}, {"demo": project})
    telemetry = Telemetry(settings)
    google = GoogleWorkspace(settings)
    google.credentials = object()
    retriever = Retriever(settings, google, telemetry)
    load = MagicMock(side_effect=[
        DriveDownload([DriveDocument("old", "Памятка.md", "Как оформляется возврат товара")], [], {}),
        UserError("Drive временно недоступен."),
        DriveDownload(
            [DriveDocument("new", "Регламент.txt", "График отгрузки по вторникам")], [("фото.png", "нет текста")], {},
        ),
    ])
    monkeypatch.setattr(google, "drive_documents", load)

    async def run():
        assert await retriever.drive_status("demo", project) == (0, None)
        first = await retriever.sync_drive("demo", project)
        assert first.indexed == 1
        before = await retriever.drive_status("demo", project)
        assert before[0] == 1 and before[1] is not None
        sources = await retriever.documents(project, project_id="demo")
        assert isinstance(sources[0], IndexedFile) and sources[0].chunks
        assert (await retriever.search("возврат товара", sources))[0].source == "Памятка.md"
        with pytest.raises(UserError, match="временно недоступен"):
            await retriever.sync_drive("demo", project)
        assert await retriever.drive_status("demo", project) == before
        replacement = await retriever.sync_drive("demo", project)
        assert replacement.indexed == 1 and len(replacement.skipped) == 1
        entries = await retriever.documents(project, project_id="demo")
        assert [entry.name for entry in entries] == ["Регламент.txt"]
        assert (await retriever.search("график отгрузки", entries))[0].source == "Регламент.txt"
        assert await retriever.documents(project) == []
        different = project.model_copy(update={"google_drive_folder_id": "other"})
        assert await retriever.documents(different, project_id="demo") == []
        root_only = project.model_copy(update={"drive_max_depth": 0})
        assert await retriever.documents(root_only, project_id="demo") == []
        excluded = project.model_copy(update={"drive_exclude_folders": ("Архив",)})
        assert await retriever.documents(excluded, project_id="demo") == []
        google.credentials = None
        assert await retriever.documents(project, project_id="demo") == []

    asyncio.run(run())
    assert (tmp_path / "private_data" / "drive_cache" / "demo" / "index.json").is_file()


def test_workspace_sheets_export_includes_named_tabs(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {}, {})
    google = GoogleWorkspace(settings)
    google.credentials = object()
    tab_a = MagicMock()
    tab_a.title = "План"
    tab_a.get_all_values.return_value = [["Задача", "Срок"], ["Аудит", "Пятница"]]
    tab_b = MagicMock()
    tab_b.title = "Заметки"
    tab_b.get_all_values.return_value = [["Готово"]]
    client = MagicMock()
    client.open_by_key.return_value.worksheets.return_value = [tab_a, tab_b]
    monkeypatch.setattr("src.google_sync.gspread.authorize", lambda _, **kwargs: client)
    rendered = google.read_drive_sheet("sheet")
    assert rendered == "Лист: План\nЗадача | Срок\nАудит | Пятница\n\nЛист: Заметки\nГотово"
    client.set_timeout.assert_called_once_with((5, 15))


def test_drive_stops_repeated_pages_and_empty_download_chunks(monkeypatch):
    files = MagicMock()
    files.list.return_value.execute.return_value = {"files": [], "nextPageToken": "repeat"}
    with pytest.raises(UserError, match="повторил страницу"):
        list(child_files(files, "root"))
    assert files.list.call_count == 2

    downloader = MagicMock()
    downloader.return_value.next_chunk.return_value = None, False
    monkeypatch.setattr("src.drive_files.MediaIoBaseDownload", downloader)
    with pytest.raises(UserError, match="фрагмент без данных"):
        download_file(files, "test")
    downloader.return_value.next_chunk.assert_called_once_with(num_retries=0)


def test_drive_watchdog_preserves_index_when_progress_stops(tmp_path, monkeypatch):
    project = Project(title="Рабочая база", knowledge_dir="demo_data", google_drive_folder_id="root")
    settings = Settings(tmp_path, {"GOOGLE_SYNC_IDLE_TIMEOUT_SECONDS": "1"}, {"demo": project})
    telemetry = Telemetry(settings)
    google = GoogleWorkspace(settings)
    google.credentials = object()
    retriever = Retriever(settings, google, telemetry)
    release = Event()
    entered = []
    updates = []

    def download(_project, *, progress, inventory):
        if not entered:
            entered.append(progress)
            return DriveDownload([DriveDocument("old", "Справочник.md", "Старый индекс")], [], {})
        progress.update("Файл 1/1 - отчет.pdf. Загрузка из Google Drive.")
        release.wait(timeout=5)
        progress.check()
        return DriveDownload([DriveDocument("new", "отчет.pdf", "Новый индекс")], [], {})

    monkeypatch.setattr(google, "drive_documents", download)

    async def run():
        await retriever.sync_drive("demo", project)
        before = await retriever.drive_status("demo", project)
        try:
            with pytest.raises(UserError, match="Последний этап.*отчет"):
                await retriever.sync_drive("demo", project, on_progress=updates.append)
            assert updates == ["Файл 1/1 - отчет.pdf. Загрузка из Google Drive."]
            assert await retriever.drive_status("demo", project) == before
            with pytest.raises(UserError, match="завершает запрос"):
                await retriever.sync_drive("demo", project)
        finally:
            release.set()

    asyncio.run(run())


def test_each_drive_file_reports_progress_and_timeout_is_skipped(monkeypatch):
    api = MagicMock()
    api.get.side_effect = lambda **k: MagicMock(execute=MagicMock(return_value=item(k["fileId"], k["fileId"] + ".pdf")))
    project = Project(title="Проект", knowledge_dir="demo_data", google_drive_file_ids=["slow", "fine"])
    from src.drive_files import DriveProgress

    def download(_files, file_id, on_chunk):
        if file_id == "slow":
            raise TimeoutError()
        payload = pdf_bytes()
        on_chunk(len(payload))
        return payload

    monkeypatch.setattr("src.drive_files.download_file", download)
    progress = []
    docs, skipped = collect_drive_documents(api, project, MagicMock(), DriveProgress(progress.append))
    assert [doc.name for doc in docs] == ["fine.pdf"]
    assert skipped == [("slow.pdf", "истекло время ожидания ответа Google")]
    assert any("Файл 1/2 - slow.pdf" in line and "Загрузка" in line for line in progress)
    assert any("Файл 2/2 - fine.pdf" in line and "Извлечение текста" in line for line in progress)


def test_existing_workspace_sources_keep_document_names(tmp_path, monkeypatch):
    project = Project(title="Рабочий", knowledge_dir="demo_data", google_doc_id="doc", google_sheet_id="sheet")
    settings = Settings(tmp_path, {}, {"demo": project})
    google = GoogleWorkspace(settings)
    google.credentials = object()
    docs = MagicMock()
    docs.__enter__.return_value.documents.return_value.get.return_value.execute.return_value = {
        "title": "Плейбук проекта", "body": {"content": [{"textRun": {"content": "Правила проекта"}}]},
    }
    monkeypatch.setattr(google, "service", lambda *_: docs)
    worksheet = MagicMock()
    worksheet.spreadsheet.title = "План работ"
    worksheet.title = "Задачи"
    worksheet.get_all_values.return_value = [["Задача", "Статус"], ["Проверить отчет", "Открыта"]]
    monkeypatch.setattr(google, "sheet", lambda _: worksheet)
    documents = asyncio.run(google.knowledge(project, Telemetry(settings)))
    assert documents == [
        ("Плейбук проекта", "Правила проекта"),
        ("План работ / Задачи", "Открытая задача: Проверить отчет"),
    ]
