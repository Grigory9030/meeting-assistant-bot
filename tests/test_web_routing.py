import asyncio
from unittest.mock import AsyncMock, MagicMock

from aiogram.types import Message
import httpx
import pytest

from src.bot import MeetingBot
from src.config import Project, Settings
from src.page_text import extract_page_text
from src.routing import classify_question, meeting_text
from src.telemetry import Telemetry
from src.web import WebSearch, public_url, resolved_ips


@pytest.mark.parametrize(("text", "drive", "expected"), [
    ("Вопрос о заметке", False, False),
    ("А" * 1500, False, False),
    ("А" * 1501, False, True),
    ("[00:01:03] Ира: обсудим сроки", False, True),
    ("Транскрипт:\nИра: обсудим сроки", False, True),
    ("Спикер 1: Срок завтра.\nСпикер 2: Согласовали.", False, True),
    ("Ссылка Drive", True, True),
    ("https://example.org/guide", False, False),
])
def test_auto_text_routing(text, drive, expected):
    assert meeting_text(text, drive=drive) is expected


@pytest.mark.parametrize(("key", "attrs", "forward", "expected"), [
    ("voice", {"duration": 60}, {}, "consult"),
    ("voice", {"duration": 61}, {}, "process"),
    (
        "voice", {"duration": 12},
        {"forward_origin": {"type": "hidden_user", "date": 1700000000, "sender_user_name": "Участник"}},
        "process",
    ),
    ("voice", {"duration": 12}, {"forward_date": 1700000000}, "process"),
    ("voice", {"duration": 12}, {"forward_sender_name": "Участник"}, "process"),
    ("audio", {"duration": 20}, {}, "process"),
    ("video", {"duration": 20, "width": 100, "height": 100}, {}, "process"),
    ("video_note", {"duration": 20, "length": 100}, {}, "process"),
    ("document", {"file_name": "короткая расшифровка.txt"}, {}, "process"),
    ("document", {"file_name": "заметки.MD"}, {}, "process"),
])
def test_auto_routes_telegram_attachments(tmp_path, key, attrs, forward, expected):
    runtime = MagicMock()
    runtime.settings = Settings(tmp_path, {"ALLOWED_USER_IDS": "10"}, {
        "demo": Project(title="Проект", knowledge_dir="demo_data"),
    })
    app = MeetingBot(runtime)
    app.consult = AsyncMock()
    app.process = AsyncMock()
    message = Message.model_validate({
        "message_id": 1, "date": 1700000000, "chat": {"id": 10, "type": "private"},
        "from": {"id": 10, "first_name": "Тест", "is_bot": False},
        key: {"file_id": "file", "file_unique_id": "id", "file_size": 20, **attrs},
        **forward,
    })
    asyncio.run(app.attachment(message, MagicMock()))
    getattr(app, expected).assert_awaited_once()
    getattr(app, "process" if expected == "consult" else "consult").assert_not_awaited()


def test_question_routing_keeps_private_search_separate():
    private = "Какие у нас сейчас открытые задачи по учету?"
    public = "найди новости о Python"
    assert classify_question(private).name == "RAG"
    assert classify_question("Найди актуальные данные в нашей базе знаний").name == "RAG"
    assert classify_question("Как написать LEFT JOIN в SQL?").name == "general"
    assert classify_question(public).name == "web"
    route = classify_question(f"{private} И {public}")
    assert route.name == "RAG+web" and route.web_query == public and route.project_query == private


@pytest.mark.parametrize("status", [200, 403])
def test_tavily_then_ddgs_without_exposing_key(tmp_path, monkeypatch, status):
    settings = Settings(tmp_path, {"TAVILY_API_KEY": "test-token"}, {})
    telemetry = Telemetry(settings)
    web = WebSearch(settings, telemetry)
    fallback = MagicMock(return_value=[
        {"href": "https://example.org/free", "title": "Документация", "body": "Бесплатный результат."},
    ])
    monkeypatch.setattr(web, "duckduckgo", fallback)
    client_cls = httpx.AsyncClient

    def handler(request):
        assert request.url == httpx.URL("https://api.tavily.com/search")
        assert request.headers["Authorization"] == "Bearer test-token"
        return httpx.Response(status, json={"results": [
            {"url": "https://example.org/tavily", "title": "Документация", "content": "Результат Tavily."},
        ]})

    monkeypatch.setattr("src.web.httpx.AsyncClient", lambda **kw: client_cls(
        **kw, transport=httpx.MockTransport(handler),
    ))
    results = asyncio.run(web.search("Документация"))
    if status == 200:
        assert [item.url for item in results] == ["https://example.org/tavily"]
        fallback.assert_not_called()
    else:
        assert [item.url for item in results] == ["https://example.org/free"]
        fallback.assert_called_once_with("Документация")
    assert "test-token" not in telemetry.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("url", [
    "file:///c:/secret.txt", "http://localhost/", "http://127.0.0.1/",
    "http://[::1]/", "http://169.254.169.254/metadata", "https://user:pass@example.org/",
    "https://example.org:444/", "https://drive.google.com/file/d/demo1234567/view",
])
def test_reader_blocks_unsafe_urls(url):
    with pytest.raises(ValueError):
        public_url(url)


def test_reader_rejects_dns_answers_with_private_ips(monkeypatch):
    async def run():
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=[
            (2, 1, 6, "", ("93.184.216.34", 443)), (2, 1, 6, "", ("192.168.0.10", 443)),
        ]))
        with pytest.raises(ValueError):
            await resolved_ips(httpx.URL("https://example.org/"))

    asyncio.run(run())


@pytest.mark.parametrize("redirect", [False, True])
def test_reader_pins_ip_and_rechecks_redirects(tmp_path, monkeypatch, redirect):
    settings = Settings(tmp_path, {}, {})
    web = WebSearch(settings, Telemetry(settings))
    monkeypatch.setattr("src.web.resolved_ips", AsyncMock(return_value=["93.184.216.34"]))
    requests = []
    client_cls = httpx.AsyncClient

    def handler(request):
        requests.append(request)
        assert request.url.host == "93.184.216.34"
        assert request.headers["Host"] == "example.org"
        assert request.extensions["sni_hostname"] == "example.org"
        if redirect:
            return httpx.Response(302, headers={"location": "http://127.0.0.1/internal"})
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"},
                              stream=httpx.ByteStream("<script>Скрыть</script><p>Чистый текст</p>".encode()))

    monkeypatch.setattr("src.web.httpx.AsyncClient", lambda **kw: client_cls(
        **kw, transport=httpx.MockTransport(handler),
    ))
    result = asyncio.run(web.read("https://example.org/test"))
    assert len(requests) == 1
    if redirect:
        assert result is None
    else:
        assert result.url == "https://example.org/test"
        assert result.text == "Чистый текст"


def test_reader_prioritizes_article_and_keeps_job_posting_fields(tmp_path, monkeypatch):
    settings = Settings(tmp_path, {}, {})
    web = WebSearch(settings, Telemetry(settings))
    monkeypatch.setattr("src.web.resolved_ips", AsyncMock(return_value=["93.184.216.34"]))
    client_cls = httpx.AsyncClient
    source = """
    <html><head>
      <script type="application/ld+json">{битый JSON}</script>
      <script type="application/ld+json">
        {"@graph": [{"@type":"Organization","name":"Лишнее"},
          {"@type":["JobPosting"],"title":"Редактор","hiringOrganization":{"name":"Учебная студия"},
           "baseSalary":{"currency":"RUB","value":{"minValue":50000,"maxValue":60000,"unitText":"MONTH"}},
           "jobLocationType":"TELECOMMUTE","employmentType":"FULL_TIME"}]}
      </script>
      <style>Лишнее из стилей</style>
    </head><body>
      <header>Лишнее из шапки</header><nav>Лишнее меню</nav>
      <main><div>Пояснение после статьи</div>
        <article><p>Описание вакансии сохранено.</p><aside>Лишний виджет</aside></article>
        <div aria-hidden="true">Лишний скрытый блок</div><script>Лишнее из скрипта</script>
      </main>
      <footer>Лишнее из подвала</footer><div>Лишнее вне основного блока</div>
    </body></html>
    """
    monkeypatch.setattr("src.web.httpx.AsyncClient", lambda **kw: client_cls(
        **kw, transport=httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"},
            stream=httpx.ByteStream(source.encode()),
        )),
    ))
    result = asyncio.run(web.read("https://example.org/vacancy"))
    assert result.text.startswith("Вакансия: Редактор\nКомпания: Учебная студия\n")
    assert "Зарплата: от 50000 до 60000 RUB в месяц" in result.text
    assert "Формат работы: удаленно" in result.text
    assert "Лишн" not in result.text
    assert result.text.index("Описание вакансии") < result.text.index("Пояснение после статьи")


def test_job_summary_keeps_visible_fields_missing_from_schema_and_ignores_widgets():
    source = """
    <script type="application/ld+json">
      {"@type":"JobPosting","title":"Редактор","hiringOrganization":{"name":"Учебная студия"}}
    </script>
    <main><article>
      <div data-qa="vacancy-salary">до 60 000 ₽ на руки</div>
      <div data-qa="work-formats-text">Формат работы: удаленно</div>
      <div>Виджет отзывов Dream Job</div>
      <div data-qa="vacancy-description">Редактировать статьи.<aside>Другой виджет</aside></div>
    </article></main>
    """
    text = extract_page_text(source, 180)
    assert "Компания: Учебная студия" in text and "Зарплата: до 60 000 ₽ на руки" in text
    assert "Формат работы: удаленно" in text and "Редактировать статьи." in text
    assert "виджет" not in text.casefold() and "Dream Job" not in text
    assert len(text) <= 180
