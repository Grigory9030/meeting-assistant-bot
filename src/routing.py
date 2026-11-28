from dataclasses import dataclass
import re

from .web import external_links


TIMECODE = r"\[?(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[,.]\d+)?\]?"
TRANSCRIPT = re.compile(
    rf"^\s*(?:транскрипт|расшифровка(?: встречи| созвона)?|transcript)\s*[:\n]"
    rf"|(?m:^\s*{TIMECODE}\s*[-|:]?\s*[а-яa-z])"
    rf"|(?m:^\s*{TIMECODE}\s*-->\s*{TIMECODE})",
    re.IGNORECASE,
)
SPEAKER = re.compile(r"(?m)^\s*(?:спикер|участник|speaker)\s+\d+\s*:", re.IGNORECASE)
PROJECT = re.compile(
    r"\b(?:у нас|наш\w*|(?:мой|моя|мои|моим|моей|моем|моих)\b|в базе|баз[аеуы] знаний|"
    r"активн\w* проект\w*|по проекту|в проекте|в протоколе|из (?:наших )?(?:файлов|документов|транскриптов)|"
    r"в (?:прошл\w*|последн\w*) (?:созвоне|встрече)|созвон\w*|"
    r"(?:открыт\w*|незакрыт\w*|текущ\w*) задач\w*|"
    r"(?:какие|список) (?:\w+ ){0,2}задач\w*|решили|договорились)\b",
)
WEB = re.compile(
    r"\b(?:новост\w*|свеж\w*|веб-поиск|в интернете|в сети|документаци\w*|"
    r"релиз\w*|тариф\w*|компани\w*|поставщик\w*|инструмент\w*|"
    r"кто (?:основал|возглавляет)|что нов\w*|сколько стоит|цен[ауы]|"
    r"курс (?:валют\w*|доллар\w*|евро|рубл\w*)|погод\w*|"
    r"последн\w* верси\w*|актуальн\w* (?:верси\w*|список|данн\w*|информаци\w*)|"
    r"(?:на сегодня|на этой неделе|за эту неделю|на данный момент))\b",
)
GENERAL = re.compile(
    r"\b(?:sql|excel|python|javascript|vlookup|xlookup|dax|bpmn|объясни\w*|"
    r"придумай\w*|иде[июйя]|сформулируй\w*|шаблон\w*|пример\w*|"
    r"перефразируй\w*|напиши|как (?:работает|сделать|написать|посчитать|выбрать|использовать|сформулировать)|"
    r"чем отличается|что такое|что значит)\b",
)
CLAUSE = re.compile(
    r"[;\n]+|(?<=[.!?])\s+|(?:,?\s+и\s+)(?=(?:найди|проверь|поищи|посмотри|"
    r"сверь|сравни|(?:официальн\w+ )?документаци\w*|новост\w*)\b)",
    re.IGNORECASE,
)


def meeting_text(text: str, *, drive: bool = False) -> bool:
    return drive or len(text.strip()) > 1500 or bool(TRANSCRIPT.search(text)) or len(SPEAKER.findall(text)) >= 2


@dataclass(frozen=True)
class ConsultRoute:
    name: str
    project_query: str = ""
    web_query: str = ""
    links: tuple[str, ...] = ()


def classify_question(question: str) -> ConsultRoute:
    links = external_links(question)
    private, public = [], []
    for part in CLAUSE.split(question):
        part = re.sub(r"^\s*и\s+", "", part, flags=re.IGNORECASE).strip()
        clean = " ".join(part.casefold().replace("ё", "е").split())
        if PROJECT.search(clean):
            private.append(part)
        elif WEB.search(clean) and not external_links(part):
            public.append(part)
    if private and (public or links):
        return ConsultRoute("RAG+web", " ".join(private), " ".join(public), links)
    if private:
        return ConsultRoute("RAG", question)
    if public or links:
        return ConsultRoute("web", web_query=" ".join(public), links=links)
    if GENERAL.search(question.casefold()):
        return ConsultRoute("general")
    return ConsultRoute("RAG", question)
