import json
import re

from lxml import etree, html


NOISE = (
    "//nav | //header | //footer | //aside | //script | //style | //title | //noscript | //svg | "
    "//form | //template | //*[@hidden or @aria-hidden='true' or @role='navigation' or "
    "@role='banner' or @role='contentinfo' or @role='complementary']"
)
PRIMARY = "//*[(self::main or @role='main') and not(ancestor::*[self::main or @role='main'])]"
VACANCY_FIELDS = {
    "Вакансия": "vacancy-title",
    "Компания": "vacancy-company-name",
    "Зарплата": "vacancy-salary",
    "Формат работы": "work-formats-text",
    "График": "work-schedule-by-days-text",
    "Оформление": "vacancy-hiring-formats",
}
FORMATS = {"TELECOMMUTE": "удаленно", "HYBRID": "гибрид", "ONSITE": "на месте"}
SALARY_UNITS = {"HOUR": "в час", "DAY": "в день", "WEEK": "в неделю", "MONTH": "в месяц", "YEAR": "в год"}


def visible_text(node) -> str:
    return " ".join(" ".join(node.itertext()).split())


def job_posting(node, depth: int = 0) -> dict:
    if depth >= 8:
        return {}
    if isinstance(node, list):
        return next((job for child in node if (job := job_posting(child, depth + 1))), {})
    if isinstance(node, dict):
        kinds = node.get("@type")
        kinds = kinds if isinstance(kinds, list) else [kinds]
        if any(isinstance(kind, str) and kind.rsplit("/", 1)[-1] == "JobPosting" for kind in kinds):
            return node
        return job_posting(node.get("@graph"), depth + 1)
    return {}


def schema_text(value) -> str:
    if isinstance(value, str):
        return " ".join(value.split())[:300]
    if type(value) in {int, float}:
        return str(value)
    return ""


def linked_schema(document) -> dict:
    for script in document.xpath("//script[@type]"):
        if script.get("type", "").split(";", 1)[0].strip().lower() != "application/ld+json":
            continue
        try:
            job = job_posting(json.loads(script.text or ""))
        except (ValueError, RecursionError):
            continue
        if job:
            return job
    return {}


def salary_text(value) -> str:
    if not isinstance(value, dict):
        return schema_text(value)
    amount = value.get("value")
    if isinstance(amount, dict):
        minimum, maximum = (schema_text(amount.get(key)) for key in ("minValue", "maxValue"))
        exact = schema_text(amount.get("value"))
        unit = schema_text(amount.get("unitText"))
        if minimum and maximum:
            exact = f"от {minimum} до {maximum}"
        elif minimum or maximum:
            exact = f"от {minimum}" if minimum else f"до {maximum}"
    else:
        exact, unit = schema_text(amount), ""
    return " ".join(part for part in (exact, schema_text(value.get("currency")),
                                      SALARY_UNITS.get(unit.upper(), unit)) if part) if exact else ""


def job_fields(job: dict) -> dict[str, str]:
    organization = job.get("hiringOrganization")
    location = job.get("jobLocation")
    address = location.get("address") if isinstance(location, dict) else None
    work_format = schema_text(job.get("jobLocationType"))
    employment = job.get("employmentType")
    if isinstance(employment, list):
        employment = ", ".join(filter(None, map(schema_text, employment)))
    return {
        "Вакансия": schema_text(job.get("title") or job.get("name")),
        "Компания": schema_text(organization.get("name") if isinstance(organization, dict) else organization),
        "Зарплата": salary_text(job.get("baseSalary")),
        "Формат работы": FORMATS.get(work_format.upper(), work_format),
        "Тип занятости": schema_text(employment),
        "График": schema_text(job.get("workHours")),
        "Город": schema_text(address.get("addressLocality") if isinstance(address, dict) else address),
    }


def extract_page_text(source: str, limit: int) -> str:
    try:
        document = html.document_fromstring(source, parser=html.HTMLParser(no_network=True))
    except etree.ParserError:
        return ""
    fields = job_fields(linked_schema(document))
    for node in document.xpath(NOISE):
        if node.getparent() is not None:
            node.drop_tree()

    primary = document.xpath(PRIMARY)
    descriptions = document.xpath("//*[@data-qa='vacancy-description']")
    if descriptions:
        root = primary[0] if primary else document
        for label, qa in VACANCY_FIELDS.items():
            found = root.xpath(".//*[@data-qa=$qa]", qa=qa)
            if found:
                content = visible_text(found[0])
                content = re.sub(rf"^{re.escape(label)}\s*:\s*", "", content, flags=re.IGNORECASE)
                if content:
                    fields[label] = content[:300]
        body = visible_text(descriptions[0])
    else:
        articles = [article for root in primary for article in root.xpath(".//article[not(ancestor::article)]")]
        if not primary:
            primary = document.xpath("//article[not(ancestor::article)]") or document.xpath("//body") or [document]
        body_parts = [visible_text(article) for article in articles]
        for article in articles:
            article.drop_tree()
        body_parts.extend(visible_text(root) for root in primary)
        body = "\n\n".join(filter(None, body_parts))

    facts = "\n".join(f"{label}: {value}" for label, value in fields.items() if value)
    return "\n\n".join(filter(None, (facts, body)))[:limit]
