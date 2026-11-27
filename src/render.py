from .schemas import MeetingReport
from .google_sync import STATUS


def editorial(text: str) -> str:
    return text.translate(str.maketrans({
        "ё": "е", "Ё": "Е", "«": '"', "»": '"', "“": '"', "”": '"',
        "„": '"', "‟": '"', "—": "-", "–": "-", ";": ",",
    }))


def render(report: MeetingReport, project_title: str) -> str:
    sections = [f"Разбор встречи - {editorial(project_title)}"]
    for title, values in (
        ("Кратко", report.summary), ("Решения", report.decisions),
        ("Задачи", report.tasks), ("Открытые вопросы", report.open_questions),
        ("Риски и блокеры", report.risks), ("Замечания проверки", report.verification_notes),
    ):
        if title == "Задачи":
            lines = [
                f"{index}. {editorial(item.task)}\n"
                f"   Ответственный: {editorial(item.owner or 'требует уточнения')}\n"
                f"   Срок: {editorial(item.deadline or 'требует уточнения')}\n"
                f"   Проверка: {STATUS[item.status]}\n"
                f'   Цитата: "{item.quote}"'
                for index, item in enumerate(report.tasks, start=1)
            ]
        else:
            lines = [f"- {editorial(value)}" for value in values]
        sections.append(title + "\n" + ("\n".join(lines) or "Нет данных."))
    return "\n\n".join(sections)


def split_messages(text: str, limit: int = 4000) -> list[str]:
    if limit < 2:
        raise ValueError("Лимит сообщения должен быть не меньше двух.")
    result = []
    while text:
        length = 0
        end = 0
        for char in text:
            length += 1 if ord(char) <= 0xFFFF else 2
            if length > limit:
                break
            end += 1
        if end == len(text):
            result.append(text)
            break
        for separator in ("\n\n", "\n", " "):
            nice = text.rfind(separator, end // 2, end)
            if nice >= 0:
                end = nice + len(separator)
                break
        result.append(text[:end])
        text = text[end:]
    return result
