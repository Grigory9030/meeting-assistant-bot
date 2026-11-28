from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


Line = Annotated[str, StringConstraints(min_length=1, max_length=1500, strip_whitespace=True)]
Quote = Annotated[str, StringConstraints(min_length=1, max_length=1600)]
Status = Literal["verified", "needs_clarification"]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class MeetingTask(StrictModel):
    owner: Line | None
    task: Line
    deadline: Line | None
    quote: Quote
    status: Status = "needs_clarification"


class MeetingReport(StrictModel):
    summary: list[Line] = Field(max_length=5)
    decisions: list[Line]
    tasks: list[MeetingTask]
    open_questions: list[Line]
    risks: list[Line]
    verification_notes: list[Line] = Field(default_factory=list)


class ConsultantReply(StrictModel):
    answer: str = Field(min_length=1, max_length=6000)
    source_ids: list[int] = Field(default_factory=list, max_length=12)
    source_quotes: list[Line] = Field(default_factory=list, max_length=12)


class MixedConsultantReply(StrictModel):
    project: ConsultantReply | None
    web: ConsultantReply | None
