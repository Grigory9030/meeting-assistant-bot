from dataclasses import dataclass

from .audio import Transcriber
from .config import Settings
from .consultant import Consultant
from .drive import DriveDownloader
from .google_sync import GoogleWorkspace
from .llm import LLM
from .pipeline import Pipeline, Prompts
from .rag import Retriever
from .telemetry import Telemetry
from .vectors import LocalVectors


@dataclass
class Runtime:
    settings: Settings
    telemetry: Telemetry
    google: GoogleWorkspace
    retriever: Retriever
    drive: DriveDownloader
    stt: Transcriber
    pipeline: Pipeline
    consultant: Consultant

    @classmethod
    def build(cls, settings: Settings, *, rate_limit_retries: int = 0) -> "Runtime":
        telemetry = Telemetry(settings)
        google = GoogleWorkspace(settings)
        local = settings.get("RAG_LOCAL_EMBEDDINGS", "true").lower() in {"1", "true", "yes"}
        retriever = Retriever(settings, google, telemetry, vectors=LocalVectors(settings) if local else None)
        client = LLM(telemetry, rate_limit_retries)
        pipeline = Pipeline(client, retriever, telemetry, Prompts.load(settings.root))
        return cls(settings, telemetry, google, retriever, DriveDownloader(settings, google),
                   Transcriber(settings, telemetry), pipeline, Consultant(settings, retriever, client, telemetry))

    async def close(self) -> None:
        try:
            await self.retriever.close()
        finally:
            await self.telemetry.flush_async()
