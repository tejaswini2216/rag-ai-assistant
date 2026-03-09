from fastapi import FastAPI

from app.config import settings
from app.schemas import AskRequest, AskResponse
from app.rag.retriever import Retriever
from app.rag.qa import answer_question

app = FastAPI(title=settings.APP_NAME)

retriever = None


@app.on_event("startup")
def startup_event():
    global retriever
    try:
        retriever = Retriever(settings.DATA_INDEX_DIR, settings.EMBEDDING_MODEL)
    except Exception:
        retriever = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    if retriever is None:
        return AskResponse(
            answer="Retriever not initialized. Please run ingestion first.",
            contexts=[],
        )

    answer, contexts = await answer_question(
        request.question,
        retriever,
        settings.TOP_K,
    )
    return AskResponse(answer=answer, contexts=contexts)
    