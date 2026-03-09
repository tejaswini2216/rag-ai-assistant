from app.config import settings
from app.rag.ingest import ingest_documents


if __name__ == "__main__":
    result = ingest_documents(
        settings.DATA_RAW_DIR,
        settings.DATA_INDEX_DIR,
        settings.EMBEDDING_MODEL,
    )
    print(result)