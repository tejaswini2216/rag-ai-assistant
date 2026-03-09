from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "RAG AI Assistant"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    DATA_RAW_DIR: str = "data/raw"
    DATA_INDEX_DIR: str = "data/index"
    TOP_K: int = 4

    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str = "gpt-4o-mini"


settings = Settings()