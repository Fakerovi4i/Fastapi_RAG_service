from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "RAG Service"
    llm_base_url: str = "http://localhost:8080"
    embeddings_base_url: str = "http://localhost:8081"


settings = Settings()