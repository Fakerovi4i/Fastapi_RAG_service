from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "RAG Service"
    llm_base_url: str = "http://localhost:8080"
    embeddings_base_url: str = "http://localhost:8081"
    reranker_base_url: str = "http://localhost:8082"

    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "rag"
    postgres_user: str = "rag"
    postgres_password: str = "rag_password"

    uploads_dir: str = "/app/uploads"
    redis_url: str = "redis://redis:6379/0"

    hybrid_enabled: bool = False
    reranker_enabled: bool = False

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
