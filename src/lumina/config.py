from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Lumina configuration — loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="LUMINA_",
        case_sensitive=False,
    )

    # Ollama connection (no prefix — set explicitly)
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL",
    )

    # Model settings
    default_model: str = Field(default="llama3.2:3b")
    timeout: int = Field(default=120, ge=10, le=600)

    # Logging
    log_level: str = Field(default="INFO")


# Module-level singleton — import this everywhere
settings = Settings()