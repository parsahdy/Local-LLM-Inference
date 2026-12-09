from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Application settings
    APP_NAME: str = "Llama.cpp API"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000
    DEBUG: bool = True

    # Llama.cpp server settings
    LLAMA_SERVER_BASE_URL: str = "http://127.0.0.1:8080/v1"
    LLAMA_SERVER_TIMEOUT: int = 120

    # Enviroment configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()