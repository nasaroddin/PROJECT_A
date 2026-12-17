from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    LLM_PROVIDER: str = "gemini"
    LLM_API_KEY: str
    LLM_MODEL: str = "gemini-3.5-flash-lite"

    DEBUG: bool = True
    HOST: str = "127.0.0.1"
    PORT: int = 8001

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

# Initialize settings
settings = Settings()
