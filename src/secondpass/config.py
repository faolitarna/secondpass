"""The project config. Every environment variable is read here and nowhere else."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The .env file sits in the repo root, so the result does not depend on the
# folder where the command started.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class MissingApiKeyError(Exception):
    """An API command started without an OpenRouter API key."""


class Settings(BaseSettings):
    """The config values, from the environment first and then from `.env`."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_ignore_empty=True)

    # Optional at start: only the API rerankers need it.
    openrouter_api_key: SecretStr | None = None


def require_api_key(settings: Settings) -> str:
    """Return the OpenRouter API key, or stop if it is not set."""
    if settings.openrouter_api_key is None:
        raise MissingApiKeyError(
            "OPENROUTER_API_KEY is not set. Copy .env.template to .env and add the key."
        )
    return settings.openrouter_api_key.get_secret_value()
