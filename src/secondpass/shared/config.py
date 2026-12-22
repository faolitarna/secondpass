"""The project config. Every environment variable is read here and nowhere else."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from secondpass.shared.paths import REPO_ROOT

# The .env file sits in the repo root, so the result does not depend on the
# folder where the command started.
ENV_FILE = REPO_ROOT / ".env"


class MissingApiKeyError(Exception):
    """An API command started without an OpenRouter API key."""


class Settings(BaseSettings):
    """The config values, from the environment first and then from `.env`."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_ignore_empty=True)

    # Optional at start: only the API rerankers need it.
    openrouter_api_key: SecretStr | None = None


class MissingJavaError(Exception):
    """A command that needs Java started without a usable JAVA_HOME."""


class JavaSettings(BaseSettings):
    """JAVA_HOME, from the environment only: PyTerrier does not read `.env`."""

    model_config = SettingsConfigDict(env_ignore_empty=True)

    java_home: Path | None = None


def require_java_home(settings: JavaSettings) -> Path:
    """Return JAVA_HOME, or stop if it does not point to a folder."""
    if settings.java_home is None or not settings.java_home.is_dir():
        raise MissingJavaError(
            "JAVA_HOME is not set to a Java installation. Run `mise install`, then "
            "run the command in a shell with mise activated, or with `mise exec --`."
        )
    return settings.java_home


def require_api_key(settings: Settings) -> SecretStr:
    """Return the OpenRouter API key, or stop if it is not set.

    The key stays a `SecretStr`. Open it only inside the call that builds the client,
    so that the plain key never travels through the code, where a log could show it.
    """
    if settings.openrouter_api_key is None:
        raise MissingApiKeyError(
            "OPENROUTER_API_KEY is not set. Copy .env.template to .env and add the key."
        )
    return settings.openrouter_api_key
