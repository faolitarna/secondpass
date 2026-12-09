import pytest

from secondpass.config import MissingApiKeyError, Settings, require_api_key


def load_settings_without_env_file() -> Settings:
    # Without the .env file, the owner's real key never enters a test.
    return Settings(_env_file=None)


def test_empty_api_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    settings = load_settings_without_env_file()

    with pytest.raises(MissingApiKeyError, match="OPENROUTER_API_KEY"):
        require_api_key(settings)


def test_missing_api_key_does_not_stop_the_settings_from_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = load_settings_without_env_file()

    assert settings.openrouter_api_key is None


def test_set_api_key_is_returned_but_never_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-value")
    settings = load_settings_without_env_file()

    assert require_api_key(settings) == "sk-test-value"
    assert "sk-test-value" not in str(settings)
    assert "sk-test-value" not in repr(settings)
