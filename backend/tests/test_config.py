from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # chdir to a dir with no .env so only the typed defaults are in play.
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.app_env == "development"
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8301


def test_empty_optional_env_var_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A compose .env may supply a var with an empty value (e.g. APP_ENV=).
    # Without env_ignore_empty this would override the typed default with "".
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_ENV", "")

    settings = Settings()

    assert settings.app_env == "development"  # empty env ignored -> default wins


def test_llm_and_turn_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.llamacpp_base_url == "http://127.0.0.1:8200/v1"
    assert settings.llamacpp_model == "qwen4-35b-a3b"
    assert settings.llamacpp_timeout_seconds is None  # no limit (2026-12-04)
    assert settings.conductor_max_tokens == 2048


def test_llm_and_turn_settings_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLAMACPP_BASE_URL", "http://host.docker.internal:8200/v1")
    monkeypatch.setenv("LLAMACPP_MODEL", "some-other-model")
    monkeypatch.setenv("LLAMACPP_TIMEOUT_SECONDS", "42.5")
    monkeypatch.setenv("CONDUCTOR_MAX_TOKENS", "1024")

    settings = Settings()

    assert settings.llamacpp_base_url == "http://host.docker.internal:8200/v1"
    assert settings.llamacpp_model == "some-other-model"
    assert settings.llamacpp_timeout_seconds == 42.5
    assert settings.conductor_max_tokens == 1024


def test_compose_defaults_speech_urls_but_keeps_empty_as_voiceless() -> None:
    """Voice is on by default, and an explicit empty value still turns it off.

    ``${VAR:-default}`` also replaces an empty value, so ``SPEECH_BASE_URL=``
    in .env could never run voiceless (#276, as PCC#101). Compose must use
    ``${VAR-default}``: the default only when the variable is unset.
    """
    compose = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text()

    expected = {
        "SPEECH_BASE_URL": "${SPEECH_BASE_URL-http://host.docker.internal:8400/v1}",
        "TTS_BASE_URL": "${TTS_BASE_URL-http://host.docker.internal:8410/v1}",
    }
    for var, want in expected.items():
        line = next(
            stripped
            for raw in compose.splitlines()
            if (stripped := raw.strip()).startswith(f"{var}:")
        )
        assert line == f"{var}: {want}", f"{var} default drifted: {line!r}"


def test_empty_speech_base_url_is_voice_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # What compose hands the container when .env says SPEECH_BASE_URL= (#276).
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SPEECH_BASE_URL", "")

    assert not Settings().speech_base_url
