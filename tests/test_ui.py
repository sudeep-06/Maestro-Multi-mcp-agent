"""UI smoke tests for the Maestro Streamlit app (no network, no API key)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_loads_without_key(monkeypatch):
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "GITHUB_PERSONAL_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()

    assert not at.exception
    rendered = "\n".join(markdown.value for markdown in at.markdown)
    assert "Maestro" in rendered
    assert "maestro-hero" in rendered
    assert "maestro-callout" in rendered
    assert at.chat_input[0].disabled is True
    assert any(widget.label == "OpenRouter API key" for widget in at.sidebar.text_input)


def test_streamlit_app_enables_chat_with_configured_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-key-not-real")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("GITHUB_PERSONAL_ACCESS_TOKEN", raising=False)

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()

    assert not at.exception
    rendered = "\n".join(markdown.value for markdown in at.markdown)
    assert "Key configured" in rendered
    assert "anthropic/claude-sonnet-4.5" in rendered
    assert at.chat_input[0].disabled is False
    assert len(at.button) >= 4


def test_how_it_works_flow_dialog(monkeypatch):
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "GITHUB_PERSONAL_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    how_buttons = [widget for widget in at.button if widget.label == "How it works"]
    assert len(how_buttons) == 1
    assert how_buttons[0].key == "how_main"
    how_buttons[0].click().run()

    assert not at.exception
    rendered = "\n".join(markdown.value for markdown in at.markdown)
    assert "How Maestro works" in rendered
    assert "Weighted intent routing" in rendered
    assert "OpenRouter Messages API" in rendered
    assert "Code Reviewer" in rendered
