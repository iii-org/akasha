"""Real provider contract smoke tests.

These tests intentionally cross the provider adapter boundary.  They are
opt-in because they consume provider quota or require a reachable Ollama
server.  They do not exercise RAG, embeddings, or MCP.
"""

from __future__ import annotations

import json
import logging

import pytest
import yaml
from tests.support.live import load_test_env, require_keys, require_ollama
from tests.support.paths import REPO_ROOT

import akasha
from tests.support.model_limits import output_token_budget, thinking_budget


MODEL_MANIFEST = REPO_ROOT / "tests" / "config" / "model_manifest.yaml"

REQUIRED_KEYS = {
    "openai": "OPENAI_API_KEY",
    "azure": "AZURE_OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": None,
}

_manifest = yaml.safe_load(MODEL_MANIFEST.read_text(encoding="utf-8"))
PROVIDER_MODELS = [
    (item["provider"], item["id"], REQUIRED_KEYS.get(item["provider"]))
    for item in _manifest["models"]
]

pytestmark = [
    pytest.mark.live,
    pytest.mark.contract,
    pytest.mark.requires_api,
    pytest.mark.smoke,
]


def _load_test_env() -> str:
    return load_test_env()


def _skip_if_provider_unconfigured(provider: str, required_key: str | None) -> None:
    if provider == "ollama":
        require_ollama()
    elif required_key is not None:
        require_keys(required_key)


def _assert_json_safe(value) -> None:
    json.dumps(value, ensure_ascii=False)


@pytest.mark.parametrize("provider,model,required_key", PROVIDER_MODELS)
def test_provider_ask_non_stream_contract(provider, model, required_key, monkeypatch):
    """A real provider must accept a short request and return visible text."""
    _skip_if_provider_unconfigured(provider, required_key)
    if provider == "gemini":
        # Observe the SDK boundary without retaining answer/reasoning text. A
        # STOP response can still be empty; distinguish that from conversion loss.
        from google.genai.models import Models

        original_generate = Models.generate_content

        def traced_generate(self, *args, **kwargs):
            response = original_generate(self, *args, **kwargs)
            candidates = []
            for candidate in response.candidates or []:
                parts = candidate.content.parts if candidate.content else []
                candidates.append({
                    "finish_reason": getattr(candidate.finish_reason, "name", None),
                    "visible_chars": sum(len(p.text or "") for p in parts or [] if not p.thought),
                    "thinking_chars": sum(len(p.text or "") for p in parts or [] if p.thought),
                    "parts": len(parts or []),
                })
            usage = response.usage_metadata
            logging.info("Gemini SDK response diagnostics: %s", json.dumps({
                "candidates": candidates,
                "usage": {name: getattr(usage, name, None) for name in (
                    "prompt_token_count", "candidates_token_count",
                    "thoughts_token_count", "total_token_count",
                )} if usage else None,
            }))
            return response

        monkeypatch.setattr(Models, "generate_content", traced_generate)
    env_file = _load_test_env()
    qa = akasha.ask(
        model=model,
        stream=False,
        thinking=False,
        system_prompt="Reply with exactly the requested token, without any other text.",
        keep_logs=True,
        temperature=0.0,
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
    )

    response = qa("Reply with exactly: PROVIDER_SMOKE_OK")

    assert isinstance(response, str), f"{provider} returned {type(response).__name__}"
    assert response.strip(), f"{provider} returned an empty response"
    assert qa.response == response
    assert qa.logs
    _assert_json_safe(qa.logs)


@pytest.mark.parametrize("provider,model,required_key", PROVIDER_MODELS)
def test_provider_ask_stream_contract(provider, model, required_key):
    """A real provider stream must stay an iterable of text chunks."""
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()
    qa = akasha.ask(
        model=model,
        stream=True,
        thinking=False,
        system_prompt="Reply with exactly the requested token, without any other text.",
        keep_logs=True,
        temperature=0.0,
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
    )

    chunks = list(qa("Reply with exactly: PROVIDER_STREAM_OK"))

    assert chunks, f"{provider} returned no stream chunks"
    assert all(isinstance(chunk, str) for chunk in chunks), (
        f"{provider} stream yielded non-text values: "
        f"{[type(chunk).__name__ for chunk in chunks]}"
    )
    assert "".join(chunks).strip()


@pytest.mark.parametrize("provider,model,required_key", PROVIDER_MODELS)
def test_provider_agents_non_stream_contract(provider, model, required_key):
    """The LangChain agent adapter must also receive a final AI message."""
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()
    agent = akasha.agents(
        model=model,
        stream=False,
        thinking=False,
        keep_logs=True,
        temperature=0.0,
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
        max_round=2,
    )

    response = agent("Reply with exactly: AGENT_PROVIDER_SMOKE_OK")

    assert isinstance(response, str), f"{provider} returned {type(response).__name__}"
    assert response.strip(), f"{provider} returned an empty agent response"
    _assert_json_safe(agent.logs)


@pytest.mark.parametrize("provider,model,required_key", PROVIDER_MODELS)
def test_provider_agents_stream_contract(provider, model, required_key):
    """Agent streaming must normalize real provider chunks into events."""
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()
    agent = akasha.agents(
        model=model,
        stream=True,
        thinking=False,
        keep_logs=True,
        temperature=0.0,
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
        max_round=2,
    )

    events = list(agent("Reply with exactly: AGENT_STREAM_PROVIDER_SMOKE_OK"))

    assert events, f"{provider} returned no agent events"
    assert all(
        isinstance(event, dict) and event.get("type") in {"answer_delta", "answer", "tool", "warning"}
        for event in events
    )
    answer = "".join(event.get("data", "") for event in events if event["type"] == "answer")
    assert answer.strip(), f"{provider} returned no answer event"
    # This probe has no tools, so all visible deltas belong to the answer.
    assert "".join(e["data"] for e in events if e["type"] == "answer_delta") == answer
    _assert_json_safe(events)
    _assert_json_safe(agent.logs)


def test_gemini_thinking_true_ask_contract():
    """Gemini's native thinking path must preserve answer/thinking separation."""
    provider, model, required_key = next(
        item for item in PROVIDER_MODELS if item[0] == "gemini"
    )
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()
    qa = akasha.ask(
        model=model,
        stream=True,
        thinking=True,
        thinking_budget="medium",
        keep_logs=True,
        temperature=0.0,
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
    )

    events = list(qa("Think briefly, then answer exactly: THINKING_SMOKE_OK"))

    assert any(event["type"] == "answer" for event in events)
    assert "".join(
        event["data"] for event in events if event["type"] == "answer"
    ).strip()
    assert all(event["type"] in {"thinking", "answer"} for event in events)
    _assert_json_safe(events)


def test_gemini_thinking_true_agents_contract():
    """Gemini agents must expose native thinking events without corrupting answer."""
    provider, model, required_key = next(
        item for item in PROVIDER_MODELS if item[0] == "gemini"
    )
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()
    agent = akasha.agents(
        model=model,
        stream=True,
        thinking=True,
        thinking_budget="medium",
        keep_logs=True,
        temperature=0.0,
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
        max_round=2,
    )

    events = list(agent("Think briefly, then answer exactly: AGENT_THINKING_SMOKE_OK"))

    assert any(event["type"] == "answer" for event in events)
    assert "".join(
        event["data"] for event in events if event["type"] == "answer"
    ).strip()
    assert all(event["type"] in {"thinking", "answer_delta", "answer", "tool"} for event in events)
    _assert_json_safe(events)
    _assert_json_safe(agent.logs)


@pytest.mark.parametrize("provider,model,required_key", PROVIDER_MODELS)
def test_provider_thinking_true_ask_contract(provider, model, required_key):
    """Each configured provider must receive its native thinking configuration."""
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()

    qa = akasha.ask(
        model=model,
        thinking=True,
        thinking_budget=thinking_budget(model),
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
        keep_logs=True,
    )
    response = qa("Think briefly, then answer exactly: PROVIDER_THINKING_OK")

    assert isinstance(response, str) and response.strip()
    _assert_json_safe(qa.logs)


@pytest.mark.parametrize("provider,model,required_key", PROVIDER_MODELS)
def test_provider_thinking_true_stream_contract(provider, model, required_key):
    """Thinking-enabled streaming must still yield a normalized answer."""
    _skip_if_provider_unconfigured(provider, required_key)
    env_file = _load_test_env()
    qa = akasha.ask(
        model=model,
        stream=True,
        thinking=True,
        thinking_budget=thinking_budget(model),
        max_output_tokens=output_token_budget(model),
        env_file=env_file,
        keep_logs=True,
    )
    events = list(qa("Think briefly, then answer exactly: PROVIDER_THINKING_STREAM_OK"))

    assert any(event["type"] == "answer" for event in events)
    assert "".join(
        event["data"] for event in events if event["type"] == "answer"
    ).strip()
    assert all(event["type"] in {"thinking", "answer"} for event in events)
    _assert_json_safe(events)
