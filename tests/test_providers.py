"""Request shape only. Every client here is fake, nothing reaches the network."""

import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from llm_bench.config import ModelConfig
from llm_bench.providers import ProviderError, has_anthropic_key
from llm_bench.providers.anthropic import AnthropicProvider
from llm_bench.providers.ollama import OllamaProvider
from llm_bench.schemas import SCHEMAS, Invoice

QWEN = ModelConfig(name="qwen3:8b", provider="ollama")
CLAUDE = ModelConfig(name="claude-haiku-5-5", provider="anthropic", effort="low")


def ollama(handler):
    return OllamaProvider("http://ollama.test", 5, 100, transport=httpx.MockTransport(handler))


def test_ollama_chat_request_and_result():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        reply = {
            "message": {"content": "{}"},
            "prompt_eval_count": 12,
            "eval_count": 3,
            "done_reason": "stop",
        }
        return httpx.Response(200, json=reply)

    result = ollama(handler).extract(QWEN, "some text", Invoice)

    assert seen["path"] == "/api/chat"
    assert seen["body"]["format"] == Invoice.model_json_schema()
    assert seen["body"]["think"] is False
    assert seen["body"]["stream"] is False
    assert (result.text, result.tokens_in, result.tokens_out) == ("{}", 12, 3)


def test_ollama_prepare_unloads_the_model():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/generate":
            assert json.loads(request.content) == {"model": "qwen3:8b", "keep_alive": 0}
        return httpx.Response(200, json={"models": []})

    ollama(handler).prepare(QWEN)
    assert calls == ["/api/tags", "/api/generate", "/api/ps"]


def test_ollama_missing_model():
    provider = ollama(lambda _: httpx.Response(200, json={"models": []}))
    with pytest.raises(ProviderError, match="ollama pull qwen3:8b"):
        provider.prepare(QWEN)


def test_ollama_errors_become_provider_errors():
    with pytest.raises(ProviderError, match="HTTP 500"):
        ollama(lambda _: httpx.Response(500, text="boom")).extract(QWEN, "x", Invoice)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderError, match="ConnectError"):
        ollama(refuse).extract(QWEN, "x", Invoice)


def test_anthropic_request_and_result():
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="{}"),
            ],
            usage=SimpleNamespace(input_tokens=20, output_tokens=5),
            stop_reason="end_turn",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    result = AnthropicProvider(5, 100, client=client).extract(CLAUDE, "some text", Invoice)

    assert seen["model"] == "claude-haiku-5-5"
    assert seen["output_config"]["effort"] == "low"
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert (result.text, result.tokens_in, result.tokens_out) == ("{}", 20, 5)


@pytest.mark.parametrize("schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_schemas_fit_structured_output_limits(schema):
    """API limits: at most 16 union-typed parameters and no optional ones beyond 24."""
    unions = optional = 0

    def walk(node):
        nonlocal unions, optional
        if isinstance(node, list):
            for item in node:
                walk(item)
        if not isinstance(node, dict):
            return
        unions += "anyOf" in node
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            optional += len(node["properties"].keys() - set(node["required"]))
        for value in node.values():
            walk(value)

    walk(anthropic.transform_schema(schema))
    assert unions <= 16
    assert optional == 0


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("", False), ("  ", False), ("x", True)])
def test_has_anthropic_key(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    assert has_anthropic_key() is expected
