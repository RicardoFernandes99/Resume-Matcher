from types import SimpleNamespace

import pytest

from app import llm


def _make_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
            )
        ]
    )


class _FakeRouter:
    def __init__(self, responses: list[SimpleNamespace]):
        self._responses = responses
        self.calls: list[dict] = []

    async def acompletion(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses[len(self.calls) - 1]


@pytest.mark.unit
def test_extract_json_with_thinking_preamble_and_fenced_json():
    content = """
Thinking Process:

1. Analyze the request.
2. Build the response.

```json
{"items_to_enrich": [], "questions": []}
```
""".strip()

    assert llm._extract_json(content) == '{"items_to_enrich": [], "questions": []}'


@pytest.mark.unit
@pytest.mark.asyncio
async def test_complete_json_retries_with_no_json_correction(monkeypatch):
    router = _FakeRouter(
        [
            _make_response(
                "Thinking Process:\n\n1. Analyze the resume.\n2. Identify weak bullets."
            ),
            _make_response('{"items_to_enrich": [], "questions": []}'),
        ]
    )
    config = llm.LLMConfig(
        provider="openai",
        model="gpt-5-nano",
        api_key="test-key",
        api_base=None,
        reasoning_effort="minimal",
    )

    monkeypatch.setattr(llm, "get_router", lambda cfg=None: (router, config))
    monkeypatch.setattr(llm, "get_model_name", lambda cfg: "openai/gpt-5-nano")
    monkeypatch.setattr(llm, "_supports_json_mode", lambda _: False)

    result = await llm.complete_json("Return resume analysis JSON", retries=1)

    assert result == {"items_to_enrich": [], "questions": []}
    assert len(router.calls) == 2
    assert router.calls[1]["messages"][-1]["content"].startswith(
        "Return resume analysis JSON"
    )
    assert "Do not include thinking process" in router.calls[1]["messages"][-1]["content"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_complete_json_disables_ollama_thinking_for_json_mode(monkeypatch):
    router = _FakeRouter([_make_response('{"items_to_enrich": [], "questions": []}')])
    config = llm.LLMConfig(
        provider="ollama",
        model="qwen3.5:9b",
        api_key="",
        api_base="http://host.docker.internal:11434",
        reasoning_effort=None,
    )

    monkeypatch.setattr(llm, "get_router", lambda cfg=None: (router, config))
    monkeypatch.setattr(llm, "get_model_name", lambda cfg: "ollama_chat/qwen3.5:9b")
    monkeypatch.setattr(llm, "_supports_json_mode", lambda _: True)

    result = await llm.complete_json("Return resume analysis JSON", retries=0)

    assert result == {"items_to_enrich": [], "questions": []}
    assert router.calls[0]["response_format"] == {"type": "json_object"}
    assert router.calls[0]["reasoning_effort"] == ""
