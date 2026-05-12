from __future__ import annotations

from typing import Any

import pytest

from policypilot.exceptions import LLMError, LLMUnavailableError
from policypilot.generation.llm_client import LLMClient


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = type("M", (), {"content": content})()
        self.delta = type("D", (), {"content": content})()


class _FakeResp:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


class _FakeChat:
    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.behaviour == "ok":
            return _FakeResp("hello world")
        if self.behaviour == "unreachable":
            raise OSError("Connection refused")
        if self.behaviour == "stream":

            def gen() -> Any:
                for tok in ["hello ", "world"]:
                    yield _FakeResp(tok)

            return gen()
        raise RuntimeError("malformed")


class _FakeOpenAI:
    def __init__(self, behaviour: str) -> None:
        self.chat = type("C", (), {"completions": _FakeChat(behaviour)})()
        self.models = type("M", (), {"list": lambda self_: []})()


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch):
    def _factory(behaviour: str) -> LLMClient:
        client = LLMClient()
        client._client = _FakeOpenAI(behaviour)  # type: ignore[attr-defined]
        return client

    return _factory


def test_chat_returns_content(make_client) -> None:
    client = make_client("ok")
    assert client.chat([{"role": "user", "content": "hi"}]) == "hello world"


def test_chat_unreachable_retries_then_raises(make_client) -> None:
    client = make_client("unreachable")
    with pytest.raises(LLMUnavailableError):
        client.chat([{"role": "user", "content": "hi"}])
    # tenacity retries 3 times
    assert client._client.chat.completions.calls == 3  # type: ignore[attr-defined]


def test_chat_malformed_raises_llm_error(make_client) -> None:
    client = make_client("malformed")
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])


def test_chat_stream_yields_tokens(make_client) -> None:
    client = make_client("stream")
    tokens = list(client.chat_stream([{"role": "user", "content": "hi"}]))
    assert tokens == ["hello ", "world"]
