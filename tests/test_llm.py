"""The Claude adapter against a mocked HTTP transport: no network, no API key."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from grounded_qa.index import Index
from grounded_qa.llm import (
    SYSTEM_PROMPT,
    ClaudeAnswerModel,
    ModelRefusal,
    PermanentModelError,
    TransientModelError,
)
from grounded_qa.pipeline import QAService
from grounded_qa.retrieval import Bm25Retriever

Handler = Callable[[httpx2.Request], httpx2.Response]


def _message(text: str | None, stop_reason: str = "end_turn", **extra: Any) -> dict[str, Any]:
    content = [] if text is None else [{"type": "text", "text": text}]
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 80},
        **extra,
    }


def _client(handler: Handler) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


class Recorder:
    def __init__(self, response: Callable[[dict[str, Any]], httpx2.Response]) -> None:
        self.requests: list[httpx2.Request] = []
        self.bodies: list[dict[str, Any]] = []
        self._response = response

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        self.bodies.append(body)
        return self._response(body)


def _source_ids(body: dict[str, Any]) -> list[str]:
    prompt = body["messages"][0]["content"]
    return [part.split('"')[0] for part in prompt.split('<source id="')[1:]]


def test_request_shape_and_grounded_answer(index: Index) -> None:
    def respond(body: dict[str, Any]) -> httpx2.Response:
        first = _source_ids(body)[0]
        payload = {
            "answer": f"Join tokens expire after 24 hours [{first}]. Also [cdeadbeef00].",
            "cited_chunk_ids": [first, "cdeadbeef00"],
            "insufficient_context": False,
        }
        return httpx2.Response(200, json=_message(json.dumps(payload)))

    recorder = Recorder(respond)
    model = ClaudeAnswerModel(client=_client(recorder))
    service = QAService(Bm25Retriever(index), model, top_k=4)

    answer = service.ask("How long is a worker join token valid?")

    body = recorder.bodies[0]
    assert recorder.requests[0].url.path == "/v1/messages"
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 16000
    assert body["system"] == SYSTEM_PROMPT
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "medium"
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["required"]) == {"answer", "cited_chunk_ids", "insufficient_context"}
    assert fmt["schema"]["additionalProperties"] is False
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in recorder.requests[0].headers["anthropic-beta"]
    assert len(_source_ids(body)) == 4
    assert (
        "<question>\nHow long is a worker join token valid?\n</question>"
        in (body["messages"][0]["content"])
    )

    assert answer.status == "answered"
    assert answer.answer == "Join tokens expire after 24 hours [1]. Also."
    assert [c.path for c in answer.citations] == ["installation.md"]
    assert answer.dropped_citations == ["cdeadbeef00"]
    assert answer.model == "claude-opus-5-5"
    assert answer.usage == {"input_tokens": 1200, "output_tokens": 80}


def test_insufficient_context_from_model(index: Index) -> None:
    payload = {
        "answer": "The documents do not describe Slack notifications.",
        "cited_chunk_ids": [],
        "insufficient_context": True,
    }
    recorder = Recorder(lambda _: httpx2.Response(200, json=_message(json.dumps(payload))))
    service = QAService(Bm25Retriever(index), ClaudeAnswerModel(client=_client(recorder)))
    answer = service.ask("How do I send a Slack message when a run fails?")
    assert answer.status == "insufficient_context"
    assert answer.citations == []


def test_no_retrieval_hits_skips_the_model(index: Index) -> None:
    recorder = Recorder(lambda _: httpx2.Response(500))
    service = QAService(Bm25Retriever(index), ClaudeAnswerModel(client=_client(recorder)))
    answer = service.ask("zzzqqq xyzzy")
    assert answer.status == "insufficient_context"
    assert recorder.requests == []


def test_refusal_stop_reason(index: Index) -> None:
    body = _message(
        None,
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": None},
    )
    recorder = Recorder(lambda _: httpx2.Response(200, json=body))
    model = ClaudeAnswerModel(client=_client(recorder))
    hits = Bm25Retriever(index).retrieve("retry backoff", 2)
    with pytest.raises(ModelRefusal, match="cyber"):
        model.generate("retry backoff", hits)


def test_truncated_output_is_a_permanent_error(index: Index) -> None:
    body = _message('{"answer": "Retries happ', stop_reason="max_tokens")
    recorder = Recorder(lambda _: httpx2.Response(200, json=body))
    model = ClaudeAnswerModel(client=_client(recorder))
    hits = Bm25Retriever(index).retrieve("retry backoff", 2)
    with pytest.raises(PermanentModelError, match="schema"):
        model.generate("retry backoff", hits)


def _error(status: int, kind: str) -> httpx2.Response:
    return httpx2.Response(
        status, json={"type": "error", "error": {"type": kind, "message": f"{kind} happened"}}
    )


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (429, "rate_limit_error", TransientModelError),
        (529, "overloaded_error", TransientModelError),
        (500, "api_error", TransientModelError),
        (400, "invalid_request_error", PermanentModelError),
        (401, "authentication_error", PermanentModelError),
        (404, "not_found_error", PermanentModelError),
    ],
)
def test_api_errors_are_classified(
    index: Index, status: int, kind: str, expected: type[Exception]
) -> None:
    recorder = Recorder(lambda _: _error(status, kind))
    model = ClaudeAnswerModel(client=_client(recorder))
    hits = Bm25Retriever(index).retrieve("retry backoff", 2)
    with pytest.raises(expected):
        model.generate("retry backoff", hits)


def test_connection_error_is_transient(index: Index) -> None:
    def boom(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("network down", request=request)

    model = ClaudeAnswerModel(client=_client(boom))
    hits = Bm25Retriever(index).retrieve("retry backoff", 2)
    with pytest.raises(TransientModelError):
        model.generate("retry backoff", hits)


def test_missing_credentials_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_credentials(*args: Any, **kwargs: Any) -> anthropic.Anthropic:
        raise anthropic.CredentialsError("no profile")

    monkeypatch.setattr(anthropic, "Anthropic", no_credentials)
    with pytest.raises(PermanentModelError, match="ANTHROPIC_API_KEY"):
        ClaudeAnswerModel()


def test_invalid_effort_is_rejected() -> None:
    with pytest.raises(ValueError, match="effort"):
        ClaudeAnswerModel(effort="extreme", client=_client(lambda r: httpx2.Response(500)))
