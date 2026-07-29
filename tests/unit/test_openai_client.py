"""Phase 8 tests: the paid client, driven entirely by a stub. Never hits the network."""

import json
from types import SimpleNamespace

import pytest

from autoprobe.evaluation import BudgetExceeded, BudgetLedger, ModelClientError
from autoprobe.evaluation.openai_client import (
    MissingCredentialsError,
    OpenAIModelClient,
    _extract_usage,
    _parse_tool_calls,
    _to_openai_message,
    build_client,
    is_transient,
    load_dotenv_if_present,
)
from autoprobe.schemas import Message, ModelConfig, PricingEntry, PricingTable, ToolCall

TABLE = PricingTable(
    last_verified="2026-07-29",
    models={
        "test-model": PricingEntry(
            input_per_million_usd=1.0,
            cached_input_per_million_usd=0.10,
            output_per_million_usd=2.0,
        )
    },
)


def fake_response(content=None, tool_calls=None, usage=None, model="test-model"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


def fake_usage(prompt=100, completion=20, cached=0):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class StubClient:
    """Stands in for the OpenAI SDK. Records requests, replays scripted outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client_for(outcomes, *, ledger=None, config=None, sleeps=None):
    return OpenAIModelClient(
        config or ModelConfig(name="test-model", provider="openai", max_output_tokens=100),
        ledger=ledger,
        client=StubClient(outcomes),
        sleep=(sleeps.append if sleeps is not None else (lambda seconds: None)),
    )


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #


def test_a_missing_key_is_refused_without_naming_a_value(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAIModelClient(ModelConfig(name="test-model", provider="openai"))
    with pytest.raises(MissingCredentialsError, match="OPENAI_API_KEY is not set"):
        _ = client.client


def test_the_error_says_a_key_is_never_a_cli_argument(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingCredentialsError, match="never accepts a key as a CLI argument"):
        _ = OpenAIModelClient(ModelConfig(name="test-model", provider="openai")).client


def test_the_repr_cannot_leak_a_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    client = OpenAIModelClient(ModelConfig(name="test-model", provider="openai"))
    assert "sk-super-secret" not in repr(client)
    assert "test-model" in repr(client)


def test_dotenv_never_overrides_an_explicit_export(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
    load_dotenv_if_present(str(env_file))
    import os

    assert os.environ["OPENAI_API_KEY"] == "from-environment"


def test_dotenv_fills_an_absent_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOPROBE_TEST_VALUE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nAUTOPROBE_TEST_VALUE="filled"\n\n', encoding="utf-8")
    load_dotenv_if_present(str(env_file))
    import os

    assert os.environ["AUTOPROBE_TEST_VALUE"] == "filled"


def test_a_missing_dotenv_is_not_an_error(tmp_path):
    load_dotenv_if_present(str(tmp_path / "absent.env"))


# --------------------------------------------------------------------------- #
# Message and response translation
# --------------------------------------------------------------------------- #


def test_an_assistant_message_with_tool_calls_is_translated():
    message = Message(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCall(call_id="c1", name="add", arguments={"a": 1}, raw_arguments='{"a": 1}')
        ],
    )
    payload = _to_openai_message(message)
    assert payload["role"] == "assistant"
    assert payload["content"] == "", "the API rejects null content beside tool calls"
    assert payload["tool_calls"][0]["function"]["name"] == "add"
    assert json.loads(payload["tool_calls"][0]["function"]["arguments"]) == {"a": 1}


def test_a_tool_message_carries_its_call_id():
    payload = _to_openai_message(Message(role="tool", tool_call_id="c1", content="42"))
    assert payload == {"role": "tool", "tool_call_id": "c1", "content": "42"}


def test_malformed_arguments_are_the_models_failure_not_an_exception():
    """A hallucinated argument string must reach the scorer, never abort the run."""
    raw = [SimpleNamespace(id="c1", function=SimpleNamespace(name="add", arguments='{"a": '))]
    calls = _parse_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0].parse_error
    assert calls[0].raw_arguments == '{"a": '
    assert calls[0].arguments == {}


def test_non_object_arguments_are_rejected_as_a_parse_error():
    raw = [SimpleNamespace(id="c1", function=SimpleNamespace(name="add", arguments="[1, 2]"))]
    assert "expected an object" in _parse_tool_calls(raw)[0].parse_error


def test_usage_comes_from_the_provider_and_caps_cached_at_input():
    usage = _extract_usage(fake_response(usage=fake_usage(prompt=100, completion=20, cached=40)))
    assert usage.input_tokens == 100
    assert usage.cached_input_tokens == 40
    assert usage.output_tokens == 20

    absurd = _extract_usage(fake_response(usage=fake_usage(prompt=10, cached=999)))
    assert absurd.cached_input_tokens == 10, "cached can never exceed input"


def test_a_response_without_usage_reports_zero():
    assert _extract_usage(fake_response()).input_tokens == 0


def test_a_completion_returns_content_and_usage():
    client = client_for([fake_response(content="done", usage=fake_usage())])
    response = client.complete([Message(role="user", content="hi")], [])
    assert response.content == "done"
    assert response.usage.input_tokens == 100
    assert response.finish_reason == "stop"


def test_tools_are_only_sent_when_there_are_any():
    client = client_for([fake_response(content="x", usage=fake_usage())])
    client.complete([Message(role="user", content="hi")], [])
    assert "tools" not in client._client.requests[0]

    with_tools = client_for([fake_response(content="x", usage=fake_usage())])
    with_tools.complete([Message(role="user", content="hi")], [{"name": "add"}])
    assert with_tools._client.requests[0]["tools"] == [{"name": "add"}]


# --------------------------------------------------------------------------- #
# Retries: only for errors worth retrying
# --------------------------------------------------------------------------- #


def _request():
    import httpx

    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def transient_error():
    from openai import APITimeoutError

    return APITimeoutError(request=_request())


def permanent_error():
    import httpx
    from openai import BadRequestError

    return BadRequestError(
        "bad request", response=httpx.Response(400, request=_request()), body=None
    )


def test_transient_errors_are_classified_as_retryable():
    assert is_transient(transient_error())
    assert not is_transient(permanent_error())
    assert not is_transient(ValueError("unrelated"))


def test_a_transient_failure_is_retried_and_can_succeed():
    sleeps = []
    client = client_for(
        [transient_error(), fake_response(content="recovered", usage=fake_usage())],
        config=ModelConfig(name="test-model", provider="openai", max_retries=3),
        sleeps=sleeps,
    )
    assert client.complete([Message(role="user", content="hi")], []).content == "recovered"
    assert len(sleeps) == 1, "backed off once between the two attempts"


def test_a_permanent_failure_is_not_retried():
    """Retrying a 400 spends the budget twice on the same mistake."""
    sleeps = []
    client = client_for([permanent_error(), permanent_error()], sleeps=sleeps)
    with pytest.raises(ModelClientError, match="BadRequestError"):
        client.complete([Message(role="user", content="hi")], [])
    assert len(client._client.requests) == 1
    assert sleeps == []


def test_exhausted_retries_raise_an_infrastructure_error():
    from autoprobe.evaluation import TransientModelError

    client = client_for(
        [transient_error(), transient_error(), transient_error()],
        config=ModelConfig(name="test-model", provider="openai", max_retries=2),
    )
    with pytest.raises(TransientModelError, match="failed after 3 attempt"):
        client.complete([Message(role="user", content="hi")], [])


def test_client_errors_are_ours_not_the_models():
    """Both retryable and permanent failures are ModelClientError, so the runner
    records them as infrastructure errors rather than scoring them."""
    from autoprobe.evaluation import TransientModelError

    assert issubclass(TransientModelError, ModelClientError)


# --------------------------------------------------------------------------- #
# The ledger bounds every call
# --------------------------------------------------------------------------- #


def test_the_ledger_is_charged_with_the_reported_usage():
    ledger = BudgetLedger(TABLE, 1.0)
    client = client_for(
        [fake_response(content="ok", usage=fake_usage(prompt=1_000_000, completion=0))],
        ledger=ledger,
    )
    client.complete([Message(role="user", content="hi")], [])
    assert ledger.state.spent_usd == pytest.approx(1.0)
    assert ledger.state.calls == 1


def test_a_call_is_refused_before_it_is_sent_when_the_ceiling_is_reached():
    """Nothing must leave the process once the budget is gone."""
    ledger = BudgetLedger(TABLE, 0.0)
    client = client_for([fake_response(content="never", usage=fake_usage())], ledger=ledger)
    with pytest.raises(BudgetExceeded):
        client.complete([Message(role="user", content="hi")], [])
    assert client._client.requests == [], "the request was never sent"


def test_without_a_ledger_the_client_still_works():
    client = client_for([fake_response(content="ok", usage=fake_usage())])
    assert client.complete([Message(role="user", content="hi")], []).content == "ok"


# --------------------------------------------------------------------------- #
# Structured output (used by the Phase 9 scientist)
# --------------------------------------------------------------------------- #


def test_structured_output_is_decoded():
    client = client_for([fake_response(content='{"name": "fam"}', usage=fake_usage())])
    result = client.complete_structured(
        [Message(role="user", content="make one")], {"type": "object"}
    )
    assert result == {"name": "fam"}
    request = client._client.requests[0]
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True


def test_unparseable_structured_output_is_a_value_error_not_an_outage():
    """The model failed the format; that is feedback for the generator, not downtime."""
    client = client_for([fake_response(content="not json", usage=fake_usage())])
    with pytest.raises(ValueError, match="not valid JSON"):
        client.complete_structured([Message(role="user", content="x")], {"type": "object"})


# --------------------------------------------------------------------------- #
# Client construction
# --------------------------------------------------------------------------- #


def test_build_client_picks_the_offline_client_for_a_mock_provider():
    from autoprobe.evaluation import MockModelClient

    client = build_client(ModelConfig(name="mock-subject", provider="mock"))
    assert isinstance(client, MockModelClient)


def test_build_client_rejects_a_provider_with_no_live_implementation():
    with pytest.raises(ValueError, match="no live client"):
        build_client(ModelConfig(name="x", provider="replay"))


def test_constructing_a_live_client_costs_nothing_and_needs_no_key(monkeypatch):
    """The SDK is built lazily, so an offline import path never demands credentials."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = build_client(ModelConfig(name="test-model", provider="openai"))
    assert client.model_name == "test-model"
