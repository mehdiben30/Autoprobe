"""The only component in AutoProbe that can spend money.

Four separations this module exists to keep straight:

* **credentials** never appear in a config, a CLI argument, a log line or a
  repr -- they are read from the environment at call time and nowhere else;
* **our failures** (transport, auth, quota, 5xx) raise `ModelClientError` and are
  recorded as infrastructure errors, so an outage is never scored as the model
  being incapable;
* **the model's failures** (a hallucinated tool, unparseable arguments) are
  ordinary responses that flow to the scorer untouched;
* **retries** apply only to errors that could plausibly succeed on a second
  attempt. Retrying a 400 just spends the budget twice on the same mistake.

Every call is bounded by the ledger before it is sent and recorded after it
returns, so an interrupted run can never lose track of what it spent.
"""

import json
import os
import random
import time
from typing import Any

from autoprobe.evaluation.budget import BudgetLedger, estimate_tokens
from autoprobe.evaluation.model_client import (
    ModelClient,
    ModelClientError,
    ModelResponse,
    TransientModelError,
)
from autoprobe.schemas.experiment import ModelConfig
from autoprobe.schemas.trajectory import Message, TokenUsage, ToolCall

DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_BASE_URL_ENV = "OPENAI_BASE_URL"

#: Retry budget for transient failures. Deliberately small: a run that needs many
#: retries is a run that should stop and be looked at.
MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 1.0


class MissingCredentialsError(ModelClientError):
    """No API key in the environment. Never carries the value it was looking for."""


def _load_api_key(env_var: str = DEFAULT_API_KEY_ENV) -> str:
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise MissingCredentialsError(
            f"{env_var} is not set. Put it in your environment or in a .env file "
            f"(git-ignored). AutoProbe never accepts a key as a CLI argument or in "
            f"a config file."
        )
    return key


def load_dotenv_if_present(path: str = ".env") -> None:
    """Populate the environment from a .env file without echoing anything.

    Values already in the environment win, so an explicit export is never
    overridden by a stale file.
    """
    from pathlib import Path

    source = Path(path)
    if not source.exists():
        return
    for line in source.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value


_trust_store_injected = False


def enable_system_trust_store() -> bool:
    """Verify TLS against the OS trust store instead of certifi's bundle.

    Behind a TLS-inspecting corporate proxy, the chain is re-signed by an internal
    CA that the OS trusts and certifi does not, so every request fails with
    CERTIFICATE_VERIFY_FAILED. This fixes that by *adding* the machine's trusted
    roots -- verification stays on. Disabling it instead would hide a real
    man-in-the-middle just as effectively as it hides this one.

    Idempotent, and a no-op when truststore is unavailable.
    """
    global _trust_store_injected
    if _trust_store_injected:
        return True
    try:
        import truststore
    except ImportError:  # pragma: no cover - depends on the environment
        return False
    truststore.inject_into_ssl()
    _trust_store_injected = True
    return True


def is_transient(error: Exception) -> bool:
    """Whether a second attempt could plausibly succeed.

    Rate limits, timeouts, dropped connections and 5xx are worth retrying. A 400
    or a 401 is not: the request is wrong, and sending it again spends the budget
    twice on the same mistake.
    """
    from openai import (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )

    if isinstance(
        error, (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
    ):
        return True
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and status >= 500


def _to_openai_message(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role}
    if message.role == "tool":
        payload["tool_call_id"] = message.tool_call_id
        payload["content"] = message.content or ""
        return payload

    payload["content"] = message.content
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.raw_arguments or json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
        # The API rejects a null content alongside tool calls.
        payload["content"] = message.content or ""
    return payload


def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    """Convert the API's tool calls, keeping unparseable arguments as evidence.

    Malformed JSON is the *model's* failure, not ours: it is recorded on the call
    and passed to the scorer, never raised.
    """
    calls: list[ToolCall] = []
    for index, raw in enumerate(raw_calls or []):
        function = getattr(raw, "function", None)
        name = getattr(function, "name", None) or "unknown"
        arguments_text = getattr(function, "arguments", None) or ""
        parsed: dict[str, Any] = {}
        parse_error: str | None = None
        try:
            decoded = json.loads(arguments_text) if arguments_text else {}
            if isinstance(decoded, dict):
                parsed = decoded
            else:
                parse_error = f"arguments were {type(decoded).__name__}, expected an object"
        except json.JSONDecodeError as error:
            parse_error = f"{error.msg} (line {error.lineno} column {error.colno})"

        calls.append(
            ToolCall(
                call_id=getattr(raw, "id", None) or f"call-{index}",
                name=name,
                arguments=parsed,
                raw_arguments=arguments_text,
                parse_error=parse_error,
            )
        )
    return calls


def _extract_usage(response: Any) -> TokenUsage:
    """Read the provider's own usage report. Never estimated after the fact."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=min(cached, input_tokens),
        output_tokens=output_tokens,
    )


class OpenAIModelClient(ModelClient):
    """A real, paid model. Bounded by the ledger on both sides of every call."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        ledger: BudgetLedger | None = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        client: Any = None,
        sleep: Any = time.sleep,
    ) -> None:
        super().__init__(config.name)
        self.config = config
        self.ledger = ledger
        self._sleep = sleep
        self._client = client
        self._api_key_env = api_key_env

    def __repr__(self) -> str:  # pragma: no cover - defensive, never carries a key
        return f"OpenAIModelClient(model={self.model_name!r})"

    @property
    def client(self) -> Any:
        """The SDK client, built on first use so offline construction stays free."""
        if self._client is None:
            from openai import OpenAI

            enable_system_trust_store()
            self._client = OpenAI(
                api_key=_load_api_key(self._api_key_env),
                base_url=os.environ.get(DEFAULT_BASE_URL_ENV) or None,
                timeout=self.config.timeout_seconds,
                max_retries=0,  # retries are ours, so the ledger sees every attempt
            )
        return self._client

    # -- the call ------------------------------------------------------------- #

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        payload_messages = [_to_openai_message(message) for message in messages]
        request: dict[str, Any] = {
            "model": self.config.name,
            "messages": payload_messages,
            "max_completion_tokens": self.config.max_output_tokens,
        }
        # Omitted entirely when None: several models accept only their default and
        # reject an explicit value outright.
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if tools:
            request["tools"] = tools
        if self.config.seed is not None:
            request["seed"] = self.config.seed

        self._reserve(payload_messages)
        response = self._send(request)
        usage = _extract_usage(response)
        if self.ledger is not None:
            self.ledger.record(self.config.name, usage)

        choice = response.choices[0] if getattr(response, "choices", None) else None
        message = getattr(choice, "message", None)
        return ModelResponse(
            content=getattr(message, "content", None),
            tool_calls=_parse_tool_calls(getattr(message, "tool_calls", None)),
            usage=usage,
            model=getattr(response, "model", self.config.name),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    def complete_structured(
        self, messages: list[Message], schema: dict[str, Any], schema_name: str = "response"
    ) -> dict[str, Any]:
        """Structured output, for the Phase 9 scientist. Returns the decoded object."""
        payload_messages = [_to_openai_message(message) for message in messages]
        request: dict[str, Any] = {
            "model": self.config.name,
            "messages": payload_messages,
            "max_completion_tokens": self.config.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        }
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature

        self._reserve(payload_messages)
        response = self._send(request)
        usage = _extract_usage(response)
        if self.ledger is not None:
            self.ledger.record(self.config.name, usage)

        content = getattr(response.choices[0].message, "content", None) or ""
        try:
            return json.loads(content)
        except json.JSONDecodeError as error:
            # The model's failure, not the transport's: surface it as a value error
            # so the generator can retry with feedback rather than treating it as
            # an outage.
            raise ValueError(f"structured output was not valid JSON: {error.msg}") from error

    # -- internals ------------------------------------------------------------ #

    def _reserve(self, payload_messages: list[dict[str, Any]]) -> None:
        """Refuse the call before sending if its worst case breaches the ceiling."""
        if self.ledger is None:
            return
        approximate_input = estimate_tokens(json.dumps(payload_messages, ensure_ascii=False))
        self.ledger.ensure_can_start(
            self.config.name, approximate_input, self.config.max_output_tokens
        )

    def _send(self, request: dict[str, Any]) -> Any:
        """Send with bounded retries, and only for errors worth retrying."""
        attempts = max(1, min(MAX_ATTEMPTS, self.config.max_retries + 1))
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                return self.client.chat.completions.create(**request)
            except Exception as error:
                last_error = error
                if not is_transient(error):
                    raise ModelClientError(
                        f"{type(error).__name__} calling {self.config.name}: {error}"
                    ) from error
                if attempt == attempts - 1:
                    break
                delay = BASE_BACKOFF_SECONDS * (2**attempt)
                self._sleep(delay + random.uniform(0, delay / 2))

        raise TransientModelError(
            f"{self.config.name} failed after {attempts} attempt(s): "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error


def build_client(config: ModelConfig, ledger: BudgetLedger | None = None) -> ModelClient:
    """The right client for a model config. Offline providers never touch the network."""
    if config.provider == "openai":
        return OpenAIModelClient(config, ledger=ledger)
    if config.provider == "mock":
        from autoprobe.evaluation.model_client import MockModelClient

        return MockModelClient(model_name=config.name)
    raise ValueError(
        f"provider {config.provider!r} has no live client; use 'openai', or 'mock' offline"
    )
