"""Answer models: one ordered fallback chain, a call cap checked before every send, and a record of who answered.

Which model wrote an answer matters: a measured run must come from one model, so an answer that quietly
came from a fallback would corrupt it without any visible error. So every reply comes back with the tier
that served it, every attempt made on the way, and why each earlier attempt failed. A measured run calls
`generate(..., allow_fallback=False)`.

The chain, in order: the hosted Gemini model on Google Cloud (Vertex, location `global`), a free hosted
model on OpenRouter, then a local Ollama model (no account needed, so a fresh clone can answer).

Failure rules (lifted from the earlier retrieval project's provider code, which measured why each exists):
- only TRANSIENT failures (a server error, a timeout) are retried, a bounded number of times per tier;
- a rate limit or a permanent failure moves to the next tier at once;
- each client's own hidden retries are switched off, so this is the only place retries happen (a client
  retrying quietly turns a rate limit into what looks like a hang and adds unseen waiting to every timing);
- a failure is recorded as the error's type and HTTP status, never its message (some providers echo part
  of a key back in an authentication error).

The call cap: a `CallCap` counts every send across a whole run, resumes included, and refuses BEFORE a
request leaves when the allowance is used up, so a bug that loops costs nothing beyond the allowance.

Changes from the earlier code: the cap lives here (every call goes through the chain), cost is priced from
recorded tokens including thinking tokens (`pricing.py`), and the Ollama tier sets its context window
explicitly (8,192 tokens), because when a prompt outgrows Ollama's default it silently drops the START of
the prompt, where the rules are.
"""

from __future__ import annotations

# json: Ollama's model list
import json

# logging: one warning line per failed or skipped tier
import logging

# os: which environment variables are set (names only are ever reported)
import os

# time: attempt timings and the pause before a retry
import time

# urllib.request: Ollama's local model list, without another client library
import urllib.request

# Callable, Mapping, Sequence: injectable builders and environments (tests use fakes)
from collections.abc import Callable, Mapping, Sequence

# dataclass: tiers, attempts, generations
from dataclasses import asdict, dataclass, field

# httpx: what the Ollama client raises when its local server cannot be reached or is too slow
import httpx

# Expired or missing Application Default Credentials surface as these, not as HTTP errors
from google.auth.exceptions import DefaultCredentialsError, RefreshError

# One factory for every provider: the provider string picks the integration class
from langchain.chat_models import init_chat_model

# Provider-neutral error types: the Google and OpenAI integrations raise subclasses, each marked retryable
# or not, which is the most reliable failure signal available
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_core.messages import AIMessage, BaseMessage

# The Ollama integration raises this instead of the neutral types
from ollama import ResponseError

from navigator.generation.pricing import call_cost
from navigator.generation.prompt import reply_text

logger = logging.getLogger(__name__)

# What a failure means for the chain.
TRANSIENT = "transient"  # retry this tier, within its limit, then move on
RATE_LIMITED = "rate_limited"  # move to the next tier at once
PERMANENT = "permanent"  # move to the next tier at once

RETRY_BACKOFF_S = 2.0  # a pause for a momentary hiccup, not for waiting out an outage
OLLAMA_PROBE_TIMEOUT_S = 2.0  # the server is local: slower than this means it is not running
DEFAULT_VERTEX_LOCATION = "global"  # only `global` serves the Gemini 3 line (regional endpoints fail "not found")
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Settings read back from a constructed model for the record. An allow-list, so nothing secret (keys,
# credentials, the Google Cloud project id) can be copied into a record.
RECORDED_SETTINGS = (
    "temperature",
    "thinking_level",
    "num_ctx",
    "max_retries",
    "timeout",
    "request_timeout",
    "location",
    "base_url",
    "openai_api_base",
)

# Plain-language pointers for failures a person can fix. Static text only.
HINTS: tuple[tuple[type[BaseException], str], ...] = (
    (ModelAuthenticationError, "the credentials were rejected"),
    (ModelPermissionDeniedError, "the credentials lack permission for this model"),
    (ModelNotFoundError, "the model is not available to this account or location"),
    (RefreshError, "sign in again: gcloud auth application-default login"),
    (DefaultCredentialsError, "no Google credentials: gcloud auth application-default login"),
)


@dataclass(frozen=True)
class ProviderTier:
    """One rung of the chain: which model, through which integration, with which limits and settings."""

    name: str
    model: str
    provider: str
    requires_env: tuple[str, ...] = ()
    timeout_s: float = 60.0
    retries: int = 1
    base_url: str | None = None
    api_key_env: str | None = None
    settings: dict[str, object] = field(default_factory=dict)
    thinking_in_output: bool = True  # whether this provider's output_tokens already include thinking


# The OpenRouter free model, picked and dated because free models are withdrawn without notice: picked
# 2026-11-18 from OpenRouter's live model list after a test call answered (the earlier project's free model
# answered "not found" the same day). If it starts failing, the tier records the failure and the chain moves
# on; pick again from the live list.
OPENROUTER_MODEL: str | None = "nvidia/nemotron-3-ultra-550b-a55b:free"

VERTEX = ProviderTier(
    name="vertex",
    model="gemini-3.8-flash",
    provider="google_genai",
    requires_env=("GOOGLE_CLOUD_PROJECT",),
    timeout_s=60.0,
    retries=1,
    settings={
        # Google's guidance for the Gemini 3 line is 1.0: lower values can make the model loop; set
        # explicitly so the record states what ran rather than the connector's own default.
        "temperature": 1.0,
        # Reading five passages needs little reasoning; less thinking is faster and cheaper.
        "thinking_level": "low",
    },
    # The Google connector reports output_tokens = visible output + thinking tokens (read in its source,
    # langchain-google-genai 4.5.0), so thinking is already inside the output count and priced once.
    thinking_in_output=True,
)
OLLAMA = ProviderTier(
    name="ollama",
    model="qwen2.5:7b",
    provider="ollama",
    timeout_s=180.0,  # covers loading the model into memory on the first call
    retries=0,  # the server is local: a failure will not clear up a moment later
    settings={"num_ctx": 8192},  # explicit window: Ollama drops the START of an over-long prompt, silently
)


def openrouter_tier(model: str | None = OPENROUTER_MODEL) -> ProviderTier:
    """The free hosted rung (its model is None until picked, which makes the tier report 'not configured')."""
    return ProviderTier(
        name="openrouter",
        model=model or "",
        provider="openai",
        requires_env=("OPENROUTER_API_KEY",),
        timeout_s=60.0,
        retries=1,
        base_url=OPENROUTER_BASE_URL,
        api_key_env="OPENROUTER_API_KEY",
    )


def generation_chain() -> tuple[ProviderTier, ...]:
    """The chain in order: hosted Gemini, the free hosted model, the local model."""
    return (VERTEX, openrouter_tier(), OLLAMA)


class EmptyReply(RuntimeError):
    """A provider answered with no text at all (for example a reply blocked by a safety filter)."""


class CallCapExceeded(RuntimeError):
    """The run's allowance of calls is used up; nothing further was sent."""


class ProvidersExhausted(RuntimeError):
    """No tier produced a reply; carries every attempt (already free of provider error messages)."""

    def __init__(self, attempts: Sequence[Attempt]):
        self.attempts = tuple(attempts)
        summary = "; ".join(f"{a.provider} {a.outcome}: {a.reason}" for a in self.attempts)
        super().__init__(f"no provider produced a reply ({summary})")


@dataclass(frozen=True)
class Attempt:
    """One try at one tier: served, failed or skipped, why (type and status only), and how long it took."""

    provider: str
    model: str
    outcome: str
    reason: str = ""
    kind: str = ""
    elapsed_s: float = 0.0


@dataclass
class CallCap:
    """A run's allowance of sends, counted across the whole run (a resume starts from `already_sent`)."""

    cap: int
    sent: int = 0

    def take(self) -> None:
        """Count one send, or refuse BEFORE it leaves when the allowance is used up."""
        if self.sent >= self.cap:
            raise CallCapExceeded(f"this run's allowance of {self.cap} calls is used up; nothing further sent")
        self.sent += 1


@dataclass(frozen=True)
class Generation:
    """A reply plus how it was obtained: tier, model, settings read back, every attempt, the primary tier."""

    message: AIMessage
    provider: str
    model: str
    settings: dict[str, object]
    attempts: tuple[Attempt, ...]
    primary: str
    thinking_in_output: bool = True

    @property
    def text(self) -> str:
        return reply_text(self.message.content)

    @property
    def fell_back(self) -> bool:
        """Whether a tier other than the primary wrote this reply."""
        return self.provider != self.primary

    @property
    def usage(self) -> dict:
        """Input, output and thinking tokens as the provider reported them (0 when not reported)."""
        raw = dict(self.message.usage_metadata or {})
        details = raw.get("output_token_details") or {}
        return {
            "input_tokens": raw.get("input_tokens") or 0,
            "output_tokens": raw.get("output_tokens") or 0,
            "thinking_tokens": details.get("reasoning") or 0,
        }

    @property
    def cost_usd(self) -> float | None:
        """Dollars for this reply's tokens, None when its model has no listed price (never a zero)."""
        return call_cost(self.model, self.usage, self.thinking_in_output)

    @property
    def seconds(self) -> float:
        """The serving attempt's time (failed attempts are in `attempts`)."""
        return self.attempts[-1].elapsed_s

    def to_dict(self) -> dict:
        """A JSON-safe record of this generation."""
        return {
            "provider": self.provider,
            "model": self.model,
            "reported_model": self.message.response_metadata.get("model_name"),
            "fell_back": self.fell_back,
            "settings": self.settings,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "seconds": round(self.seconds, 3),
            "attempts": [asdict(a) for a in self.attempts],
        }


def _status_code(error: BaseException) -> int | None:
    """An HTTP status on the error or on the error it was raised from, when either carries one."""
    for candidate in (error, error.__cause__):
        if candidate is None:
            continue
        for name in ("status_code", "code"):
            value = getattr(candidate, name, None)
            if isinstance(value, int) and 100 <= value < 600:
                return value
    return None


def classify_error(error: BaseException) -> tuple[str, str]:
    """(kind, reason) for a failure: TRANSIENT, RATE_LIMITED or PERMANENT, and type + status + hint only."""
    status = _status_code(error)
    reason = type(error).__name__ + (f" HTTP {status}" if status else "")
    for error_type, hint in HINTS:
        if isinstance(error, error_type):
            reason += f" ({hint})"
            break
    if isinstance(error, ModelRateLimitError):
        return RATE_LIMITED, reason
    if isinstance(error, ModelError):
        return (TRANSIENT if error.is_retryable else PERMANENT), reason
    if isinstance(error, ResponseError):
        if error.status_code == 429:
            return RATE_LIMITED, reason
        return (TRANSIENT if error.status_code >= 500 else PERMANENT), reason
    if isinstance(error, httpx.TimeoutException):
        return TRANSIENT, reason  # a response that did not finish in time may succeed on a second try
    if isinstance(error, httpx.TransportError):
        return PERMANENT, reason + " (server not reachable)"
    return PERMANENT, reason  # unknown: retrying something not understood only delays the fallback


def ollama_base_url(env: Mapping[str, str] = os.environ) -> str:
    """The local Ollama address, without the `/v1` suffix other tools use (this code uses Ollama's own API)."""
    return (env.get("OLLAMA_API_BASE") or DEFAULT_OLLAMA_BASE_URL).rstrip("/").removesuffix("/v1")


def ollama_models(base_url: str, timeout: float = OLLAMA_PROBE_TIMEOUT_S) -> set[str]:
    """The model names an Ollama server has pulled; OSError when it cannot be reached."""
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as response:
        payload = json.load(response)
    return {entry.get("name") for entry in payload.get("models", [])}


def skip_reason(tier: ProviderTier, env: Mapping[str, str] = os.environ) -> str | None:
    """Why a tier cannot be used right now (variable NAMES only, never values), or None."""
    if not tier.model:
        return "not configured: no model picked"
    missing = [name for name in tier.requires_env if not env.get(name)]
    if missing:
        return "not configured: " + ", ".join(missing)
    if tier.provider == "ollama":
        base_url = ollama_base_url(env)
        try:
            available = ollama_models(base_url)
        except (OSError, ValueError):
            return f"Ollama is not reachable at {base_url}"
        if tier.model not in available:
            return f"model {tier.model} is not pulled in Ollama"
    return None


def model_kwargs(tier: ProviderTier, env: Mapping[str, str] = os.environ) -> dict[str, object]:
    """Constructor arguments for a tier: hidden retries off, the time limit applied. Contacts nothing."""
    kwargs: dict[str, object] = dict(tier.settings)
    if tier.provider == "google_genai":
        kwargs.update(
            vertexai=True,  # Application Default Credentials, billed to the Google Cloud project
            project=env["GOOGLE_CLOUD_PROJECT"],
            location=env.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_VERTEX_LOCATION,
            # 1, not 0: the connector passes it on as a total attempt count, and the SDK reads 0 as
            # "use the default", which retries several times.
            max_retries=1,
            timeout=tier.timeout_s,
        )
    elif tier.provider == "openai":
        kwargs.update(
            base_url=tier.base_url,
            api_key=env[tier.api_key_env] if tier.api_key_env else None,
            max_retries=0,
            timeout=tier.timeout_s,
        )
    elif tier.provider == "ollama":
        kwargs.update(base_url=ollama_base_url(env), client_kwargs={"timeout": tier.timeout_s})
    else:
        raise ValueError(f"no construction rules for provider {tier.provider!r}")
    return kwargs


def build_model(tier: ProviderTier):
    """The chat model for one tier (constructed only when the tier is first used)."""
    return init_chat_model(tier.model, model_provider=tier.provider, **model_kwargs(tier))


def effective_settings(model) -> dict[str, object]:
    """The recordable settings read back from a constructed model (what actually ran)."""
    settings = {}
    for name in RECORDED_SETTINGS:
        value = getattr(model, name, None)
        if isinstance(value, str | int | float | bool):
            settings[name] = value
    return settings


class ProviderChain:
    """The ordered fallback chain; `build`, `skip` and `sleep` are replaceable so tests run it on fakes."""

    def __init__(
        self,
        tiers: Sequence[ProviderTier] | None = None,
        cap: CallCap | None = None,
        *,
        build: Callable[[ProviderTier], object] | None = None,
        skip: Callable[[ProviderTier], str | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.tiers = tuple(tiers if tiers is not None else generation_chain())
        if not self.tiers:
            raise ValueError("a provider chain needs at least one tier")
        self.cap = cap
        self._build = build or build_model
        self._skip = skip or skip_reason
        self._sleep = sleep
        self._models: dict[str, object] = {}

    @property
    def primary(self) -> ProviderTier:
        return self.tiers[0]

    def _model_for(self, tier: ProviderTier):
        if tier.name not in self._models:
            self._models[tier.name] = self._build(tier)
        return self._models[tier.name]

    def generate(self, messages: Sequence[BaseMessage], *, allow_fallback: bool = True) -> Generation:
        """One reply, trying tiers in order; `allow_fallback=False` tries the primary only (measured runs).

        Raises:
            CallCapExceeded: the run's allowance is used up (checked before each send).
            ProvidersExhausted: no tier produced a reply.
        """
        attempts: list[Attempt] = []
        for tier in self.tiers if allow_fallback else self.tiers[:1]:
            reason = self._skip(tier)
            if reason:
                attempts.append(Attempt(tier.name, tier.model, "skipped", reason))
                logger.warning("%s skipped: %s", tier.name, reason)
                continue
            # Broad on purpose, here and below: one tier failing in ANY way moves on to the next rather than
            # crashing the request; every error is still classified and recorded.
            try:
                model = self._model_for(tier)
            except Exception as error:  # noqa: BLE001 - a construction failure is a recorded attempt
                _, why = classify_error(error)
                attempts.append(Attempt(tier.name, tier.model, "failed", f"construction: {why}", PERMANENT))
                continue
            for number in range(tier.retries + 1):
                if self.cap is not None:
                    self.cap.take()  # before the request leaves
                started = time.monotonic()
                try:
                    message = model.invoke(list(messages))
                    if not reply_text(message.content).strip():
                        raise EmptyReply("the provider returned no text")
                except Exception as error:  # noqa: BLE001 - every provider failure is classified and recorded
                    kind, why = classify_error(error)
                    attempts.append(Attempt(tier.name, tier.model, "failed", why, kind, time.monotonic() - started))
                    if kind == TRANSIENT and number < tier.retries:
                        self._sleep(RETRY_BACKOFF_S)
                        continue
                    logger.warning("%s failed: %s", tier.name, why)
                    break
                attempts.append(Attempt(tier.name, tier.model, "served", elapsed_s=time.monotonic() - started))
                return Generation(
                    message=message,
                    provider=tier.name,
                    model=tier.model,
                    settings=effective_settings(model),
                    attempts=tuple(attempts),
                    primary=self.primary.name,
                    thinking_in_output=tier.thinking_in_output,
                )
        raise ProvidersExhausted(attempts)
