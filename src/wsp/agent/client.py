import re
from collections.abc import Callable
from time import sleep
from typing import TypeVar

import openai
from pydantic import BaseModel, ValidationError

from wsp.config import OpenAISettings, TokenRates
from wsp.errors import WspError
from wsp.experiments.budget import RunBudget, token_cost
from wsp.utils.hashing import fingerprint

T = TypeVar("T", bound=BaseModel)
STANDARD_TIER = "default"
# Explicit mode without any cache breakpoint keeps benchmark data out of the prompt cache.
NO_PROMPT_CACHE = {"mode": "explicit", "ttl": "30m"}


class ApiFailure(WspError):
    def __init__(self, http_status: int | None = None):
        self.http_status = http_status
        status = f" (HTTP {http_status})" if http_status else ""
        super().__init__(
            f"OpenAI request failed{status}; check credentials, model access, and limits."
        )


def _usage(response) -> dict:
    u = getattr(response, "usage", None)
    if u is None:
        return {}
    result = {}
    for key, response_key, chat_key in (
        ("input_tokens", "input_tokens", "prompt_tokens"),
        ("output_tokens", "output_tokens", "completion_tokens"),
    ):
        result[key] = getattr(u, response_key, getattr(u, chat_key, None))
    inputs = getattr(u, "input_tokens_details", getattr(u, "prompt_tokens_details", None))
    outputs = getattr(u, "output_tokens_details", getattr(u, "completion_tokens_details", None))
    result["cached_input_tokens"] = getattr(inputs, "cached_tokens", 0) or 0
    result["reasoning_tokens"] = getattr(outputs, "reasoning_tokens", 0) or 0
    result["cache_write_tokens"] = getattr(inputs, "cache_write_tokens", 0) or 0
    details = getattr(inputs, "cache_write_tokens_details", None)
    result["long_cache_write_tokens"] = (
        getattr(details, "ttl_12h_tokens", result["cache_write_tokens"]) or 0
    )
    if (
        any(type(x) is not int or x < 0 for x in result.values())
        or result["cached_input_tokens"] + result["cache_write_tokens"] > result["input_tokens"]
        or result["long_cache_write_tokens"] > result["cache_write_tokens"]
        or result["reasoning_tokens"] > result["output_tokens"]
    ):
        return {}
    return result


class OpenAITransport:
    """Shared accounting, separate instantiations and prompts for judge and researcher."""

    def __init__(
        self,
        settings: OpenAISettings,
        key: str,
        budget: RunBudget,
        *,
        client=None,
        sleeper: Callable[[float], None] = sleep,
    ):
        if not key.strip():
            raise WspError("An OpenAI API key is required.")
        self.settings = settings
        self.budget = budget
        self.client = client or openai.OpenAI(
            api_key=key,
            base_url="https://api.openai.com/v1",
            timeout=settings.timeout_seconds,
            max_retries=0,
            # The project-scoped key selects the project. Never inherit a shared
            # OpenAI-Project/Organization header from the operator's environment.
            default_headers={"OpenAI-Project": openai.omit, "OpenAI-Organization": openai.omit},
            http_client=openai.DefaultHttpxClient(trust_env=False, follow_redirects=False),
        )
        self.sleep = sleeper

    def request(
        self,
        kind: str,
        model: str,
        operation: Callable,
        rates: TokenRates | None,
        *,
        audit: dict | None = None,
        payload: dict | None = None,
    ):
        for n in range(self.settings.max_attempts):
            key = self.budget.begin_api(kind, model, audit=audit, rates=rates, payload=payload)
            try:
                response = operation()
            except openai.APIError as exc:
                status = getattr(exc, "status_code", None)
                retryable = (
                    isinstance(exc, openai.APIConnectionError)
                    or status in {408, 409, 429}
                    or (status is not None and status >= 500)
                ) and getattr(exc, "code", None) not in {"insufficient_quota", "billing_hard_limit_reached"}
                self.budget.finish_api(key, outcome=type(exc).__name__, http_status=status)
                if retryable and n + 1 < self.settings.max_attempts:
                    self.budget.ensure_api()
                    self.sleep(min(16, 2**n))
                    continue
                raise ApiFailure(status) from None
            except Exception as exc:
                self.budget.finish_api(key, outcome=type(exc).__name__)
                raise ApiFailure() from None

            usage = _usage(response)
            self.budget.finish_api(
                key,
                outcome=getattr(response, "status", None) or "received",
                response_id=getattr(response, "id", None),
                actual_model=getattr(response, "model", None),
                request_id=getattr(response, "_request_id", None),
                usage=usage,
                estimated_usd=token_cost(rates, usage),
            )
            return response
        raise AssertionError("Configuration requires at least one attempt.")

    def structured(
        self,
        schema: type[T],
        system: str,
        observation: str,
        *,
        purpose: str,
        retain_payload: Callable[[dict], None] | None = None,
    ) -> T:
        config = self.settings
        args = {
            "model": config.model,
            "service_tier": STANDARD_TIER,
            "store": False,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": observation},
            ],
            "max_output_tokens": config.max_output_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                }
            },
        }
        if config.reasoning_effort is not None:
            args["reasoning"] = {"effort": config.reasoning_effort}
        if self.budget.study:
            args["prompt_cache_options"] = NO_PROMPT_CACHE
        if retain_payload is not None:
            retain_payload(args)
        response = self.request(
            purpose,
            config.model,
            lambda: self.client.responses.create(**args),
            config.usd_per_million,
            audit={"payload_sha256": fingerprint(args)} if retain_payload is not None else None,
            payload=args,
        )
        if response.status != "completed":
            raise WspError("OpenAI did not complete the structured response.")
        if self.budget.study:
            actual = getattr(response, "model", None)
            if not isinstance(actual, str) or not re.fullmatch(
                re.escape(config.model) + r"(?:-\d{4}-\d{2}-\d{2})?", actual
            ):
                raise WspError("The research response did not report the frozen model family.")
            self.budget.study.pin_research_model(actual)
        if not response.output_text:
            raise WspError("OpenAI returned no structured output (possibly a refusal).")
        try:
            return schema.model_validate_json(response.output_text)
        except ValidationError:
            raise WspError("OpenAI output did not match the required schema.") from None
