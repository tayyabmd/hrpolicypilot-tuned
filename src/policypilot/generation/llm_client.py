"""LM Studio (OpenAI-compatible) client.

Provides synchronous and streaming chat completions, plus a health probe.
Wraps the official ``openai`` SDK with retries via ``tenacity``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from policypilot.config import Settings, get_settings
from policypilot.exceptions import LLMError, LLMUnavailableError

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin wrapper over an OpenAI-compatible chat completions endpoint."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        try:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self._settings.lm_studio_base_url,
                api_key=self._settings.lm_studio_api_key,
                timeout=self._settings.lm_studio_timeout,
            )
        except Exception as exc:  # pragma: no cover
            raise LLMError(f"failed to initialise OpenAI client: {exc}") from exc

    # ------------------------------------------------------------------ health

    def health(self) -> bool:
        """Return ``True`` if the LM Studio endpoint responds to ``/models``."""
        try:
            self._client.models.list()
            return True
        except Exception as exc:
            logger.warning("LM Studio health check failed: %s", exc)
            return False

    # ------------------------------------------------------------------ chat

    @retry(
        retry=retry_if_exception_type(LLMUnavailableError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def chat(self, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
        """Run a synchronous chat completion and return the full message string.

        Args:
            messages: OpenAI-style ``[{"role": ..., "content": ...}, ...]`` list.
            temperature: Sampling temperature; default 0.1 for grounded answers.

        Raises:
            LLMUnavailableError: When the endpoint is unreachable (retried).
            LLMError: When the endpoint returns an unusable response.
        """
        try:
            resp = self._client.chat.completions.create(
                model=self._settings.lm_studio_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                stream=False,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("connection", "timeout", "unreachable", "refused")):
                raise LLMUnavailableError(f"LM Studio unreachable: {exc}") from exc
            raise LLMError(f"LLM call failed: {exc}") from exc

        try:
            return resp.choices[0].message.content or ""
        except (AttributeError, IndexError) as exc:
            raise LLMError(f"malformed LLM response: {exc}") from exc

    def chat_stream(
        self, messages: list[dict[str, str]], temperature: float = 0.1
    ) -> Iterator[str]:
        """Stream a chat completion, yielding token chunks as they arrive."""
        try:
            stream = self._client.chat.completions.create(
                model=self._settings.lm_studio_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                stream=True,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("connection", "timeout", "unreachable", "refused")):
                raise LLMUnavailableError(f"LM Studio unreachable: {exc}") from exc
            raise LLMError(f"LLM stream failed: {exc}") from exc

        return _yield_chunks(stream)


def _yield_chunks(stream: Iterable[Any]) -> Iterator[str]:
    for event in stream:
        try:
            delta = event.choices[0].delta.content
        except (AttributeError, IndexError):
            continue
        if delta:
            yield delta
