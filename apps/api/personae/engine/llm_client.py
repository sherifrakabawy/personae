# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""AsyncLLMClient: async litellm wrapper with retries, token counting, and cost logging."""
import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Optional

import litellm

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0


class AsyncLLMClient:
    def __init__(self, llm_config: dict):
        self.model: str = llm_config.get("model", "gpt-4o-mini")
        self.temperature: float = float(llm_config.get("temperature", 0.7))
        self.max_tokens: int = int(llm_config.get("max_tokens", 256))
        self.seed: Optional[int] = llm_config.get("seed")
        self.max_retries = 6
        self.base_delay = 1.0

        if base_url := os.getenv("CUSTOM_LLM_BASE_URL"):
            litellm.api_base = base_url
        # Drop unsupported params (e.g. seed for Anthropic models) rather than failing
        litellm.drop_params = True
        # Resolve API key: prefer CUSTOM_LLM_API_KEY, fall back to ANTHROPIC_API_KEY.
        # Stored on self and passed explicitly to acompletion — litellm's global
        # api_key override does not apply to Anthropic-routed models.
        self._api_key: Optional[str] = (
            os.getenv("CUSTOM_LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or None
        )

    @staticmethod
    def _is_anthropic(model: str) -> bool:
        return model.startswith("claude") or model.startswith("anthropic/")

    @staticmethod
    def _apply_prompt_cache(messages: list[dict]) -> list[dict]:
        """
        For Anthropic models, reformat the system message so its content is a
        typed block with cache_control. This pins the system prompt server-side
        for 5 minutes — Q2 and Q3 for the same persona are cache hits at 10%
        of normal input token cost.

        Only transforms {"role": "system", "content": str} → content block form.
        If already a list (already formatted), leaves it unchanged.
        """
        result = []
        for msg in messages:
            if msg.get("role") == "system" and isinstance(msg.get("content"), str):
                result.append({
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": msg["content"],
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                })
            else:
                result.append(msg)
        return result

    async def complete(self, messages: list[dict]) -> LLMResponse:
        if self._is_anthropic(self.model):
            messages = self._apply_prompt_cache(messages)

        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self._api_key:
            kwargs["api_key"] = self._api_key

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = await litellm.acompletion(**kwargs)
                content = response.choices[0].message.content or ""
                usage = response.usage
                try:
                    cost = litellm.completion_cost(completion_response=response)
                except Exception:
                    cost = 0.0
                cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
                cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
                if cache_read:
                    logger.debug(
                        "Cache hit: %d read tokens (saved ~%.0f%% of input cost)",
                        cache_read,
                        cache_read / max(usage.prompt_tokens, 1) * 90,
                    )
                return LLMResponse(
                    content=content,
                    input_tokens=usage.prompt_tokens,
                    output_tokens=usage.completion_tokens,
                    cost_usd=cost,
                    model=response.model,
                    cache_creation_tokens=cache_creation,
                    cache_read_tokens=cache_read,
                )
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    exc_str = str(exc).lower()
                    is_rate_limit = (
                        "rate limit" in exc_str
                        or "rate_limit" in exc_str
                        or "429" in exc_str
                        or "overloaded" in exc_str
                        or "too many requests" in exc_str
                    )
                    if is_rate_limit:
                        delay = 30.0 * (2 ** min(attempt, 3))  # 30, 60, 120, 120s
                    else:
                        delay = self.base_delay * (2**attempt)
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs.",
                        attempt + 1,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error("LLM call failed after %d attempts.", self.max_retries)

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts"
        ) from last_error
