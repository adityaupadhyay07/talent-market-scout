"""Chat model access: structured output with retry and an optional fallback model."""

from __future__ import annotations

import logging
from typing import Any, Protocol, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel

log = logging.getLogger(__name__)

STRUCTURED_ATTEMPTS = 3
FALLBACK_ATTEMPTS = 2
MAX_OUTPUT_TOKENS = 8192


class StructuredOutputError(ValueError):
    """The model returned nothing parseable for the requested schema."""


class Models(Protocol):
    """What the graph needs from an LLM provider. Injected so tests can run offline."""

    name: str

    def structured(self, schema: type[BaseModel]) -> Runnable: ...

    def with_tools(self, tools: Sequence[BaseTool]) -> Runnable: ...


def _require(schema: type[BaseModel]) -> RunnableLambda:
    def check(value: Any) -> BaseModel:
        if isinstance(value, schema):
            return value
        if isinstance(value, dict):
            return schema.model_validate(value)
        raise StructuredOutputError(f"model returned no valid {schema.__name__}")

    return RunnableLambda(check, name=f"require_{schema.__name__}")


class LangChainModels:
    def __init__(self, model: str, fallback_model: str | None = None) -> None:
        from langchain.chat_models import init_chat_model

        self.name = model + (f" (fallback: {fallback_model})" if fallback_model else "")
        self._primary: BaseChatModel = init_chat_model(model, timeout=120, max_retries=2, max_tokens=MAX_OUTPUT_TOKENS)
        self._fallback: BaseChatModel | None = (
            init_chat_model(fallback_model, timeout=120, max_retries=2, max_tokens=MAX_OUTPUT_TOKENS) if fallback_model else None
        )

    def _structured_for(self, model: BaseChatModel, schema: type[BaseModel], attempts: int) -> Runnable:
        return (model.with_structured_output(schema) | _require(schema)).with_retry(
            stop_after_attempt=attempts, wait_exponential_jitter=True
        )

    def structured(self, schema: type[BaseModel]) -> Runnable:
        runnable = self._structured_for(self._primary, schema, STRUCTURED_ATTEMPTS)
        if self._fallback is not None:
            runnable = runnable.with_fallbacks([self._structured_for(self._fallback, schema, FALLBACK_ATTEMPTS)])
        return runnable

    def with_tools(self, tools: Sequence[BaseTool]) -> Runnable:
        runnable: Runnable = self._primary.bind_tools(list(tools)).with_retry(
            stop_after_attempt=STRUCTURED_ATTEMPTS, wait_exponential_jitter=True
        )
        if self._fallback is not None:
            runnable = runnable.with_fallbacks(
                [self._fallback.bind_tools(list(tools)).with_retry(stop_after_attempt=FALLBACK_ATTEMPTS)]
            )
        return runnable
