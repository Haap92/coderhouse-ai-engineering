"""Timeout y backoff para errores temporales en generación completa."""

import asyncio
from collections.abc import Sequence

from clients import BaseLLMClient, LLMClientError
from schemas import ChatMessage, ModelResponse


RETRYABLE_CODES = frozenset({"network", "rate_limit", "timeout"})


async def generate_with_retries(
    client: BaseLLMClient,
    messages: Sequence[ChatMessage],
    *,
    attempts: int = 3,
    timeout_seconds: float = 30,
    initial_delay: float = 2,
) -> ModelResponse:
    """Reintenta fallos temporales; propaga un error común tras el último intento."""

    if attempts < 1 or timeout_seconds <= 0 or initial_delay < 0:
        raise ValueError("attempts y timeout_seconds deben ser positivos; initial_delay no puede ser negativo")

    for attempt in range(attempts):
        try:
            async with asyncio.timeout(timeout_seconds):
                return await client.generate(messages)
        except TimeoutError:
            failure = LLMClientError("timeout", "La generación superó el tiempo de espera")
        except LLMClientError as error:
            if error.code not in RETRYABLE_CODES:
                raise
            failure = error

        if attempt == attempts - 1:
            raise failure
        await asyncio.sleep(initial_delay * (2**attempt))

    raise AssertionError("Bucle de reintentos finalizado inesperadamente")
