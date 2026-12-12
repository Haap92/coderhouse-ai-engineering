"""Proveedor falso con la misma respuesta y pausas que el ejemplo del profesor."""

import asyncio
from collections.abc import AsyncIterator, Sequence

from clients import BaseLLMClient
from schemas import ChatMessage, ModelResponse


RESPUESTA = "La entropía mide el desorden de un sistema. Cuanto más desordenado está, mayor es su entropía."


class MockClient(BaseLLMClient):
    async def generate(self, messages: Sequence[ChatMessage]) -> ModelResponse:
        await asyncio.sleep(0.5)
        return ModelResponse(provider="mock", content=RESPUESTA)

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        for palabra in RESPUESTA.split():
            await asyncio.sleep(0.1)
            yield palabra + " "

    async def aclose(self) -> None:
        pass
