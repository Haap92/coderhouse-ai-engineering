"""Prueba generación completa y streaming con el proveedor configurado."""

import asyncio

from pydantic import ValidationError

from clients import LLMClientError
from manager import AsyncLLMManager
from retry import generate_with_retries
from schemas import ChatMessage


async def main() -> None:
    try:
        client = AsyncLLMManager.create_client()
    except (ValueError, ValidationError) as error:
        print(f"Configuración: {error}")
        return

    messages = [ChatMessage(role="user", content="¿Qué es la entropía?")]
    try:
        print("Respuesta completa:")
        response = await generate_with_retries(client, messages)
        print(f"[{response.provider}] {response.content}")
        print("\nStreaming:")
        async for fragment in client.stream(messages):
            print(fragment, end="", flush=True)
        print()
    except LLMClientError as error:
        print(f"\nError controlado [{error.code}]: {error}")
    finally:
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
