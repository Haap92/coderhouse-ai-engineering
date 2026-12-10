"""Factory de clientes LLM con una interfaz común y claves protegidas."""

import asyncio
from abc import ABC, abstractmethod
from enum import Enum

from typing import Self

from anthropic import AnthropicError, AsyncAnthropic
from openai import AsyncOpenAI, OpenAIError
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-haiku-4-5-20251001"

    @model_validator(mode="after")
    def require_a_key(self) -> Self:
        keys = (self.openai_api_key, self.anthropic_api_key)
        if not any(key is not None and key.get_secret_value().strip() for key in keys):
            raise ValueError("Se requiere al menos una API key no vacía")
        return self


class LLMClientError(RuntimeError):
    """Error común para fallos de comunicación con cualquier proveedor."""


class BaseLLMClient(ABC):
    @abstractmethod
    async def chat(self, prompt: str) -> str:
        """Devuelve solo el texto generado por el proveedor."""


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: SecretStr, model: str) -> None:
        self.client = AsyncOpenAI(api_key=api_key.get_secret_value())
        self.model = model

    async def chat(self, prompt: str) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except OpenAIError as error:
            raise LLMClientError("Falló la llamada a OpenAI") from error
        if not response.choices:
            return ""
        return response.choices[0].message.content or ""


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: SecretStr, model: str) -> None:
        self.client = AsyncAnthropic(api_key=api_key.get_secret_value())
        self.model = model

    async def chat(self, prompt: str) -> str:
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
        except AnthropicError as error:
            raise LLMClientError("Falló la llamada a Anthropic") from error
        return "".join(
            block.text for block in response.content if block.type == "text"
        )


class LLMFactory:
    @staticmethod
    def create_client(provider: Provider, config: LLMConfig) -> BaseLLMClient:
        if provider == Provider.OPENAI:
            key = config.openai_api_key
            if key is None or not key.get_secret_value().strip():
                raise ValueError("Falta OPENAI_API_KEY para usar OpenAI")
            return OpenAIClient(key, config.openai_model)

        if provider == Provider.ANTHROPIC:
            key = config.anthropic_api_key
            if key is None or not key.get_secret_value().strip():
                raise ValueError("Falta ANTHROPIC_API_KEY para usar Anthropic")
            return AnthropicClient(key, config.anthropic_model)

        raise ValueError(f"Proveedor no soportado: {provider}")


async def main() -> None:
    # Clave ficticia: crear el cliente no envía ninguna solicitud a la API.
    config = LLMConfig(openai_api_key=SecretStr("sk-dummy"), anthropic_api_key=None)
    client = LLMFactory.create_client(Provider.OPENAI, config)
    print(f"Cliente de OpenAI creado: {type(client).__name__}")

    # Demuestra que la validación ocurre antes de crear el SDK de Anthropic.
    try:
        LLMFactory.create_client(Provider.ANTHROPIC, config)
    except ValueError as error:
        print(f"Error esperado: {error}")


if __name__ == "__main__":
    asyncio.run(main())
