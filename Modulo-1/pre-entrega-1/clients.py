"""Interfaz común y clientes asíncronos de los SDK oficiales."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence

from anthropic import (
    APIConnectionError as AnthropicConnectionError,
    APIError as AnthropicAPIError,
    AuthenticationError as AnthropicAuthenticationError,
    AsyncAnthropic,
    RateLimitError as AnthropicRateLimitError,
)
from openai import (
    APIConnectionError as OpenAIConnectionError,
    APIError as OpenAIAPIError,
    APIStatusError as OpenAIStatusError,
    AuthenticationError as OpenAIAuthenticationError,
    AsyncOpenAI,
    RateLimitError as OpenAIRateLimitError,
)

from schemas import ChatMessage, ModelConfig, ModelResponse


class LLMClientError(Exception):
    """Error uniforme que puede capturar la aplicación consumidora."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _check_messages(messages: Sequence[ChatMessage]) -> None:
    if not messages:
        raise ValueError("Se requiere al menos un mensaje")
    if not all(isinstance(message, ChatMessage) for message in messages):
        raise TypeError("Todos los mensajes deben ser ChatMessage")


def _openai_error(error: OpenAIAPIError) -> LLMClientError:
    if isinstance(error, OpenAIRateLimitError):
        return LLMClientError("rate_limit", "OpenAI: límite de solicitudes o cuota agotada")
    if isinstance(error, OpenAIAuthenticationError):
        return LLMClientError("authentication", "OpenAI: clave API inválida")
    if isinstance(error, OpenAIConnectionError):
        return LLMClientError("network", "OpenAI: error de conexión")
    if isinstance(error, OpenAIStatusError):
        details = [f"HTTP {error.status_code}"]
        if isinstance(error.body, dict):
            for name in ("code", "param"):
                value = error.body.get(name)
                if isinstance(value, str) and value:
                    details.append(f"{name}: {value}")
        return LLMClientError("api", f"OpenAI: solicitud rechazada ({'; '.join(details)})")
    return LLMClientError("api", "OpenAI: la API rechazó la solicitud")


def _anthropic_error(error: AnthropicAPIError) -> LLMClientError:
    if isinstance(error, AnthropicRateLimitError):
        return LLMClientError("rate_limit", "Anthropic: límite de solicitudes o cuota agotada")
    if isinstance(error, AnthropicAuthenticationError):
        return LLMClientError("authentication", "Anthropic: clave API inválida")
    if isinstance(error, AnthropicConnectionError):
        return LLMClientError("network", "Anthropic: error de conexión")
    return LLMClientError("api", "Anthropic: la API rechazó la solicitud")


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(self, messages: Sequence[ChatMessage]) -> ModelResponse:
        """Devuelve la respuesta completa."""

    @abstractmethod
    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        """Devuelve fragmentos de texto mediante un generador asíncrono."""
        if False:  # pragma: no cover - declara la firma de generador asíncrono
            yield ""

    @abstractmethod
    async def aclose(self) -> None:
        """Cierra las conexiones del SDK."""


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, config: ModelConfig) -> None:
        self.client = AsyncOpenAI(api_key=api_key, max_retries=0)
        self.config = config

    def _params(self, messages: Sequence[ChatMessage]) -> dict:
        _check_messages(messages)
        params = {
            "model": self.config.model,
            "max_completion_tokens": self.config.max_tokens,
            "messages": [message.model_dump() for message in messages],
        }
        if self.config.model.startswith("gpt-6-luna"):
            # Luna admite temperatura cuando el razonamiento está desactivado.
            params["reasoning_effort"] = "none"
            params["temperature"] = self.config.temperature
        elif not self.config.model.startswith(("gpt-5", "gpt-6")):
            params["temperature"] = self.config.temperature
        return params

    async def generate(self, messages: Sequence[ChatMessage]) -> ModelResponse:
        try:
            response = await self.client.chat.completions.create(**self._params(messages))
            content = response.choices[0].message.content or "" if response.choices else ""
            return ModelResponse(provider="openai", content=content)
        except OpenAIAPIError as error:
            raise _openai_error(error) from error

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        try:
            response = await self.client.chat.completions.create(
                **self._params(messages), stream=True
            )
            async for chunk in response:
                if chunk.choices:
                    text = chunk.choices[0].delta.content
                    if text:
                        yield text
        except OpenAIAPIError as error:
            raise _openai_error(error) from error

    async def aclose(self) -> None:
        await self.client.close()


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: str, config: ModelConfig) -> None:
        self.client = AsyncAnthropic(api_key=api_key, max_retries=0)
        self.config = config

    def _params(self, messages: Sequence[ChatMessage]) -> dict:
        _check_messages(messages)
        system = "\n\n".join(message.content for message in messages if message.role == "system")
        conversation = [message.model_dump() for message in messages if message.role != "system"]
        if not conversation:
            raise ValueError("Anthropic requiere un mensaje user o assistant")
        params = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": conversation,
        }
        if system:
            params["system"] = system
        return params

    async def generate(self, messages: Sequence[ChatMessage]) -> ModelResponse:
        try:
            response = await self.client.messages.create(**self._params(messages))
            content = "".join(block.text for block in response.content if block.type == "text")
            return ModelResponse(provider="anthropic", content=content)
        except AnthropicAPIError as error:
            raise _anthropic_error(error) from error

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        try:
            response = await self.client.messages.create(**self._params(messages), stream=True)
            async for event in response:
                if event.type == "content_block_delta" and event.delta.type == "text_delta":
                    if event.delta.text:
                        yield event.delta.text
        except AnthropicAPIError as error:
            raise _anthropic_error(error) from error

    async def aclose(self) -> None:
        await self.client.close()
