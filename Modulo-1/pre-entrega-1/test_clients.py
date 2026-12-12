"""Pruebas locales sin llamadas ni claves reales."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from clients import AnthropicClient, LLMClientError, OpenAIClient
from manager import AsyncLLMManager
from mock_client import MockClient, RESPUESTA
from retry import generate_with_retries
from schemas import ChatMessage, ModelConfig, ModelResponse


async def fragments(*items):
    for item in items:
        yield item


class SchemaTests(unittest.TestCase):
    def test_validation(self):
        for settings in ({"temperature": -0.1}, {"temperature": 2.1}, {"max_tokens": 0}):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                ModelConfig(model="example", **settings)
        with self.assertRaises(ValidationError):
            ChatMessage(role="tool", content="hola")

    def test_manager_selects_and_checks_key(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test"}), \
             patch("manager.load_dotenv"), patch("manager.OpenAIClient") as cls:
            AsyncLLMManager.create_client()
            self.assertEqual(cls.call_args.args[1].model, "gpt-4o-mini")
        with patch.dict(os.environ, {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": ""}), \
             patch("manager.load_dotenv"):
            with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
                AsyncLLMManager.create_client()
        with patch.dict(os.environ, {"LLM_PROVIDER": "mock"}), patch("manager.load_dotenv"):
            self.assertIsInstance(AsyncLLMManager.create_client(), MockClient)

    def test_model_response(self):
        response = ModelResponse(provider="mock", content="Hola")
        self.assertEqual(response.content, "Hola")
        with self.assertRaises(ValidationError):
            ModelResponse(provider="otro", content="Hola")


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_generate_and_stream(self):
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
        with patch("clients.AsyncOpenAI", return_value=sdk):
            client = OpenAIClient("test", ModelConfig(model="example"))
        sdk.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hola"))]),
            fragments(
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Ho"))]),
                SimpleNamespace(choices=[]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="la"))]),
            ),
        ]
        messages = [ChatMessage(role="user", content="Saludá")]
        self.assertEqual(await client.generate(messages), ModelResponse(provider="openai", content="Hola"))
        self.assertEqual([part async for part in client.stream(messages)], ["Ho", "la"])
        self.assertEqual(sdk.chat.completions.create.call_args.kwargs["stream"], True)

    async def test_anthropic_system_and_stream(self):
        sdk = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
        with patch("clients.AsyncAnthropic", return_value=sdk):
            client = AnthropicClient("test", ModelConfig(model="example"))
        sdk.messages.create.side_effect = [
            SimpleNamespace(content=[SimpleNamespace(type="text", text="Hola")]),
            fragments(
                SimpleNamespace(type="message_start"),
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="Ho")),
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="la")),
            ),
        ]
        messages = [ChatMessage(role="system", content="Sé breve"), ChatMessage(role="user", content="Saludá")]
        self.assertEqual(await client.generate(messages), ModelResponse(provider="anthropic", content="Hola"))
        self.assertEqual(sdk.messages.create.call_args_list[0].kwargs["system"], "Sé breve")
        self.assertNotIn("temperature", sdk.messages.create.call_args_list[0].kwargs)
        self.assertEqual([part async for part in client.stream(messages)], ["Ho", "la"])

    async def test_luna_uses_supported_temperature_mode(self):
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
        with patch("clients.AsyncOpenAI", return_value=sdk):
            client = OpenAIClient("test", ModelConfig(model="gpt-6-luna"))
        params = client._params([ChatMessage(role="user", content="Hola")])
        self.assertEqual(params["reasoning_effort"], "none")
        self.assertEqual(params["temperature"], 0.7)

    async def test_stream_error_is_controlled(self):
        from openai import APIConnectionError
        import httpx2

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
        with patch("clients.AsyncOpenAI", return_value=sdk):
            client = OpenAIClient("test", ModelConfig(model="example"))

        async def interrupted():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Inicio"))])
            raise APIConnectionError(message="offline", request=httpx2.Request("GET", "https://example.org"))

        sdk.chat.completions.create.return_value = interrupted()
        stream = client.stream([ChatMessage(role="user", content="Hola")])
        self.assertEqual(await anext(stream), "Inicio")
        with self.assertRaises(LLMClientError) as captured:
            await anext(stream)
        self.assertEqual(captured.exception.code, "network")

    async def test_rate_limit_is_controlled_for_both_providers(self):
        import httpx2
        from anthropic import RateLimitError as AnthropicRateLimitError
        from openai import RateLimitError as OpenAIRateLimitError

        messages = [ChatMessage(role="user", content="Hola")]
        response = httpx2.Response(429, request=httpx2.Request("POST", "https://example.org"))
        cases = [
            ("clients.AsyncOpenAI", OpenAIClient, OpenAIRateLimitError),
            ("clients.AsyncAnthropic", AnthropicClient, AnthropicRateLimitError),
        ]
        for target, client_type, error_type in cases:
            with self.subTest(client=client_type.__name__):
                method = AsyncMock(side_effect=error_type("rate limit", response=response, body=None))
                sdk = (SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=method)))
                       if client_type is OpenAIClient else SimpleNamespace(messages=SimpleNamespace(create=method)))
                with patch(target, return_value=sdk):
                    client = client_type("test", ModelConfig(model="example"))
                with self.assertRaises(LLMClientError) as captured:
                    await client.generate(messages)
                self.assertEqual(captured.exception.code, "rate_limit")

    async def test_openai_rejection_reports_safe_details(self):
        import httpx2
        from openai import BadRequestError

        response = httpx2.Response(400, request=httpx2.Request("POST", "https://example.org"))
        error = BadRequestError(
            "request failed", response=response,
            body={"code": "unsupported_value", "param": "temperature"},
        )
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=error))))
        with patch("clients.AsyncOpenAI", return_value=sdk):
            client = OpenAIClient("test", ModelConfig(model="example"))
        with self.assertRaises(LLMClientError) as captured:
            await client.generate([ChatMessage(role="user", content="Hola")])
        self.assertEqual(captured.exception.code, "api")
        self.assertIn("HTTP 400", str(captured.exception))
        self.assertIn("temperature", str(captured.exception))

    async def test_mock_matches_teacher_example(self):
        messages = [ChatMessage(role="user", content="¿Qué es la entropía?")]
        with patch("mock_client.asyncio.sleep", new_callable=AsyncMock) as sleep:
            client = MockClient()
            self.assertEqual(await client.generate(messages), ModelResponse(provider="mock", content=RESPUESTA))
            self.assertEqual(
                "".join([part async for part in client.stream(messages)]),
                "".join(word + " " for word in RESPUESTA.split()),
            )
        self.assertEqual(sleep.await_count, 1 + len(RESPUESTA.split()))

    async def test_retries_transient_errors_with_backoff(self):
        client = SimpleNamespace(generate=AsyncMock(side_effect=[
            LLMClientError("network", "sin red"),
            LLMClientError("rate_limit", "demasiadas llamadas"),
            ModelResponse(provider="mock", content="listo"),
        ]))
        with patch("retry.asyncio.sleep", new_callable=AsyncMock) as sleep:
            response = await generate_with_retries(client, [ChatMessage(role="user", content="Hola")])
        self.assertEqual(response.content, "listo")
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [2, 4])
        self.assertEqual(client.generate.await_count, 3)

    async def test_nontransient_error_is_not_retried(self):
        client = SimpleNamespace(generate=AsyncMock(side_effect=LLMClientError("authentication", "clave inválida")))
        with self.assertRaises(LLMClientError) as captured:
            await generate_with_retries(client, [ChatMessage(role="user", content="Hola")])
        self.assertEqual(captured.exception.code, "authentication")
        self.assertEqual(client.generate.await_count, 1)

    async def test_timeout_is_controlled(self):
        import asyncio

        async def slow(_):
            await asyncio.sleep(0.05)
            return ModelResponse(provider="mock", content="tarde")

        client = SimpleNamespace(generate=AsyncMock(side_effect=slow))
        with self.assertRaises(LLMClientError) as captured:
            await generate_with_retries(client, [ChatMessage(role="user", content="Hola")], attempts=2, timeout_seconds=0.001, initial_delay=0)
        self.assertEqual(captured.exception.code, "timeout")
        self.assertEqual(client.generate.await_count, 2)


if __name__ == "__main__":
    unittest.main()
