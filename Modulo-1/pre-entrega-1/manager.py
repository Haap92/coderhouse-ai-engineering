"""Selección del proveedor según el archivo .env."""

import os

from dotenv import load_dotenv

from clients import AnthropicClient, BaseLLMClient, OpenAIClient
from mock_client import MockClient
from schemas import ModelConfig


class AsyncLLMManager:
    @staticmethod
    def create_client() -> BaseLLMClient:
        load_dotenv()
        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        if provider == "mock":
            return MockClient()
        options = {
            "temperature": os.getenv("LLM_TEMPERATURE", "0.7"),
            "max_tokens": os.getenv("LLM_MAX_TOKENS", "1024"),
        }
        if provider == "openai":
            key = os.getenv("OPENAI_API_KEY", "").strip()
            if not key:
                raise ValueError("Falta OPENAI_API_KEY")
            config = ModelConfig(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), **options)
            return OpenAIClient(key, config)
        if provider == "anthropic":
            key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            if not key:
                raise ValueError("Falta ANTHROPIC_API_KEY")
            config = ModelConfig(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"), **options)
            return AnthropicClient(key, config)
        raise ValueError("LLM_PROVIDER debe ser 'openai', 'anthropic' o 'mock'")
