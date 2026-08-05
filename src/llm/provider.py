"""
Chooses which LLM implementation the rest of the app talks to.

Agents should only ever call LLMProvider.get_llm() -- they never import
ChatAnthropic / ChatOpenAI / MockLLM directly. That keeps every agent
provider-agnostic: swapping models, or falling back to the mock, happens
here and nowhere else.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from src.llm.mock import MockLLM

load_dotenv()


class LLMProvider:

    @staticmethod
    def get_llm(model: str | None = None):
        # Explicit override: always use the mock, no matter what keys exist.
        # Handy for tests / local dev without touching real API usage.
        force_mock = os.getenv("USE_MOCK", "").lower() in ("1", "true", "yes")
        if force_mock:
            return MockLLM()

        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if anthropic_key:
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model or "claude-sonnet-4-5", api_key=anthropic_key)

        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model or "gpt-4o-mini", api_key=openai_key)

        # No API key configured at all -- fall back to the mock instead of
        # crashing, matching mock.py's own stated purpose ("used whenever
        # no API key is configured").
        return MockLLM()
