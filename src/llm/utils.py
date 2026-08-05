"""
Small helper so agents don't care whether their LLM is MockLLM (which
returns plain strings from .invoke()) or a real LangChain chat model
(whose .invoke() returns a BaseMessage/AIMessage, with the actual text
in its .content attribute).
"""
from __future__ import annotations

from typing import Any


def as_text(response: Any) -> str:
    return response.content if hasattr(response, "content") else response
