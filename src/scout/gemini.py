"""Build a Gemini Developer API client with retries disabled."""

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr


def gemini_model(
    model_id: str, api_key: str, *, client_args: dict[str, Any] | None = None
) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_id,
        api_key=SecretStr(api_key),
        vertexai=False,
        max_retries=0,
        timeout=30,
        client_args=client_args,
    )
