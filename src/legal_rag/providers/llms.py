from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..settings import AppSettings


class BaseAnswerGenerator(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class OpenAIAnswerGenerator(BaseAnswerGenerator):
    def __init__(self, model: str, temperature: float, max_output_tokens: int) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError("openai package is required for OpenAI generation") from exc

        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        output_text = getattr(response, "output_text", None)
        if output_text:
            return output_text.strip()
        return _extract_response_text(response).strip()


class LlamaCppAnswerGenerator(BaseAnswerGenerator):
    def __init__(
        self,
        model_path: Path,
        chat_format: str,
        n_ctx: int,
        n_gpu_layers: int,
        temperature: float,
        max_output_tokens: int,
    ) -> None:
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is required for local generation. "
                "Install with: pip install -e '.[local]'"
            ) from exc

        if not model_path.exists():
            raise RuntimeError("Local llama model not found: %s" % model_path)

        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            chat_format=chat_format,
            verbose=False,
        )
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )
        return response["choices"][0]["message"]["content"].strip()


def _extract_response_text(response: Any) -> str:
    pieces = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                pieces.append(text)
    return "\n".join(pieces)


def build_answer_generator(settings: AppSettings) -> BaseAnswerGenerator:
    provider = settings.llm.provider.lower()
    if provider == "openai":
        return OpenAIAnswerGenerator(
            model=settings.llm.openai_model,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
        )
    if provider == "local":
        return LlamaCppAnswerGenerator(
            model_path=settings.resolve_path(settings.llm.local_model_path),
            chat_format=settings.llm.local_chat_format,
            n_ctx=settings.llm.local_n_ctx,
            n_gpu_layers=settings.llm.local_n_gpu_layers,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
        )
    raise ValueError("Unsupported llm provider: %s" % settings.llm.provider)

