from enum import Enum
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel
from ollama import Client, AsyncClient

from .LLMInterface import LLMInterface


@dataclass(frozen=True)
class OllamaModelConfig:
    name: str
    timeout: int = 60
    base_url: str = "http://localhost:11434"
    provider: str = "ollama"

class OllamaModels(Enum):
    QWEN3 = OllamaModelConfig(
        name="qwen3:8b",
    )

    GEMMA4 = OllamaModelConfig(
        name="gemma4:e4b",
    )

class OllamaLLM(LLMInterface):
    def __init__(self, model: OllamaModels, output_structure: BaseModel | None = None, timeout: int | None = None):
        self.model = model.value
        self.timeout = timeout

        self.client = Client(
            host=self.model.base_url
        )
        
        self.async_client = AsyncClient(
            host=self.model.base_url
        )


    def invoke(self, messages: list[dict]) -> Any:
        response = self.client.chat(
            model=self.model.name, 
            messages=messages
        )
        return response.message.content
    
    async def ainvoke(self, messages: list[dict]) -> Any:
        response = await self.async_client.chat(
            model=self.model.name, 
            messages=messages
        )
        return response.message.content
