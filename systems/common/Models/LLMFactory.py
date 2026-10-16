from pydantic import BaseModel

from .LLMInterface import LLMInterface
from .OllamaLLM import OllamaModels, OllamaLLM
from .VllmLLM import VllmModels, VllmLLM

class LLMFactory:
    @staticmethod
    def create(model, output_structure: BaseModel | None = None, timeout: int | None = None) -> LLMInterface:
        if isinstance(model, OllamaModels):
            return OllamaLLM(model, output_structure=output_structure, timeout=timeout)

        if isinstance(model, VllmModels):
            return VllmLLM(model, output_structure=output_structure, timeout=timeout)

        raise ValueError(f"Unknown model: {model}")