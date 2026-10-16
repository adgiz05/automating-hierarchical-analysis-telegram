import os
from enum import Enum
from dataclasses import dataclass, field
from pydantic import BaseModel
from dotenv import load_dotenv

from openai import OpenAI, AsyncOpenAI
from openai.types.chat import ChatCompletion

from .LLMInterface import LLMInterface

load_dotenv()


@dataclass(frozen=True)
class VllmModelConfig:
    name: str
    timeout: int = 120
    base_url: str = f"http://{os.getenv('VLLM_HOST')}:{os.getenv('VLLM_PORT')}/v1"
    api_key: str = os.getenv("API_KEY")
    provider: str = "vllm"


class VllmModels(Enum):
    LLAMA3_8B = VllmModelConfig(
        name="meta-llama/Llama-3.1-8B-Instruct",
    )

    QWEN2_7B = VllmModelConfig(
        name="Qwen/Qwen2.5-7B-Instruct",
    )

    MISTRAL_SMALL_24B = VllmModelConfig(
        name="stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
    )


class VllmLLM(LLMInterface):
    def __init__(self, model: VllmModels, output_structure: BaseModel | None = None, timeout: int | None = None):
        self.model = model.value
        self.timeout = timeout or self.model.timeout

        # Sampling is fixed per run so that results are reproducible and the
        # run-to-run variance is attributable to the seed alone. VLLM_MODEL
        # overrides the served model without editing the pipeline.
        self.name = os.getenv("VLLM_MODEL") or self.model.name
        self.temperature = float(os.getenv("VLLM_TEMPERATURE", "0.15"))
        seed = os.getenv("VLLM_SEED")
        self.seed = int(seed) if seed else None

        self.client = OpenAI(
            base_url=self.model.base_url,
            api_key=self.model.api_key,
            timeout=self.timeout,
        )
        
        self.async_client = AsyncOpenAI(
            base_url=self.model.base_url,
            api_key=self.model.api_key,
            timeout=self.timeout,
        )

    def invoke(self, messages: list[dict]) -> ChatCompletion:
        return self.client.chat.completions.create(
            model=self.name,
            messages=messages,
            max_tokens=2048,
            temperature=self.temperature,
            seed=self.seed,
        ).choices[0].message.content

    async def ainvoke(self, messages: list[dict]) -> ChatCompletion:
        return await self.async_client.chat.completions.create(
            model=self.name,
            messages=messages,
            max_tokens=2048,
            temperature=self.temperature,
            seed=self.seed,
        ).choices[0].message.content
