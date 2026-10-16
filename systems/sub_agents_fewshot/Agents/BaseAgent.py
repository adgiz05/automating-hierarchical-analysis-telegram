from abc import ABC
from typing import List, Any, Dict

from Models import LLMInterface


class BaseAgent(ABC):
    system_prompt: str
    message_structure: List[Dict[str, str]]

    def __init__(self, model: LLMInterface, timeout: int | None = None):
        self.model = model
        self.timeout = timeout

    def _build_messages(self, prompt: str | None = None, **kwargs) -> List[Dict[str, str]]:
        if prompt is not None:
            kwargs.setdefault("input", prompt)
            
        built_messages = []
        for msg in self.message_structure:
            content = msg["content"]
            try:
                content = content.format(**kwargs)
            except KeyError as e:
                raise ValueError(f"Missing required parameter in message format: {e}. Available parameters: {list(kwargs.keys())}")
            
            built_messages.append({
                "role": msg["role"],
                "content": content
            })
        return built_messages

    def invoke(self, prompt: str | None = None, **kwargs) -> Any:
        messages = self._build_messages(prompt, **kwargs)
        return self.model.invoke(messages)

    async def ainvoke(self, prompt: str | None = None, **kwargs) -> Any:
        messages = self._build_messages(prompt, **kwargs)
        return await self.model.ainvoke(messages)

