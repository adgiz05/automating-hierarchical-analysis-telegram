from abc import ABC, abstractmethod
from typing import List, Any

#from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, HumanMessage
#
#
#def dicts_to_messages(messages: List[dict]) -> List[BaseMessage]:
#    base_msgs = []
#    for msg in messages:
#        if msg["role"] == "system":
#            base_msgs.append(SystemMessage(content=msg["content"]))
#        elif msg["role"] == "user":
#            base_msgs.append(HumanMessage(content=msg["content"]))
#        elif msg["role"] == "assistant":
#            base_msgs.append(AIMessage(content=msg["content"]))
#    return base_msgs


class LLMInterface(ABC):

    @abstractmethod
    def invoke(self, messages: List[dict]) -> Any:
        ...

    @abstractmethod
    async def ainvoke(self, messages: List[dict]) -> Any:
        ...
