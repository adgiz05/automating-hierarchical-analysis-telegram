import json
import re
import sys

from Models import LLMInterface

from .IndividualTargetAgent import IndividualTargetAgent
from .GroupTargetAgent import GroupTargetAgent


def _extract_json(raw: str, key: str) -> list:
    """Extract a JSON list from raw LLM output."""
    if raw is None:
        return []

    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`")

    match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            value = parsed.get(key, [])
            if isinstance(value, list):
                return value
        except json.JSONDecodeError:
            pass

    return []


class TargetOrchestratorAgent:
    """Orchestrates Individual and Group Target sub-agents.

    Both sub-agents are called and all non-empty paths are concatenated.
    If neither sub-agent detects a target, the default ["Undetermined"] is returned.
    """

    def __init__(self, model: LLMInterface, timeout: int | None = None):
        self.sub_agents = [
            IndividualTargetAgent(model, timeout),
            GroupTargetAgent(model, timeout),
        ]
        self.last_raw_responses = {}

    def invoke(self, **kwargs) -> list:
        """Call sub-agents and select the single best path."""
        candidates = []
        self.last_raw_responses = {}

        max_attempts = 3
        for agent in self.sub_agents:
            agent_name = agent.__class__.__name__
            for attempt in range(1, max_attempts + 1):
                try:
                    raw = agent.invoke(**kwargs)
                    self.last_raw_responses[agent_name] = raw
                    path = _extract_json(raw, "Target")
                    temp_paths = []
                    if path:
                        for label in path:
                            if not label:
                                continue
                            if not isinstance(label, str):
                                raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                            temp_paths.append(label.strip())
                    if temp_paths:
                        candidates.append(temp_paths)
                    break
                except Exception as e:
                    print(f"  [WARNING] {agent_name} attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                    if attempt == max_attempts:
                        print(f"  [ERROR] {agent_name} failed after {max_attempts} attempts: {e}", file=sys.stderr)

        if not candidates:
            return ["Undetermined"]

        # Concatenate all detected paths (supports multi-target: Individual + Group)
        merged = []
        for path in candidates:
            merged.extend(path)
        return merged

    async def ainvoke(self, **kwargs) -> list:
        """Call sub-agents asynchronously and select the single best path."""
        candidates = []
        self.last_raw_responses = {}

        max_attempts = 3
        for agent in self.sub_agents:
            agent_name = agent.__class__.__name__
            for attempt in range(1, max_attempts + 1):
                try:
                    raw = await agent.ainvoke(**kwargs)
                    self.last_raw_responses[agent_name] = raw
                    path = _extract_json(raw, "Target")
                    temp_paths = []
                    if path:
                        for label in path:
                            if not label:
                                continue
                            if not isinstance(label, str):
                                raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                            temp_paths.append(label.strip())
                    if temp_paths:
                        candidates.append(temp_paths)
                    break
                except Exception as e:
                    print(f"  [WARNING] {agent_name} attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                    if attempt == max_attempts:
                        print(f"  [ERROR] {agent_name} failed after {max_attempts} attempts: {e}", file=sys.stderr)

        if not candidates:
            return ["Undetermined"]

        # Concatenate all detected paths (supports multi-target: Individual + Group)
        merged = []
        for path in candidates:
            merged.extend(path)
        return merged
