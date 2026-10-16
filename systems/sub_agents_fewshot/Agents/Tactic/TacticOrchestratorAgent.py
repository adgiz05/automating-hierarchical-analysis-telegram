import json
import re
import sys

from Models import LLMInterface

from .HateSpeechTacticAgent import HateSpeechTacticAgent
from .FakeTacticAgent import FakeTacticAgent
from .DocumentManipulationTacticAgent import DocumentManipulationTacticAgent
from .DiscourseManipulationTacticAgent import DiscourseManipulationTacticAgent
from .OthersTacticAgent import OthersTacticAgent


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


class TacticOrchestratorAgent:
    """Orchestrates all Tactic sub-agents and merges their results."""

    def __init__(self, model: LLMInterface, timeout: int | None = None):
        self.sub_agents = [
            HateSpeechTacticAgent(model, timeout),
            FakeTacticAgent(model, timeout),
            DocumentManipulationTacticAgent(model, timeout),
            DiscourseManipulationTacticAgent(model, timeout),
            OthersTacticAgent(model, timeout),
        ]
        self.last_raw_responses = {}

    def invoke(self, **kwargs) -> list:
        """Call all sub-agents, concatenate non-empty results, strip and deduplicate."""
        all_paths = []
        self.last_raw_responses = {}

        max_attempts = 3
        for agent in self.sub_agents:
            agent_name = agent.__class__.__name__
            for attempt in range(1, max_attempts + 1):
                try:
                    raw = agent.invoke(**kwargs)
                    self.last_raw_responses[agent_name] = raw
                    path = _extract_json(raw, "Tactic")
                    temp_paths = []
                    if path:
                        for label in path:
                            if not label:
                                continue
                            if not isinstance(label, str):
                                raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                            temp_paths.append(label.strip())
                    all_paths.extend(temp_paths)
                    break
                except Exception as e:
                    print(f"  [WARNING] {agent_name} attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                    if attempt == max_attempts:
                        print(f"  [ERROR] {agent_name} failed after {max_attempts} attempts: {e}", file=sys.stderr)

        if not all_paths:
            return ["Irrelevant (default)"]

        # Remove consecutive duplicate labels
        deduped = [all_paths[0]]
        for label in all_paths[1:]:
            if label != deduped[-1]:
                deduped.append(label)
        return deduped

    async def ainvoke(self, **kwargs) -> list:
        """Call all sub-agents asynchronously, concatenate non-empty results, strip and deduplicate."""
        all_paths = []
        self.last_raw_responses = {}

        max_attempts = 3
        for agent in self.sub_agents:
            agent_name = agent.__class__.__name__
            for attempt in range(1, max_attempts + 1):
                try:
                    raw = await agent.ainvoke(**kwargs)
                    self.last_raw_responses[agent_name] = raw
                    path = _extract_json(raw, "Tactic")
                    temp_paths = []
                    if path:
                        for label in path:
                            if not label:
                                continue
                            if not isinstance(label, str):
                                raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                            temp_paths.append(label.strip())
                    all_paths.extend(temp_paths)
                    break
                except Exception as e:
                    print(f"  [WARNING] {agent_name} attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                    if attempt == max_attempts:
                        print(f"  [ERROR] {agent_name} failed after {max_attempts} attempts: {e}", file=sys.stderr)

        if not all_paths:
            return ["Irrelevant (default)"]

        # Remove consecutive duplicate labels
        deduped = [all_paths[0]]
        for label in all_paths[1:]:
            if label != deduped[-1]:
                deduped.append(label)
        return deduped
