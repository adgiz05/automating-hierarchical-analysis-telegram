import json
import re
import sys

from Models import LLMInterface

from .NumberFeatureAgent import NumberFeatureAgent
from .HumanVsBotFeatureAgent import HumanVsBotFeatureAgent
from .IdentityFeatureAgent import IdentityFeatureAgent
from .TypeOfActivismFeatureAgent import TypeOfActivismFeatureAgent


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


class FeatureOrchestratorAgent:
    """Orchestrates all Feature sub-agents and concatenates their results.

    Unlike Tactic/Target orchestrators, ALL 4 dimensions are mandatory.
    Each sub-agent always returns a path, and the orchestrator concatenates
    them in canonical order: Number, Human vs bot, Identity, Type of activism.
    """

    def __init__(self, model: LLMInterface, timeout: int | None = None):
        # Order matters: dimensions are concatenated in this exact order
        self.sub_agents = [
            NumberFeatureAgent(model, timeout),
            HumanVsBotFeatureAgent(model, timeout),
            IdentityFeatureAgent(model, timeout),
            TypeOfActivismFeatureAgent(model, timeout),
        ]
        self.last_raw_responses = {}

    def invoke(self, **kwargs) -> list:
        """Call all 4 sub-agents and concatenate their paths in order, stripping whitespaces."""
        all_paths = []
        self.last_raw_responses = {}

        max_attempts = 3
        for agent in self.sub_agents:
            agent_name = agent.__class__.__name__
            for attempt in range(1, max_attempts + 1):
                try:
                    raw = agent.invoke(**kwargs)
                    self.last_raw_responses[agent_name] = raw
                    path = _extract_json(raw, "Feature")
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

        return all_paths

    async def ainvoke(self, **kwargs) -> list:
        """Call all 4 sub-agents asynchronously and concatenate their paths in order, stripping whitespaces."""
        all_paths = []
        self.last_raw_responses = {}

        max_attempts = 3
        for agent in self.sub_agents:
            agent_name = agent.__class__.__name__
            for attempt in range(1, max_attempts + 1):
                try:
                    raw = await agent.ainvoke(**kwargs)
                    self.last_raw_responses[agent_name] = raw
                    path = _extract_json(raw, "Feature")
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

        return all_paths
