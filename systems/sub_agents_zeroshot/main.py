import json
import re
import sys
from pathlib import Path
from datetime import datetime

from Models.VllmLLM import VllmModels
from Models.LLMFactory import LLMFactory

from Agents.Tactic.TacticOrchestratorAgent import TacticOrchestratorAgent
from Agents.RoleAgent import RoleAgent
from Agents.Feature.FeatureOrchestratorAgent import FeatureOrchestratorAgent
from Agents.Target.TargetOrchestratorAgent import TargetOrchestratorAgent
from Agents.VulnerabilityAgent import VulnerabilityAgent


DATASET_PATH = Path("test_dataset.json")
RESULTS_DIR  = Path("Results")

TAXONOMY_KEYS = ["Tactic", "Role", "Feature", "Target", "Vulnerability"]


def extract_json(raw: str, key: str) -> list:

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


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} messages from {DATASET_PATH}")

    llm = LLMFactory.create(
        model=VllmModels.MISTRAL_SMALL_24B,
    )

    # Orchestrators handle sub-agent calls and JSON extraction internally
    tactic_orchestrator = TacticOrchestratorAgent(llm)
    role_agent          = RoleAgent(llm)
    feature_orchestrator = FeatureOrchestratorAgent(llm)
    target_orchestrator = TargetOrchestratorAgent(llm)
    vulnerability_agent = VulnerabilityAgent(llm)

    results = []
    raw_results = []
    total = len(dataset)

    for idx, entry in enumerate(dataset, start=1):
        message = entry["message"]
        print(f"[{idx}/{total}] Classifying id={entry['id']} "
              f"channel={entry['channel']}")

        raw_entry = {}

        # Tactic — orchestrator returns a flat list directly
        tactic_raw_responses = {}
        try:
            tactic = [tactic_orchestrator.invoke(message=message)]
            tactic_raw_responses = tactic_orchestrator.last_raw_responses.copy()
        except Exception as e:
            print(f"  [ERROR] TacticOrchestrator failed: {e}", file=sys.stderr)
            tactic = []

        role_raw = None
        role = []
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                role_raw = role_agent.invoke(message=message)
                role_list = extract_json(role_raw, "Role")
                temp_role = []
                for label in role_list:
                    if not label:
                        continue
                    if not isinstance(label, str):
                        raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                    temp_role.append(label.strip())
                role = [temp_role]
                break
            except Exception as e:
                print(f"  [WARNING] RoleAgent attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                if attempt == max_attempts:
                    print(f"  [ERROR] RoleAgent failed after {max_attempts} attempts: {e}", file=sys.stderr)
                    role = []

        # Feature — orchestrator returns a flat list directly (all 4 dimensions)
        feature_raw_responses = {}
        try:
            feature = [feature_orchestrator.invoke(message=message)]
            feature_raw_responses = feature_orchestrator.last_raw_responses.copy()
        except Exception as e:
            print(f"  [ERROR] FeatureOrchestrator failed: {e}", file=sys.stderr)
            feature = []

        # Target — orchestrator returns a flat list directly
        target_raw_responses = {}
        try:
            target = [target_orchestrator.invoke(message=message)]
            target_raw_responses = target_orchestrator.last_raw_responses.copy()
        except Exception as e:
            print(f"  [ERROR] TargetOrchestrator failed: {e}", file=sys.stderr)
            target = []

        vulnerability_raw = None
        vulnerability = []
        for attempt in range(1, max_attempts + 1):
            try:
                vulnerability_raw = vulnerability_agent.invoke(message=message)
                vuln_list = extract_json(vulnerability_raw, "Vulnerability")
                temp_vuln = []
                for label in vuln_list:
                    if not label:
                        continue
                    if not isinstance(label, str):
                        raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                    temp_vuln.append(label.strip())
                vulnerability = [temp_vuln]
                break
            except Exception as e:
                print(f"  [WARNING] VulnerabilityAgent attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                if attempt == max_attempts:
                    print(f"  [ERROR] VulnerabilityAgent failed after {max_attempts} attempts: {e}", file=sys.stderr)
                    vulnerability = []

        results.append({
            "channel": entry["channel"],
            "id":      entry["id"],
            "message": message,
            "taxonomy": {
                "Tactic":        tactic,
                "Role":          role,
                "Feature":       feature,
                "Target":        target,
                "Vulnerability": vulnerability,
            },
        })

        # Combine all raw responses (before parsing)
        raw_entry.update(tactic_raw_responses)
        if role_raw is not None:
            raw_entry["RoleAgent"] = role_raw
        raw_entry.update(feature_raw_responses)
        raw_entry.update(target_raw_responses)
        if vulnerability_raw is not None:
            raw_entry["VulnerabilityAgent"] = vulnerability_raw

        raw_results.append({
            "channel": entry["channel"],
            "id":      entry["id"],
            "message": message,
            "raw_responses": raw_entry
        })

    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"results_{timestamp}.json"
    raw_output_path = RESULTS_DIR / f"raw_results_{timestamp}.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    with open(raw_output_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=4)

    print(f"\nDone. {len(results)} results saved to {output_path}")
    print(f"Raw responses saved to {raw_output_path}")


if __name__ == "__main__":
    main()