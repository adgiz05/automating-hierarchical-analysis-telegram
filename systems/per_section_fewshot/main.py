import json
import re
import sys
from pathlib import Path
from datetime import datetime

from Models.VllmLLM import VllmModels
from Models.LLMFactory import LLMFactory

from Agents.TacticAgent import TacticAgent
from Agents.RoleAgent import RoleAgent
from Agents.FeatureAgent import FeatureAgent
from Agents.TargetAgent import TargetAgent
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

    tactic_agent        = TacticAgent(llm)
    role_agent          = RoleAgent(llm)
    feature_agent       = FeatureAgent(llm)
    target_agent        = TargetAgent(llm)
    vulnerability_agent = VulnerabilityAgent(llm)

    results = []
    total = len(dataset)

    for idx, entry in enumerate(dataset, start=1):
        message = entry["message"]
        print(f"[{idx}/{total}] Classifying id={entry['id']} "
              f"channel={entry['channel']}")

        max_attempts = 3

        tactic_raw = None
        tactic = []
        for attempt in range(1, max_attempts + 1):
            try:
                tactic_raw = tactic_agent.invoke(message=message)
                tactic_list = extract_json(tactic_raw, "Tactic")
                temp_tactic = []
                for label in tactic_list:
                    if not label:
                        continue
                    if not isinstance(label, str):
                        raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                    temp_tactic.append(label.strip())
                tactic = [temp_tactic]
                break
            except Exception as e:
                print(f"  [WARNING] TacticAgent attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                if attempt == max_attempts:
                    print(f"  [ERROR] TacticAgent failed after {max_attempts} attempts: {e}", file=sys.stderr)
                    tactic = []

        role_raw = None
        role = []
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

        feature_raw = None
        feature = []
        for attempt in range(1, max_attempts + 1):
            try:
                feature_raw = feature_agent.invoke(message=message)
                feature_list = extract_json(feature_raw, "Feature")
                temp_feature = []
                for label in feature_list:
                    if not label:
                        continue
                    if not isinstance(label, str):
                        raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                    temp_feature.append(label.strip())
                feature = [temp_feature]
                break
            except Exception as e:
                print(f"  [WARNING] FeatureAgent attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                if attempt == max_attempts:
                    print(f"  [ERROR] FeatureAgent failed after {max_attempts} attempts: {e}", file=sys.stderr)
                    feature = []

        target_raw = None
        target = []
        for attempt in range(1, max_attempts + 1):
            try:
                target_raw = target_agent.invoke(message=message)
                target_list = extract_json(target_raw, "Target")
                temp_target = []
                for label in target_list:
                    if not label:
                        continue
                    if not isinstance(label, str):
                        raise TypeError(f"Expected string label, got {type(label).__name__}: {label}")
                    temp_target.append(label.strip())
                target = [temp_target]
                break
            except Exception as e:
                print(f"  [WARNING] TargetAgent attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                if attempt == max_attempts:
                    print(f"  [ERROR] TargetAgent failed after {max_attempts} attempts: {e}", file=sys.stderr)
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

    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"results_{timestamp}.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\nDone. {len(results)} results saved to {output_path}")


if __name__ == "__main__":
    main()