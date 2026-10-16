import json
import re
import sys
from datetime import datetime
from pathlib import Path

from Models.VllmLLM import VllmModels
from Models.LLMFactory import LLMFactory

from Agents.FlatAgent import FlatAgent


DATASET_PATH = Path("test_dataset.json")
RESULTS_DIR = Path("Results")

TAXONOMY_KEYS = ["Tactic", "Role", "Feature", "Target", "Vulnerability"]


def extract_sections(raw: str) -> dict:
    """Pull the five taxonomy lists out of one JSON object.

    The per-section agents match a brace group containing no nested braces; here
    the object spans the whole answer, so the outermost braces are matched
    instead and every key is read from the same parse.
    """
    if raw is None:
        raise ValueError("empty response")

    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`")
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in response: {cleaned[:200]}")

    parsed = json.loads(match.group())

    sections = {}
    for key in TAXONOMY_KEYS:
        value = parsed.get(key, [])
        if not isinstance(value, list):
            raise TypeError(f"{key} is {type(value).__name__}, expected list")
        labels = []
        for label in value:
            if not label:
                continue
            if not isinstance(label, str):
                raise TypeError(f"Expected string label in {key}, got {type(label).__name__}: {label}")
            labels.append(label.strip())
        sections[key] = [labels] if labels else []
    return sections


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} messages from {DATASET_PATH}")

    llm = LLMFactory.create(model=VllmModels.MISTRAL_SMALL_24B)
    agent = FlatAgent(llm)

    results = []
    raw_results = []
    total = len(dataset)
    max_attempts = 3

    for idx, entry in enumerate(dataset, start=1):
        message = entry["message"]
        print(f"[{idx}/{total}] Classifying id={entry['id']} channel={entry['channel']}")

        raw = None
        sections = {key: [] for key in TAXONOMY_KEYS}
        for attempt in range(1, max_attempts + 1):
            try:
                raw = agent.invoke(message=message)
                sections = extract_sections(raw)
                break
            except Exception as e:
                print(f"  [WARNING] FlatAgent attempt {attempt}/{max_attempts} failed: {e}", file=sys.stderr)
                if attempt == max_attempts:
                    print(f"  [ERROR] FlatAgent failed after {max_attempts} attempts: {e}", file=sys.stderr)

        results.append({
            "channel": entry["channel"],
            "id": entry["id"],
            "message": message,
            "taxonomy": sections,
        })
        raw_results.append({
            "channel": entry["channel"],
            "id": entry["id"],
            "message": message,
            "raw_responses": {"FlatAgent": raw},
        })

    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"results_{timestamp}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    with open(RESULTS_DIR / f"raw_results_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=4)

    print(f"\nDone. {len(results)} results saved to {output_path}")


if __name__ == "__main__":
    main()
