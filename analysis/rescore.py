#!/usr/bin/env python3
"""Re-score every committed run of all four configurations with a single scorer.

The ground truth (test_dataset.json) is git-ignored and no longer exists on disk.
Analysis/gt_reconstructed.json rebuilds it from the per-annotator `reference`
fields stored inside each branch's evaluation.json, and reproduces every
published section mean to four decimals -- see Analysis/README.md.

Usage:
    bash Analysis/extract_runs.sh
    python3 Analysis/rescore.py
"""

import importlib.util
import json
import math
import pathlib
import statistics as st
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECTIONS = ["Tactic", "Role", "Feature", "Target", "Vulnerability"]
DECOMPOSED = ["Tactic", "Feature", "Target"]
UNMODIFIED = ["Role", "Vulnerability"]
CONFIGS = ["per_section_zeroshot", "per_section_fewshot", "sub_agents_zeroshot", "sub_agents_fewshot"]

# The two baseline branches score Tactic with a tree that is missing the label
# "Evidence collage", which occurs 9 times in the ground truth. Scoring every
# configuration with the sub-categories version removes that inconsistency.
UNIFIED_SCORER_BRANCH = "origin/sub-categories-fewshot"


def load_scorer():
    """The one scorer every number in the paper is produced with."""
    spec = importlib.util.spec_from_file_location("scorer", ROOT / "scoring" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summaries(scorer, ground_truth, config):
    run_dir = ROOT / "results" / "prompted" / "mistral" / config
    runs = sorted(run_dir.glob("results_seed*.json"))
    if not runs:
        sys.exit(f"No runs in {run_dir}. Run: bash Analysis/extract_runs.sh")
    return [scorer.evaluate_file(str(p), ground_truth)["summary"] for p in runs]


def mean_sd(values):
    return st.mean(values), st.stdev(values)


def welch(a, b):
    """Welch's t for mean(b) - mean(a)."""
    se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
    return (st.mean(b) - st.mean(a)) / se if se else float("nan")


def main():
    ground_truth = json.loads((ROOT / "data" / "test_set.json").read_text("utf-8"))
    scorer = load_scorer()
    runs = {c: summaries(scorer, ground_truth, c) for c in CONFIGS}

    def section(config, key):
        return [s["section_means"][key] for s in runs[config]]

    def group(config, keys):
        return [sum(s["section_means"][k] for k in keys) for s in runs[config]]

    def overall(config):
        return [s["overall_score"] for s in runs[config]]

    print("Mean +- sd over five runs, unified scorer\n")
    print(f"{'':<16}" + "".join(f"{c[:20]:>22}" for c in CONFIGS))
    rows = ([(k, lambda c, k=k: section(c, k)) for k in SECTIONS]
            + [("Decomposed (3)", lambda c: group(c, DECOMPOSED)),
               ("Unmodified (2)", lambda c: group(c, UNMODIFIED)),
               ("Overall", overall)])
    for label, getter in rows:
        cells = "".join("%22s" % ("%.4f +- %.4f" % mean_sd(getter(c))) for c in CONFIGS)
        print(f"{label:<16}{cells}")

    print("\nBaseline -> Subcategories (zero-shot)\n")
    for label, keys in [("Decomposed", DECOMPOSED), ("Unmodified (control)", UNMODIFIED)]:
        a, b = group("per_section_zeroshot", keys), group("sub_agents_zeroshot", keys)
        print("  %-22s %.4f -> %.4f  %+.4f (%+.1f%%)  Welch t = %.2f"
              % (label, st.mean(a), st.mean(b), st.mean(b) - st.mean(a),
                 100 * (st.mean(b) / st.mean(a) - 1), welch(a, b)))
    for key in SECTIONS:
        a, b = section("per_section_zeroshot", key), section("sub_agents_zeroshot", key)
        print("  %-22s %.4f -> %.4f  %+.4f  Welch t = %.2f"
              % (key, st.mean(a), st.mean(b), st.mean(b) - st.mean(a), welch(a, b)))


if __name__ == "__main__":
    main()
