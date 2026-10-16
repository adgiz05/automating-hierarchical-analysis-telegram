#!/usr/bin/env python3
"""Reference points the paper currently lacks: constant predictors and the human ceiling.

Both are computed with the paper's own metric on the paper's own test set, from
annotations that already exist. No model inference is involved.

Usage:
    python3 Analysis/baselines.py
"""

import collections
import json
import pathlib
import statistics as st

from rescore import ROOT, SECTIONS, load_scorer

GT_PATH = ROOT / "data" / "test_set.json"

# Deepest valid path in each section, used to test whether PrefixSim rewards
# unconditional over-specificity.
DEEPEST_PATH = {
    "Tactic": ["Fake", "Documents (Forgery)",
               "Uncorroborated anonymous sourcing (Anonymity)"],
    "Role": ["Malicious (spreader)", "Creator"],
    "Feature": ["Number", "Individual (lay User)", "Public figure", "Yes (influencer)",
                "Human vs bot", "Human", "Identity", "Actual",
                "Type of activism", "Conspiracy"],
    "Target": ["Group", "Political"],
    "Vulnerability": ["Active crisis"],
}


def majority_annotation(ground_truth):
    """Most frequent complete annotation per section."""
    out = {}
    for key in SECTIONS:
        counts = collections.Counter()
        for message in ground_truth:
            for annotation in message["taxonomy"].get(key, []):
                if annotation:
                    counts[tuple(annotation)] += 1
        out[key] = list(counts.most_common(1)[0][0])
    return out


def constant_predictor(scorer, ground_truth, prediction):
    """Score a system that answers `prediction` for every message."""
    synthetic = [{"id": m["id"], "channel": m["channel"], "message": m["message"],
                  "taxonomy": {k: [list(prediction[k])] for k in SECTIONS}}
                 for m in ground_truth]
    path = ROOT / "analysis" / "_constant.json"
    path.write_text(json.dumps(synthetic), encoding="utf-8")
    return scorer.evaluate_file(str(path), ground_truth)["summary"]


def human_ceiling(scorer, ground_truth):
    """Leave-one-annotator-out agreement, scored exactly as the model is scored.

    Each annotator in turn is treated as the prediction and compared against every
    other annotator for that message, mirroring compare_section's per-annotator
    comparison. Only messages with at least two annotators contribute.
    """
    ceiling = {}
    for key in SECTIONS:
        per_message = []
        for message in ground_truth:
            annotations = [a for a in message["taxonomy"].get(key, []) if a]
            if len(annotations) < 2:
                continue
            scores = []
            for i, held_out in enumerate(annotations):
                for j, reference in enumerate(annotations):
                    if i == j:
                        continue
                    if key == "Feature":
                        scores.append(
                            scorer.compare_feature_annotations(reference, held_out)["score"])
                    else:
                        scores.append(
                            scorer.compare_tree_annotations(key, reference, held_out)["score"])
            per_message.append(st.mean(scores))
        ceiling[key] = (st.mean(per_message), len(per_message))
    return ceiling


def main():
    ground_truth = json.loads(GT_PATH.read_text("utf-8"))
    scorer = load_scorer()

    majority = majority_annotation(ground_truth)
    print("Majority annotation per section")
    for key in SECTIONS:
        print(f"  {key:<15} {majority[key]}")

    print("\nConstant predictors, scored with the paper's metric\n")
    print(f"{'Predictor':<24}" + "".join(f"{k[:13]:>14}" for k in SECTIONS) + f"{'Overall':>10}")
    for label, prediction in [("Majority label", majority),
                              ("Deepest leaf", DEEPEST_PATH)]:
        summary = constant_predictor(scorer, ground_truth, prediction)
        cells = "".join("%14.4f" % summary["section_means"][k] for k in SECTIONS)
        print(f"{label:<24}{cells}{summary['overall_score']:>10.4f}")

    print("\nHuman agreement ceiling, same metric (leave-one-annotator-out)\n")
    for key, (value, n) in human_ceiling(scorer, ground_truth).items():
        print(f"  {key:<15} {value:.4f}   ({n} messages with >= 2 annotators)")
    print("\n  Note: the test set selects the highest-agreement messages per category,")
    print("  so these ceilings are upper bounds by construction.")


if __name__ == "__main__":
    main()
