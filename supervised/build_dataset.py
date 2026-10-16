#!/usr/bin/env python3
"""Turn the annotated corpus into training data for the supervised baseline.

Label space
    Each distinct root-to-leaf path observed in a section is one class, and a
    section is a multi-label problem over its own classes (Tactic 27, Target 13,
    Role 5, Vulnerability 4). Partial paths are already classes in their own
    right because annotators routinely stop at the first level. Combinations are
    NOT classes: Tactic alone has 1468 of them and 823 occur exactly once.

    Feature is four independent single-label problems, one per dimension, since
    no annotator ever gives more than one path per dimension.

Label construction (two variants, --labels)
    per-annotator  one training row per annotator, each carrying that
                   annotator's own judgement. The metric compares a prediction
                   against every annotator separately and averages, so this is
                   what the model is actually scored against.
    majority       one row per message, keeping paths at least two annotators
                   agree on. Cleaner but discards singly-annotated messages.

Unannotated sections count as negatives, i.e. "this annotator saw nothing here",
rather than being masked out of the loss.

Splits are disjoint by channel, so no channel contributes to more than one of
train / dev / test, and the 60-message test set is excluded outright.

    python3 Analysis/supervised/build_dataset.py --labels per-annotator
"""

import argparse
import collections
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from rescore import load_scorer, SECTIONS  # noqa: E402

MESSAGES_DIR = ROOT / "data" / "corpus"
TEST_PATH = ROOT / "data" / "test_set.json"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "data"

FEATURE_DIMS = ["Number", "Human vs bot", "Identity", "Type of activism"]
TREE_SECTIONS = ["Tactic", "Role", "Target", "Vulnerability"]
DEV_FRACTION = 0.15


def annotator_paths(scorer, section, annotation):
    """The set of paths one annotator assigned in one section."""
    if section == "Feature":
        return {dim: tuple(path) for dim, path in
                scorer.split_feature_annotation(annotation).items()}
    return {tuple(p) for p in scorer.split_annotation_into_paths(section, annotation)}


def read_corpus(scorer, excluded_ids, excluded_channels):
    """Every training-eligible message with its per-annotator judgements."""
    messages = []
    for path in sorted(MESSAGES_DIR.glob("*.json")):
        for channel in json.loads(path.read_text("utf-8")):
            if channel["channel"] in excluded_channels:
                continue
            for message in channel["messages"]:
                if message["id"] in excluded_ids or not message.get("message", "").strip():
                    continue
                per_annotator = {}
                for section in SECTIONS:
                    judgements = [a for a in message["taxonomy"].get(section, []) if a]
                    per_annotator[section] = [annotator_paths(scorer, section, a)
                                              for a in judgements]
                messages.append({
                    "id": message["id"],
                    "channel": channel["channel"],
                    "source": path.stem,
                    "text": message["message"],
                    "annotations": per_annotator,
                    "raw": message,
                })
    return messages


def build_label_space(messages, min_support):
    """Classes per section, from what annotators actually used.

    Classes seen fewer than `min_support` times are dropped: they are a long
    tail of annotation noise and one-off multi-value selections, and at 50 the
    surviving classes still cover 98.7-100% of all occurrences. A dropped label
    simply leaves that annotator's row without it, which PrefixSim still credits
    through the shorter prefix.
    """
    space = {section: collections.Counter() for section in TREE_SECTIONS}
    space.update({dim: collections.Counter() for dim in FEATURE_DIMS})

    for message in messages:
        for section in TREE_SECTIONS:
            for judgement in message["annotations"][section]:
                space[section].update(judgement)
        for judgement in message["annotations"]["Feature"]:
            for dim, path in judgement.items():
                if dim in space:
                    space[dim][path] += 1

    return {head: [list(path) for path, n in counts.most_common() if n >= min_support]
            for head, counts in space.items()}


def rows_per_annotator(message):
    """One row per annotator, carrying only that annotator's own labels.

    Annotators do not line up across sections, so row i takes annotator i's
    judgement wherever there is one. A section that annotator left empty is a
    negative for that row, not a gap.
    """
    n = max([len(message["annotations"][s]) for s in SECTIONS] or [0])
    rows = []
    for i in range(n):
        labels = {}
        for section in TREE_SECTIONS:
            judgements = message["annotations"][section]
            labels[section] = sorted(judgements[i]) if i < len(judgements) else []
        feature = message["annotations"]["Feature"]
        chosen = feature[i] if i < len(feature) else {}
        for dim in FEATURE_DIMS:
            labels[dim] = [list(chosen[dim])] if dim in chosen else []
        labels = {k: [list(p) for p in v] if k in TREE_SECTIONS else v
                  for k, v in labels.items()}
        rows.append(labels)
    return rows


def rows_majority(message):
    """One row per message, keeping what at least two annotators agreed on."""
    labels = {}
    for section in TREE_SECTIONS:
        counts = collections.Counter()
        for judgement in message["annotations"][section]:
            counts.update(judgement)
        labels[section] = [list(path) for path, c in counts.items() if c >= 2]
    counts_by_dim = {dim: collections.Counter() for dim in FEATURE_DIMS}
    for judgement in message["annotations"]["Feature"]:
        for dim, path in judgement.items():
            if dim in counts_by_dim:
                counts_by_dim[dim][path] += 1
    for dim in FEATURE_DIMS:
        top = counts_by_dim[dim].most_common(1)
        labels[dim] = [list(top[0][0])] if top and top[0][1] >= 2 else []
    return [labels] if any(labels.values()) else []


def split_channels(messages, seed):
    """Hold out whole channels for dev, so no channel spans both splits."""
    channels = sorted({m["channel"] for m in messages})
    random.Random(seed).shuffle(channels)
    cut = max(1, int(len(channels) * DEV_FRACTION))
    return set(channels[:cut])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", choices=["per-annotator", "majority"],
                        default="per-annotator")
    parser.add_argument("--split-seed", type=int, default=13)
    parser.add_argument("--min-support", type=int, default=50,
                        help="drop classes seen fewer times than this")
    args = parser.parse_args()

    scorer = load_scorer()
    test = json.loads(TEST_PATH.read_text("utf-8"))
    excluded_ids = {m["id"] for m in test}
    excluded_channels = {m["channel"] for m in test}

    messages = read_corpus(scorer, excluded_ids, excluded_channels)
    label_space = build_label_space(messages, args.min_support)
    keep = {head: {tuple(p) for p in classes} for head, classes in label_space.items()}
    dev_channels = split_channels(messages, args.split_seed)

    make_rows = rows_per_annotator if args.labels == "per-annotator" else rows_majority
    splits = {"train": [], "dev": []}
    dev_raw = []
    for message in messages:
        target = "dev" if message["channel"] in dev_channels else "train"
        if target == "dev":
            dev_raw.append((message, message["raw"]))
        for labels in make_rows(message):
            labels = {head: [p for p in paths if tuple(p) in keep[head]]
                      for head, paths in labels.items()}
            splits[target].append({
                "id": message["id"],
                "channel": message["channel"],
                "text": message["text"],
                "labels": labels,
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = args.labels
    for name, rows in splits.items():
        path = OUT_DIR / f"{name}_{suffix}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name:<6} {len(rows):6d} rows  ->  {path.name}")

    # Dev also as whole messages with every annotator kept, in exactly the shape
    # of test_dataset.json, so thresholds can be tuned with the same scorer and
    # the same code path that scores the test set.
    dev_messages = [
        {"id": m["id"], "channel": m["channel"], "message": m["text"],
         "taxonomy": {s: [a for a in m_raw["taxonomy"].get(s, []) if a] for s in SECTIONS}}
        for m, m_raw in dev_raw
    ]
    (OUT_DIR / "dev_messages.json").write_text(
        json.dumps(dev_messages, ensure_ascii=False), encoding="utf-8")
    print(f"dev messages (for threshold tuning): {len(dev_messages)}")

    (OUT_DIR / "label_space.json").write_text(
        json.dumps(label_space, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nclasses per head:")
    for head, classes in label_space.items():
        print(f"  {head:<18} {len(classes):3d}")
    print(f"\nchannels: {len({m['channel'] for m in messages})} "
          f"({len(dev_channels)} held out for dev)")

    empty = collections.Counter()
    for row in splits["train"]:
        for head, paths in row["labels"].items():
            if not paths:
                empty[head] += 1
    n = len(splits["train"])
    print("\nrows whose label is empty (counted as negatives):")
    for head in TREE_SECTIONS + FEATURE_DIMS:
        print(f"  {head:<18} {100 * empty[head] / n:5.1f}%")


if __name__ == "__main__":
    main()
