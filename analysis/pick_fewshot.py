#!/usr/bin/env python3
"""Choose the demonstrations for the flat few-shot condition, from the corpus.

The per-section agents use hand-written synthetic examples, a different set for
each section. A flat prompt cannot reuse them, because one demonstration there
has to fill in all five sections of a single message. Inventing a new synthetic
set would add an arbitrary artefact to the comparison, so the demonstrations are
drawn from the corpus instead, under a rule stated in full:

  1. Only messages from channels that contribute nothing to the test set, the
     same exclusion the supervised baseline uses.
  2. All five sections annotated, so a demonstration shows every key filled.
  3. At least two annotators, agreeing exactly on Tactic — the deepest section
     and the one where root errors dominate — so the demonstrated label is not
     one annotator's idiosyncrasy.
  4. Every label valid in the evaluator's taxonomy, and at least three of the
     four Feature dimensions filled. The corpus contains labels the taxonomy
     does not define (Hate Speech > Religious, Gender/sexism where the tree says
     Sexism); demonstrating those would teach paths that can never score.
  5. Between 40 and 600 characters, to keep the prompt within budget.
  6. Stratified over Tactic top-level branches, taking the most frequent
     branches first and one message per branch before any second one, so the
     demonstrations span the decision the model gets most wrong.

    python3 Analysis/pick_fewshot.py --n 8
"""

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from rescore import load_scorer, SECTIONS  # noqa: E402

OUT = (pathlib.Path(__file__).resolve().parents[1] / "systems"
       / "one_agent_fewshot" / "examples_provenance.json")


def all_labels(tree, acc=None):
    """Every label name anywhere in a section's tree."""
    acc = set() if acc is None else acc
    for label, children in tree.items():
        acc.add(label)
        if isinstance(children, dict):
            all_labels(children, acc)
    return acc


def valid_paths(scorer, section, annotation):
    """Paths of this annotation, or None if any raw label is off-taxonomy.

    The splitter drops labels the tree does not contain, so checking only the
    paths it returns would pass annotations that carry Gender/sexism or
    Religious - names the corpus uses and the taxonomy never defines. The raw
    labels have to be checked before they are silently discarded.
    """
    tree = scorer.TAXONOMY_TREES[section]
    known = all_labels(tree)
    for raw in annotation:
        label = scorer.canonicalize_label(section, raw)
        if label not in known and scorer.normalize_text(label) != scorer.normalize_text(section):
            return None
    if section == "Feature":
        dims = scorer.split_feature_annotation(annotation)
        for dim, path in dims.items():
            node = tree
            for label in path:
                if not isinstance(node, dict) or label not in node:
                    return None
                node = node[label]
        return dims
    paths = scorer.split_annotation_into_paths(section, annotation)
    for path in paths:
        node = tree
        for label in path:
            if not isinstance(node, dict) or label not in node:
                return None
            node = node[label]
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=600)
    args = parser.parse_args()

    scorer = load_scorer()
    test = json.loads((ROOT / "data" / "test_set.json").read_text("utf-8"))
    excluded_ids = {m["id"] for m in test}
    excluded_channels = {m["channel"] for m in test}

    candidates = []
    for path in sorted((CORPUS).glob("*.json")):
        for channel in json.loads(path.read_text("utf-8")):
            if channel["channel"] in excluded_channels:
                continue
            for message in channel["messages"]:
                text = message.get("message", "").strip()
                if (message["id"] in excluded_ids
                        or not args.min_chars <= len(text) <= args.max_chars):
                    continue
                per_section = {s: [a for a in message["taxonomy"].get(s, []) if a]
                               for s in SECTIONS}
                if not all(per_section[s] for s in SECTIONS):
                    continue
                checked = {s: valid_paths(scorer, s, per_section[s][0]) for s in SECTIONS}
                if any(v is None for v in checked.values()):
                    continue
                if len(checked["Feature"]) < 3:
                    continue
                tactics = per_section["Tactic"]
                if len(tactics) < 2:
                    continue
                as_sets = [{tuple(p) for p in scorer.split_annotation_into_paths("Tactic", a)}
                           for a in tactics]
                if any(s != as_sets[0] for s in as_sets):
                    continue
                branches = tuple(sorted({p[0] for p in as_sets[0]}))
                candidates.append({
                    "id": message["id"], "channel": channel["channel"], "text": text,
                    "branch": branches[0] if len(branches) == 1 else "+".join(branches),
                    "taxonomy": {s: per_section[s][0] for s in SECTIONS},
                })

    by_branch = collections.defaultdict(list)
    for c in candidates:
        by_branch[c["branch"]].append(c)
    order = sorted(by_branch, key=lambda b: -len(by_branch[b]))

    chosen, round_no = [], 0
    while len(chosen) < args.n and round_no < 5:
        for branch in order:
            if len(chosen) >= args.n:
                break
            pool = by_branch[branch]
            if len(pool) > round_no:
                chosen.append(pool[round_no])
        round_no += 1

    OUT.write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(candidates)} candidates over {len(by_branch)} Tactic branches; "
          f"chose {len(chosen)}\n")
    for c in chosen:
        print(f"  [{c['branch']}] id={c['id']}  {c['text'][:70]!r}")
        for s in SECTIONS:
            print(f"      {s:<14} {c['taxonomy'][s]}")
        print()


if __name__ == "__main__":
    main()
