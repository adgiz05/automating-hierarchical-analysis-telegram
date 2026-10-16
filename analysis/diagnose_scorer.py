#!/usr/bin/env python3
"""Count what the scorer silently discards. Read-only diagnostic."""
import collections, glob, json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rescore import load_scorer, SECTIONS

sc = load_scorer()
GT = json.loads((ROOT / "data" / "test_set.json").read_text("utf-8"))

def dropped(section, annotation):
    """Labels present after canonicalization but absent from the emitted paths."""
    ann = sc.canonicalize_annotation_list(section, annotation)
    ann = sc.strip_section_root_if_present(section, ann)
    ann = sc.dedupe_consecutive(ann)
    if not ann:
        return []
    paths = sc.split_annotation_into_paths(section, ann)
    kept = set()
    for p in paths:
        kept.update(p)
    return [l for l in ann if l not in kept]

# ---- reference side ----
ref_drop = collections.Counter()
ref_msgs = collections.Counter()
ref_ann_total = collections.Counter()
for m in GT:
    for s in SECTIONS:
        if s == "Feature":
            continue
        for a in m["taxonomy"].get(s, []):
            if not a:
                continue
            ref_ann_total[s] += 1
            d = dropped(s, a)
            if d:
                ref_msgs[s] += 1
                for l in d:
                    ref_drop[(s, l)] += 1

print("=== GROUND TRUTH: labels discarded by split_annotation_into_paths ===")
print(f"{'section':<16}{'annotations':>12}{'affected':>10}")
for s in SECTIONS:
    if s == "Feature":
        continue
    print(f"{s:<16}{ref_ann_total[s]:>12}{ref_msgs[s]:>10}")
print()
for (s, l), n in ref_drop.most_common():
    print(f"  {n:4d}  {s:<14} {l!r}")

# ---- prediction side ----
print("\n=== PREDICTIONS: labels discarded, across all 60 controlled runs ===")
pred_drop = collections.Counter()
pred_total = collections.Counter()
pred_aff = collections.Counter()
for f in sorted(glob.glob(str(ROOT/"Analysis"/"runs_controlled"/"*"/"*"/"results_seed*.json"))):
    data = json.loads(pathlib.Path(f).read_text("utf-8"))
    items = data if isinstance(data, list) else data.get("results", [])
    for it in items:
        tax = it.get("taxonomy") or it.get("prediction") or {}
        for s in SECTIONS:
            if s == "Feature":
                continue
            a = tax.get(s)
            if not a:
                continue
            pred_total[s] += 1
            d = dropped(s, a)
            if d:
                pred_aff[s] += 1
                for l in d:
                    pred_drop[(s, l)] += 1
print(f"{'section':<16}{'predictions':>12}{'affected':>10}{'pct':>8}")
for s in SECTIONS:
    if s == "Feature":
        continue
    t = pred_total[s]
    print(f"{s:<16}{t:>12}{pred_aff[s]:>10}{(100*pred_aff[s]/t if t else 0):>7.1f}%")
print()
for (s, l), n in pred_drop.most_common(25):
    print(f"  {n:5d}  {s:<14} {l!r}")
