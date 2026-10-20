#!/usr/bin/env python3
"""The numbers the Results section quotes outside the tables.

Four claims live only in the prose, so they are computed here rather than by hand:
the cost of the Feature tie-break, how the two systems compare on the dimensions
where they disagree, what the union does to precision and recall, and whether the
greedy path matching ever differs from the optimal one.

    python analysis/combination_details.py
"""
import itertools
import json
import pathlib
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rescore import load_scorer, SECTIONS                      # noqa: E402
from make_tables import (GT, runs_for, supervised_runs, combine_runs,   # noqa: E402
                         section_paths, flatten)

BEST = {"mistral": "per_section_fewshot", "qwen": "sub_agents_fewshot"}
TREE = [s for s in SECTIONS if s != "Feature"]


def llm_files(model):
    return sorted((ROOT / "results" / "prompted" / model / BEST[model]).glob("results_seed*.json"))


def load(path):
    return {m["id"]: m for m in json.loads(pathlib.Path(path).read_text("utf-8"))}


def fuse(scorer, sup, llm, first_wins_ties):
    """The union, with the order deciding which system wins a Feature tie."""
    out = []
    for m in GT:
        tax = {}
        for k in SECTIONS:
            a = section_paths(scorer, k, (sup if first_wins_ties else llm)[m["id"]])
            b = section_paths(scorer, k, (llm if first_wins_ties else sup)[m["id"]])
            tax[k] = flatten(list(dict.fromkeys(a + b)))
        out.append({"id": m["id"], "channel": m["channel"], "message": m["message"],
                    "taxonomy": tax})
    return out


def tie_break(scorer, sup_files):
    print("Feature tie-break: which system's path survives when both are equally specific")
    for model in BEST:
        scores = {True: [], False: []}
        for sf, lf in zip(sup_files, llm_files(model)):
            sup, llm = load(sf), load(lf)
            for classifier_first in (True, False):
                tmp = HERE / "_tie.json"
                tmp.write_text(json.dumps(fuse(scorer, sup, llm, classifier_first),
                                          ensure_ascii=False), encoding="utf-8")
                scores[classifier_first].append(
                    scorer.evaluate_file(str(tmp), GT)["summary"]["overall_score"])
        a, b = st.mean(scores[True]), st.mean(scores[False])
        print(f"  {model:<8} classifier wins {a:.4f}   prompted wins {b:.4f}   cost {a - b:+.4f}")


def disagreements(scorer, sup_files, model="mistral"):
    print("\nFeature dimensions where the two systems predict different paths")
    dims, sup_s, llm_s = [], [], []
    for sf, lf in zip(sup_files, llm_files(model)):
        sup, llm = load(sf), load(lf)
        n, a, b = 0, [], []
        for m in GT:
            for ref in [x for x in m["taxonomy"].get("Feature", []) if x]:
                r = scorer.split_feature_annotation(ref)
                p = scorer.split_feature_annotation(
                    scorer.merge_feature_annotations(sup[m["id"]]["taxonomy"]["Feature"]))
                q = scorer.split_feature_annotation(
                    scorer.merge_feature_annotations(llm[m["id"]]["taxonomy"]["Feature"]))
                for dim, ref_path in r.items():
                    if p.get(dim) == q.get(dim):
                        continue
                    n += 1
                    a.append(scorer.prefix_similarity(ref_path, p.get(dim) or []))
                    b.append(scorer.prefix_similarity(ref_path, q.get(dim) or []))
        dims.append(n); sup_s.append(st.mean(a)); llm_s.append(st.mean(b))
    print(f"  {model}: {st.mean(dims):.0f} dimensions per run    "
          f"classifier {st.mean(sup_s):.3f}   prompted {st.mean(llm_s):.3f}")


def precision_recall(scorer, sup_files, model="mistral"):
    print("\nSoft precision and recall, the four sections that have them")

    def measure(path):
        data = load(path)
        acc = {k: ([], []) for k in TREE}
        for ref in GT:
            cmp_ = scorer.normalize_message(data[ref["id"]], merge_annotations=True)
            for k in TREE:
                refs = [a for a in ref["taxonomy"].get(k, []) if a]
                cmps = cmp_["taxonomy"].get(k, [])
                if not refs:
                    continue
                if not cmps:
                    acc[k][0].append(0.0); acc[k][1].append(0.0); continue
                pairs = [scorer.compare_tree_annotations(k, ra, ca)
                         for ra in refs for ca in cmps]
                acc[k][0].append(st.mean(p["precision"] for p in pairs))
                acc[k][1].append(st.mean(p["recall"] for p in pairs))
        return {k: (st.mean(p), st.mean(r)) for k, (p, r) in acc.items()}

    union_files = []
    for i, (sf, lf) in enumerate(zip(sup_files, llm_files(model))):
        tmp = HERE / f"_pr{i}.json"
        tmp.write_text(json.dumps(fuse(scorer, load(sf), load(lf), True),
                                  ensure_ascii=False), encoding="utf-8")
        union_files.append(str(tmp))

    print(f"  {'system':<24}{'P':>8}{'R':>8}")
    for name, files in (("Supervised", sup_files),
                        (f"Prompted ({model})", [str(f) for f in llm_files(model)]),
                        ("Union", union_files)):
        runs = [measure(f) for f in files]
        P = st.mean(st.mean(r[k][0] for k in TREE) for r in runs)
        R = st.mean(st.mean(r[k][1] for k in TREE) for r in runs)
        print(f"  {name:<24}{P:>8.3f}{R:>8.3f}")


def matching(scorer):
    """Does the greedy assignment ever miss the optimum on this evaluation set?"""
    print("\nGreedy path matching against the exact optimum")
    checked = disagree = 0
    for model in BEST:
        for f in llm_files(model):
            data = load(f)
            for ref in GT:
                for k in TREE:
                    for ra in [x for x in ref["taxonomy"].get(k, []) if x]:
                        rp = scorer.split_annotation_into_paths(k, ra)
                        cp = scorer.split_annotation_into_paths(
                            k, data[ref["id"]]["taxonomy"].get(k, [[]])[0])
                        if len(rp) < 2 or len(cp) < 2:
                            continue
                        checked += 1
                        sim = [[scorer.prefix_similarity(x, y) for y in cp] for x in rp]
                        greedy, used_r, used_c = 0.0, set(), set()
                        for s, i, j in sorted(((sim[i][j], i, j) for i in range(len(rp))
                                               for j in range(len(cp))), reverse=True):
                            if i not in used_r and j not in used_c:
                                used_r.add(i); used_c.add(j); greedy += s
                        small, big = min(len(rp), len(cp)), max(len(rp), len(cp))
                        best = max(sum(sim[i][c[i]] if len(rp) <= len(cp) else sim[c[i]][i]
                                       for i in range(small))
                                   for c in itertools.permutations(range(big), small))
                        if abs(best - greedy) > 1e-9:
                            disagree += 1
    print(f"  {checked} comparisons with more than one path on both sides, "
          f"{disagree} where greedy misses the optimum")


def main():
    scorer = load_scorer()
    sup_files = supervised_runs(scorer)[1]
    tie_break(scorer, sup_files)
    disagreements(scorer, sup_files)
    precision_recall(scorer, sup_files)
    matching(scorer)


if __name__ == "__main__":
    main()
