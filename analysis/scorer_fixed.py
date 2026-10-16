#!/usr/bin/env python3
"""The scorer with the three evaluation bugs fixed, plus optimal matching.

Loads the published scorer and overrides four functions. The original module is
never modified, so `rescore.load_scorer()` still reproduces the old numbers and
the two can be compared fix by fix.

Fixes, each switchable so its effect can be measured on its own:

  KEEP_UNKNOWN   A label that cannot be walked into the tree became invisible to
                 the comparison. It is now emitted as a one-label path, so it
                 counts against precision and recall like any other.
  ALIASES        Three reference labels and a handful of predicted ones are
                 spelling variants of labels that do exist. They are mapped.
  FEATURE_MULTI  Two values of one Feature dimension were concatenated into a
                 single deeper path, which capped a correct single answer at 2/3.
                 Each value is now its own path and the dimension is scored by
                 the same matching used elsewhere.
  OPTIMAL        Greedy descending assignment is replaced by the assignment that
                 maximises total prefix similarity, computed exactly.
"""

import itertools
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rescore import load_scorer  # noqa: E402

KEEP_UNKNOWN = True
ALIASES = True
FEATURE_MULTI = True
OPTIMAL = True

# Reference-side spelling variants, plus the ones the models produce.
EXTRA_ALIASES = {
    "Tactic": {
        "gender/sexism": "Sexism",
        "misinfoagraphic": "Misinfographic",
        "spaming": "Spam",
        "fake content": "Fake",
        "multimedia: cheap": "Cheap",
    },
    "Target": {
        "scientist/medical": "Scientific/medical",
    },
}


def build(keep_unknown=KEEP_UNKNOWN, aliases=ALIASES,
          feature_multi=FEATURE_MULTI, optimal=OPTIMAL):
    sc = load_scorer()

    if aliases:
        for section, mapping in EXTRA_ALIASES.items():
            sc.SECTION_LABEL_ALIASES.setdefault(section, {}).update(mapping)

    # ---- optimal assignment -------------------------------------------------
    def best_assignment(sim, n_ref, n_cmp):
        """Assignment maximising the total score. Exact; the matrices are tiny."""
        if not optimal:
            cands = sorted([(sim[i][j], i, j) for i in range(n_ref)
                            for j in range(n_cmp)], reverse=True)
            ur, uc, out = set(), set(), []
            for s, i, j in cands:
                if i not in ur and j not in uc:
                    ur.add(i); uc.add(j); out.append((i, j, s))
            return out
        small, big = min(n_ref, n_cmp), max(n_ref, n_cmp)
        best, best_total = None, -1.0
        for combo in itertools.permutations(range(big), small):
            if n_ref <= n_cmp:
                pairs = [(i, combo[i]) for i in range(small)]
            else:
                pairs = [(combo[j], j) for j in range(small)]
            total = sum(sim[i][j] for i, j in pairs)
            if total > best_total:
                best_total, best = total, pairs
        return [(i, j, sim[i][j]) for i, j in best]

    def score_path_sets(ref_paths, cmp_paths):
        """F1 over two sets of paths, scored by prefix similarity."""
        if not ref_paths and not cmp_paths:
            return 1.0
        if not ref_paths or not cmp_paths:
            return 0.0
        n_ref, n_cmp = len(ref_paths), len(cmp_paths)
        sim = [[sc.prefix_similarity(ref_paths[i], cmp_paths[j])
                for j in range(n_cmp)] for i in range(n_ref)]
        pairs = best_assignment(sim, n_ref, n_cmp)
        rs, cs = [0.0] * n_ref, [0.0] * n_cmp
        for i, j, s in pairs:
            rs[i] = s; cs[j] = s
        recall = sum(rs) / n_ref
        precision = sum(cs) / n_cmp
        return (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    sc.score_path_sets = score_path_sets

    # ---- keep labels that do not walk into the tree -------------------------
    original_split = sc.split_annotation_into_paths

    def split_keep(section_name, annotation):
        paths = original_split(section_name, annotation)
        if not keep_unknown:
            return paths
        ann = sc.canonicalize_annotation_list(section_name, annotation)
        ann = sc.strip_section_root_if_present(section_name, ann)
        ann = sc.dedupe_consecutive(ann)
        kept = {lab for p in paths for lab in p}
        for lab in ann:
            if lab not in kept:
                paths = paths + [[lab]]
                kept.add(lab)
        return paths

    sc.split_annotation_into_paths = split_keep

    def compare_tree_annotations(section_name, ref_annotation, cmp_annotation):
        ref_paths = sc.split_annotation_into_paths(section_name, ref_annotation)
        cmp_paths = sc.split_annotation_into_paths(section_name, cmp_annotation)
        return {"score": round(score_path_sets(ref_paths, cmp_paths), 4),
                "ref_paths": ref_paths, "cmp_paths": cmp_paths, "matches": []}

    sc.compare_tree_annotations = compare_tree_annotations

    # ---- one Feature dimension may carry several values ---------------------
    def split_feature_multi(flat_labels):
        """Per dimension, the list of paths rather than one concatenated path."""
        flat_labels = sc.strip_section_root_if_present("Feature", flat_labels)
        out, root, cur = {}, None, []

        def flush():
            if root is not None and cur:
                out.setdefault(root, []).append(sc.dedupe_consecutive(cur))

        for raw in flat_labels:
            label = sc.canonicalize_label("Feature", raw)
            if label in sc.FEATURE_TOP_LEVEL:
                flush(); root, cur = label, [label]; continue
            if root is None:
                continue
            subtree = sc.TAXONOMY_TREES["Feature"][root]
            node = subtree
            ok = True
            for step in cur[1:]:
                if isinstance(node, dict) and step in node:
                    node = node[step]
                else:
                    ok = False; break
            if ok and isinstance(node, dict) and label in node:
                cur.append(label)                 # deeper in the same value
            else:
                flush(); cur = [root, label]      # a second value of this dimension
        flush()
        return out

    def compare_feature_multi(ref_annotation, cmp_annotation):
        ref = split_feature_multi(ref_annotation)
        cmp = split_feature_multi(cmp_annotation)
        dim_scores = {}
        for dim in sorted(ref):
            dim_scores[dim] = score_path_sets(ref[dim], cmp.get(dim, []))
        return {"score": sc.average(list(dim_scores.values()), default=0.0),
                "dimension_scores": dim_scores,
                "reference_paths": ref, "compared_paths": cmp}

    if feature_multi:
        sc.split_feature_multi = split_feature_multi
        sc.compare_feature_annotations = compare_feature_multi

    return sc


if __name__ == "__main__":
    print(build().__name__)
