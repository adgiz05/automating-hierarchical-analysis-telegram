#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluation script for taxonomy classification pipeline.

Compares LLM results against human-annotated ground truth using:
- Text normalization (case-insensitive, unicode)
- Label aliases to absorb LLM typos
- Robust Feature dimension splitting
- Tree-based path inference for partial labels
- prefix_similarity scoring (common_prefix / max_length)
"""

import json
import sys
import re
import unicodedata
from pathlib import Path
from statistics import mean
from copy import deepcopy
from itertools import product


# ============================================================
# CONFIG
# ============================================================

GROUND_TRUTH_PATH = Path("test_dataset.json")
RESULTS_DIR       = Path("Results")
RESULTS_PATH      = Path("results.json")
EVALUATION_PATH   = Path("evaluation.json")

TAXONOMY_SECTIONS = ["Tactic", "Role", "Feature", "Target", "Vulnerability"]

PENALIZE_EXTRA_FEATURE_DIMENSIONS = False
INCLUDE_PAIR_DETAILS = True
MERGE_COMPARED_ANNOTATIONS_PER_SECTION = True


# ============================================================
# TAXONOMY TREES
# ============================================================

TAXONOMY_TREES = {
    "Role": {
        "Malicious (spreader)": {
            "Creator": {},
            "Not creator": {},
            "Unclear": {}
        },
        "Not malicious": {}
    },

    "Tactic": {
        "Hate Speech": {
            "Racism": {},
            "Sexism": {},
            "Classism": {},
            "Anti-semitism": {},
            "Political": {}
        },
        "Fake": {
            "Documents (Forgery)": {
                "Uncorroborated anonymous sourcing (Anonymity)": {}
            },
            "Multimedia": {
                "Cheap": {},
                "Fake": {},
                "Others": {}
            }
        },
        "Document manipulation": {
            "Misinfographic": {},
            "Recontextualized media": {},
            "Typesquatting": {}
        },
        "Discourse manipulation": {
            "Testimonial": {},
            "Captious language": {},
            "Distributed amplification": {},
            "Emotion contagious": {},
            "Evidence collage": {},
            "Gaming an algorithm": {},
            "Reputation management": {},
            "Targeted harassment": {}
        },
        "Others": {
            "Trolling": {},
            "Memes": {},
            "Viral slogans": {},
            "Spam": {},
            "Swarming": {}
        },
        "Irrelevant (default)": {}
    },

    "Feature": {
        "Number": {
            "Individual (lay User)": {
                "Public figure": {
                    "Yes (influencer)": {},
                    "No": {}
                }
            },
            "Group": {
                "Public entity": {
                    "Yes": {
                        "Company/business": {},
                        "Influencer company (public relations/marketing firm)": {}
                    },
                    "No": {}
                }
            },
            "Unclear": {}
        },
        "Human vs bot": {
            "Human": {},
            "Bot": {},
            "Cyborg": {},
            "Unclear": {}
        },
        "Identity": {
            "Actual": {},
            "Hijacked": {},
            "Impersonation": {},
            "Phishing": {},
            "Unclear": {}
        },
        "Type of activism": {
            "Conspiracy": {},
            "Politics": {},
            "Extremism": {},
            "Others": {},
            "Unclear": {}
        }
    },

    "Target": {
        "Individual": {
            "Activist": {},
            "Political": {},
            "Scientific/medical": {},
            "Minorities": {},
            "Others": {}
        },
        "Group": {
            "Activist": {},
            "Political": {},
            "Scientific/medical": {},
            "Minorities": {},
            "Others": {}
        },
        "Undetermined": {}
    },

    "Vulnerability": {
        "Active crisis": {},
        "Breaking news event": {},
        "Election period": {},
        "Wedge issue": {}
    }
}


# ============================================================
# LABEL ALIASES (absorb LLM typos)
# ============================================================

SECTION_LABEL_ALIASES = {
    "Role": {
        "malicious": "Malicious (spreader)",
        "malicious spreader": "Malicious (spreader)",
        "spreader": "Malicious (spreader)",
        "not malicious*": "Not malicious",
        "non malicious": "Not malicious",
        "non-malicious": "Not malicious",
        "not creator*": "Not creator",
        "creator*": "Creator",
    },

    "Tactic": {
        "hate speech*": "Hate Speech",
        "document manipulation*": "Document manipulation",
        "discourse manipulation*": "Discourse manipulation",
        "irrelevant": "Irrelevant (default)",
        "irrelevant default": "Irrelevant (default)",
        "irrelevant (default)*": "Irrelevant (default)",

        "anti semitism": "Anti-semitism",
        "antisemitism": "Anti-semitism",
        "anti-semitism*": "Anti-semitism",

        "document forgery": "Documents (Forgery)",
        "documents forgery": "Documents (Forgery)",

        "misinfographic": "Misinfographic",
        "misingographic": "Misinfographic",

        "re contextualized media": "Recontextualized media",
        "re-contextualized media": "Recontextualized media",

        "typosquatting": "Typesquatting",

        "captious language*": "Captious language", 

        "distributed amplication": "Distributed amplification",
        "gaming algorithm": "Gaming an algorithm",
        "gaming the algorithm": "Gaming an algorithm",

        "targeted harassement": "Targeted harassment",

        "evidence college": "Evidence collage",

        "viral slogan": "Viral slogans",

        "mems": "Memes",
        "meme": "Memes",

        "testimonial*": "Testimonial",

        "emotion contagious*": "Emotion contagious",
        "others (default)": "Others",
    },

    "Feature": {
        "human bot": "Human vs bot",
        "human / bot": "Human vs bot",
        "human vs. bot": "Human vs bot",
        "human versus bot": "Human vs bot",
        "vs bot": "Human vs bot",

        "type activism": "Type of activism",
        "type of activisim": "Type of activism",
        "type of activiism": "Type of activism",
        "number of people": "Number",

        "individual": "Individual (lay User)",
        "individual lay user": "Individual (lay User)",
        "individual ( lay user)": "Individual (lay User)",
        "lay user": "Individual (lay User)",

        "public figures": "Public figure",

        "influencer": "Yes (influencer)",
        "yes influencer": "Yes (influencer)",
        "yes (influencer)": "Yes (influencer)",

        "company": "Company/business",
        "business": "Company/business",
        "company business": "Company/business",

        "influencer company": "Influencer company (public relations/marketing firm)",
        "marketing firm": "Influencer company (public relations/marketing firm)",
        "pr firm": "Influencer company (public relations/marketing firm)",

        "actual identity": "Actual",
        "impersonate": "Impersonation",
        "impersonation account": "Impersonation",
        "phising": "Phishing",

        "other": "Others",
    },

    "Target": {
        "targets": "Target",
        "individuals": "Individual",
        "groups": "Group",
        "scientific medical": "Scientific/medical",
        "scientific-medical": "Scientific/medical",
        "minority": "Minorities",
        "other": "Others",
    },

    "Vulnerability": {
        "active crisis event": "Active crisis",
        "breaking news": "Breaking news event",
        "news event": "Breaking news event",
        "election": "Election period",
        "wedge issues": "Wedge issue",
    }
}


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """Case-insensitive, unicode-normalized text for comparison."""
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("&", " and ")
    text = re.sub(r"[._\-]+", " ", text)
    text = re.sub(r"[/]+", " / ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _build_label_lookups():
    """Build normalized-text → canonical-label lookup tables."""
    lookups = {}
    for section_name, tree in TAXONOMY_TREES.items():
        labels = _deep_get_all_labels(tree)
        lookups[section_name] = {normalize_text(label): label for label in labels}
    return lookups


def _deep_get_all_labels(tree):
    """Extract all label strings from a taxonomy tree."""
    labels = set()
    for key, children in tree.items():
        labels.add(key)
        if isinstance(children, dict):
            labels.update(_deep_get_all_labels(children))
    return labels


SECTION_LABEL_LOOKUPS = _build_label_lookups()


# ============================================================
# CANONICALIZATION
# ============================================================

def canonicalize_label(section_name, raw_label):
    """Normalize a single label using lookups and aliases."""
    if raw_label is None:
        return ""

    raw_label = str(raw_label).strip()
    norm = normalize_text(raw_label)

    # 1) Exact match against canonical labels
    lookup = SECTION_LABEL_LOOKUPS.get(section_name, {})
    if norm in lookup:
        return lookup[norm]

    # 2) Section-specific aliases
    section_aliases = SECTION_LABEL_ALIASES.get(section_name, {})
    if norm in section_aliases:
        return section_aliases[norm]

    return raw_label


def canonicalize_annotation_list(section_name, annotation):
    """Canonicalize each label in an annotation list."""
    if annotation is None:
        return []
    if isinstance(annotation, str):
        annotation = [annotation]
    if not isinstance(annotation, list):
        return []
    return [canonicalize_label(section_name, item) for item in annotation]


# ============================================================
# SCORING HELPERS
# ============================================================

def prefix_similarity(path_a, path_b):
    """Common prefix length / len(reference). LLM is not penalized for being more specific."""
    if not path_a or not path_b:
        return 0.0
    common = 0
    for a, b in zip(path_a, path_b):
        if a == b:
            common += 1
        else:
            break
    return common / len(path_a)


def average(values, default=0.0):
    valid = [v for v in values if v is not None]
    return mean(valid) if valid else default


def safe_max(values, default=None):
    valid = [v for v in values if v is not None]
    return max(valid) if valid else default


def safe_min(values, default=None):
    valid = [v for v in values if v is not None]
    return min(valid) if valid else default


def dedupe_consecutive(seq):
    if not seq:
        return []
    result = [seq[0]]
    for item in seq[1:]:
        if item != result[-1]:
            result.append(item)
    return result


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += 1
        else:
            break
    return n


# ============================================================
# TREE PATH HELPERS
# ============================================================

def strip_section_root_if_present(section_name, annotation):
    """Remove the section name if it appears as the first element."""
    if not annotation:
        return annotation
    first_norm = normalize_text(annotation[0])
    section_norm = normalize_text(section_name)
    if first_norm == section_norm:
        return annotation[1:]
    return annotation


def normalize_tree_annotation(section_name, annotation):
    ann = canonicalize_annotation_list(section_name, annotation)
    ann = strip_section_root_if_present(section_name, ann)
    ann = dedupe_consecutive(ann)
    return ann


def find_all_paths_to_label(tree, target_label, current_path=None):
    """Find all paths from root to target_label within the tree."""
    if current_path is None:
        current_path = []
    results = []
    for node_label, children in tree.items():
        new_path = current_path + [node_label]
        if node_label == target_label:
            results.append(new_path)
        if isinstance(children, dict):
            results.extend(find_all_paths_to_label(children, target_label, new_path))
    return results


def infer_best_tree_path(section_name, labels):
    """Infer the best valid tree path from loose labels."""
    tree = TAXONOMY_TREES.get(section_name)
    if not tree:
        return []

    candidate_paths = []
    for label in labels:
        candidate_paths.extend(find_all_paths_to_label(tree, label))

    if not candidate_paths:
        return []

    labels_set = set(labels)
    scored = []
    for path in candidate_paths:
        overlap = sum(1 for x in path if x in labels_set)
        scored.append((overlap, len(path), path))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    top = scored[0]
    if top[0] > 0:
        return top[2]

    return []


# ============================================================
# FEATURE SPECIAL HANDLING
# ============================================================

FEATURE_TOP_LEVEL = set(TAXONOMY_TREES["Feature"].keys())
FEATURE_DIMENSION_ORDER = list(TAXONOMY_TREES["Feature"].keys())


def split_feature_annotation(flat_labels):
    """Split a flat Feature list into per-dimension paths."""
    flat_labels = strip_section_root_if_present("Feature", flat_labels)

    paths = {}
    current_root = None
    current_path = []

    for raw_label in flat_labels:
        label = canonicalize_label("Feature", raw_label)

        if label in FEATURE_TOP_LEVEL:
            if current_root is not None and current_path:
                paths[current_root] = dedupe_consecutive(current_path)
            current_root = label
            current_path = [label]
        else:
            if current_root is not None:
                if not current_path or label != current_path[-1]:
                    current_path.append(label)

    if current_root is not None and current_path:
        paths[current_root] = dedupe_consecutive(current_path)

    return paths


def merge_feature_path(existing_path, new_path):
    """Merge two paths for the same Feature dimension, keeping the more specific one."""
    if not existing_path:
        return new_path
    if not new_path:
        return existing_path

    cpl = common_prefix_len(existing_path, new_path)
    if cpl == len(existing_path) and len(new_path) >= len(existing_path):
        return new_path
    if cpl == len(new_path) and len(existing_path) >= len(new_path):
        return existing_path
    return new_path if len(new_path) > len(existing_path) else existing_path


def rebuild_feature_from_paths(paths_by_dim):
    """Rebuild a flat Feature list from per-dimension paths in canonical order."""
    merged = []
    for dim in FEATURE_DIMENSION_ORDER:
        path = paths_by_dim.get(dim)
        if path:
            merged.extend(path)
    return merged


def merge_feature_annotations(annotations):
    """Merge multiple Feature annotations into one."""
    concatenated = []
    for ann in annotations:
        ann = canonicalize_annotation_list("Feature", ann)
        ann = strip_section_root_if_present("Feature", ann)
        concatenated.extend(ann)

    merged_paths = {}
    current_root = None
    current_path = []

    def flush():
        nonlocal current_root, current_path, merged_paths
        if current_root is not None and current_path:
            current_path = dedupe_consecutive(current_path)
            prev = merged_paths.get(current_root)
            merged_paths[current_root] = merge_feature_path(prev, current_path)

    for label in concatenated:
        label = canonicalize_label("Feature", label)
        if label in FEATURE_TOP_LEVEL:
            flush()
            current_root = label
            current_path = [label]
        else:
            if current_root is not None:
                if not current_path or label != current_path[-1]:
                    current_path.append(label)

    flush()
    return rebuild_feature_from_paths(merged_paths)


def compare_feature_annotations(ref_annotation, cmp_annotation):
    """Compare two Feature annotations dimension by dimension."""
    ref_paths = split_feature_annotation(ref_annotation)
    cmp_paths = split_feature_annotation(cmp_annotation)

    dims_to_evaluate = set(ref_paths.keys())
    dim_scores = {}

    for dim in sorted(dims_to_evaluate):
        ref_path = ref_paths.get(dim)
        cmp_path = cmp_paths.get(dim)

        if ref_path is None and cmp_path is None:
            dim_scores[dim] = None
        elif ref_path is not None and cmp_path is None:
            dim_scores[dim] = 0.0
        else:
            dim_scores[dim] = prefix_similarity(ref_path, cmp_path)

    score = average(list(dim_scores.values()), default=0.0)
    return {
        "score": score,
        "dimension_scores": dim_scores,
        "reference_paths": {k: v for k, v in ref_paths.items()},
        "compared_paths": {k: v for k, v in cmp_paths.items()},
    }


# ============================================================
# TREE PATH SPLITTING
# ============================================================

def split_annotation_into_paths(section_name, annotation):
    """Split a single flat annotation into individual tree paths.

    E.g. ["Hate Speech", "Anti-semitism", "Document manipulation", "Recontextualized media"]
    becomes [["Hate Speech", "Anti-semitism"], ["Document manipulation", "Recontextualized media"]].

    Uses tree-aware walking (same logic as merge_tree_section_annotations)
    but returns the list of individual paths instead of flattening them.
    """
    ann = canonicalize_annotation_list(section_name, annotation)
    ann = strip_section_root_if_present(section_name, ann)
    ann = dedupe_consecutive(ann)

    if not ann:
        return []

    tree = TAXONOMY_TREES.get(section_name)
    if not tree:
        return [ann]

    paths = []
    active_path = []

    for lab in ann:
        if lab in tree:
            if active_path:
                paths.append(active_path)
            active_path = [lab]
        else:
            if active_path:
                # Case A: direct child of current path
                if is_child_of(tree, active_path, lab):
                    active_path.append(lab)
                else:
                    # Case B: backtrack to an ancestor
                    matched = False
                    for i in range(len(active_path) - 1, -1, -1):
                        ancestor_path = active_path[:i+1]
                        if is_child_of(tree, ancestor_path, lab):
                            paths.append(active_path)
                            active_path = ancestor_path + [lab]
                            matched = True
                            break
                    # Case C: separate branch entirely
                    if not matched:
                        inferred = find_all_paths_to_label(tree, lab)
                        if inferred:
                            paths.append(active_path)
                            active_path = inferred[0]
            else:
                inferred = find_all_paths_to_label(tree, lab)
                if inferred:
                    active_path = inferred[0]

    if active_path:
        paths.append(active_path)

    return paths


# ============================================================
# TREE COMPARISON (bipartite path matching)
# ============================================================

def compare_tree_annotations(section_name, ref_annotation, cmp_annotation):
    """Compare two tree-path annotations using bipartite path matching.

    1. Split both annotations into individual tree paths.
    2. Greedy 1-to-1 matching maximizing prefix_similarity.
    3. Compute precision, recall, and F1.
    """
    ref_paths = split_annotation_into_paths(section_name, ref_annotation)
    cmp_paths = split_annotation_into_paths(section_name, cmp_annotation)

    # Edge cases
    if not ref_paths and not cmp_paths:
        return {"score": 1.0, "precision": 1.0, "recall": 1.0,
                "ref_paths": [], "cmp_paths": [], "matches": []}
    if not ref_paths or not cmp_paths:
        return {"score": 0.0, "precision": 0.0, "recall": 0.0,
                "ref_paths": ref_paths, "cmp_paths": cmp_paths, "matches": []}

    n_ref = len(ref_paths)
    n_cmp = len(cmp_paths)

    # Pairwise similarity matrix
    sim = [[prefix_similarity(ref_paths[i], cmp_paths[j])
            for j in range(n_cmp)] for i in range(n_ref)]

    # Greedy 1-to-1 matching (descending score)
    candidates = sorted(
        [(sim[i][j], i, j) for i in range(n_ref) for j in range(n_cmp)],
        reverse=True
    )
    used_ref, used_cmp = set(), set()
    matches = []
    for sc, i, j in candidates:
        if i not in used_ref and j not in used_cmp:
            used_ref.add(i)
            used_cmp.add(j)
            matches.append({"ref_idx": i, "cmp_idx": j, "score": round(sc, 4),
                            "ref_path": ref_paths[i], "cmp_path": cmp_paths[j]})

    # Recall: avg best-match score per ref path (0 for unmatched)
    ref_scores = [0.0] * n_ref
    for m in matches:
        ref_scores[m["ref_idx"]] = m["score"]
    recall = sum(ref_scores) / n_ref

    # Precision: avg best-match score per cmp path (0 for unmatched)
    cmp_scores = [0.0] * n_cmp
    for m in matches:
        cmp_scores[m["cmp_idx"]] = m["score"]
    precision = sum(cmp_scores) / n_cmp

    # F1
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "score": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "ref_paths": ref_paths,
        "cmp_paths": cmp_paths,
        "matches": matches,
    }


# ============================================================
# MERGE LLM ANNOTATIONS PER SECTION
# ============================================================

def get_subtree(tree, path):
    """Navigate the taxonomy tree following a path."""
    curr = tree
    for node in path:
        if isinstance(curr, dict) and node in curr:
            curr = curr[node]
        else:
            return None
    return curr

def is_child_of(tree, parent_path, child_label):
    """Check if child_label is a direct child of the last element in parent_path."""
    subtree = get_subtree(tree, parent_path)
    return isinstance(subtree, dict) and child_label in subtree

def merge_tree_section_annotations(section_name, annotations):
    """Merge multiple LLM annotations into one for tree-based sections."""
    # 1. Normalize and canonicalize all labels into a single flat list
    flat = []
    for ann in annotations:
        ann = canonicalize_annotation_list(section_name, ann)
        ann = strip_section_root_if_present(section_name, ann)
        flat.extend(ann)
    flat = dedupe_consecutive(flat)

    if not flat:
        return []

    tree = TAXONOMY_TREES[section_name]
    paths = []
    active_path = []

    for lab in flat:
        if lab in tree:
            if active_path:
                paths.append(active_path)
            active_path = [lab]
        else:
            if active_path:
                # Case A: direct child
                if is_child_of(tree, active_path, lab):
                    active_path.append(lab)
                else:
                    # Case B: backtracking to ancestors
                    matched = False
                    for i in range(len(active_path) - 1, -1, -1):
                        ancestor_path = active_path[:i+1]
                        if is_child_of(tree, ancestor_path, lab):
                            paths.append(active_path)
                            active_path = ancestor_path + [lab]
                            matched = True
                            break
                    # Case C: separate branch entirely
                    if not matched:
                        inferred_paths = find_all_paths_to_label(tree, lab)
                        if inferred_paths:
                            paths.append(active_path)
                            active_path = inferred_paths[0]
            else:
                inferred_paths = find_all_paths_to_label(tree, lab)
                if inferred_paths:
                    active_path = inferred_paths[0]

    if active_path:
        paths.append(active_path)

    merged = []
    for path in paths:
        merged.extend(path)
    return merged


def merge_section_annotations(section_name, annotations):
    """Merge all annotations for a section from the LLM."""
    if not annotations:
        return []
    if section_name == "Feature":
        return merge_feature_annotations(annotations)
    return merge_tree_section_annotations(section_name, annotations)


def merge_compared_taxonomy(taxonomy):
    """Merge LLM taxonomy so each section has at most one annotation."""
    merged = {}
    for section_name, annotations in taxonomy.items():
        if not annotations:
            merged[section_name] = []
            continue
        merged_ann = merge_section_annotations(section_name, annotations)
        merged[section_name] = [merged_ann] if merged_ann else []
    return merged


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_taxonomy(taxonomy):
    """Canonicalize all labels in a taxonomy dict."""
    if not isinstance(taxonomy, dict):
        return {}
    normalized = {}
    for raw_section_name, annotations in taxonomy.items():
        # Simple section name normalization
        section_name = raw_section_name.strip()
        if section_name not in normalized:
            normalized[section_name] = []
        if isinstance(annotations, list):
            for ann in annotations:
                normalized[section_name].append(
                    canonicalize_annotation_list(section_name, ann)
                )
    return normalized


def normalize_message(msg, merge_annotations=False):
    msg = deepcopy(msg)
    msg["taxonomy"] = normalize_taxonomy(msg.get("taxonomy", {}))
    if merge_annotations:
        msg["taxonomy"] = merge_compared_taxonomy(msg["taxonomy"])
    return msg


# ============================================================
# SECTION COMPARISON
# ============================================================

def compare_section(section_name, ref_annotations, cmp_annotations):
    """Compare all reference annotations against all compared annotations."""
    ref_annotations = ref_annotations or []
    cmp_annotations = cmp_annotations or []

    if not ref_annotations:
        return None  # No ground truth for this section

    if not cmp_annotations:
        return {
            "mean_score": 0.0,
            "max_score": 0.0,
            "min_score": 0.0,
            "llm_path": [],
            "pair_scores": [],
            "note": "LLM returned no annotation for this section.",
        }

    pair_results = []

    for ref_idx, cmp_idx in product(range(len(ref_annotations)), range(len(cmp_annotations))):
        ref_ann = ref_annotations[ref_idx]
        cmp_ann = cmp_annotations[cmp_idx]

        if section_name == "Feature":
            result = compare_feature_annotations(ref_ann, cmp_ann)
            pair_results.append({
                "annotator": ref_idx,
                "score": round(result["score"], 4),
                "dimension_scores": {k: round(v, 4) if v is not None else None
                                     for k, v in result["dimension_scores"].items()},
                "reference": ref_ann,
            })
        else:
            result = compare_tree_annotations(section_name, ref_ann, cmp_ann)
            pair_results.append({
                "annotator": ref_idx,
                "score": round(result["score"], 4),
                "reference": ref_ann,
            })

    scores = [p["score"] for p in pair_results]
    mean_score = average(scores, default=0.0)
    max_score = safe_max(scores, default=0.0)
    min_score = safe_min(scores, default=0.0)

    # Get the LLM path for display
    llm_path = cmp_annotations[0] if cmp_annotations else []

    return {
        "mean_score": round(mean_score, 4),
        "max_score": round(max_score, 4),
        "min_score": round(min_score, 4),
        "llm_path": llm_path,
        "pair_scores": pair_results,
    }


# ============================================================
# MESSAGE COMPARISON
# ============================================================

def compare_message(ref_msg, cmp_msg):
    """Compare a single message across all taxonomy sections."""
    ref_tax = ref_msg.get("taxonomy", {})
    cmp_tax = cmp_msg.get("taxonomy", {}) if cmp_msg else {}

    sections = {}
    overall_score = 0.0
    best_match_score = 0.0

    for key in TAXONOMY_SECTIONS:
        ref_annotations = ref_tax.get(key, [])
        cmp_annotations = cmp_tax.get(key, [])

        section_result = compare_section(key, ref_annotations, cmp_annotations)
        sections[key] = section_result

        if section_result is not None:
            overall_score += section_result["mean_score"]
            best_match_score += section_result["max_score"]

    return {
        "channel": ref_msg.get("channel"),
        "id": ref_msg.get("id"),
        "message": ref_msg.get("message"),
        "overall_score": round(overall_score, 4),
        "best_match_score": round(best_match_score, 4),
        "sections": sections,
    }


# ============================================================
# MAIN
# ============================================================

def evaluate_file(results_file_path, ground_truth):
    with open(results_file_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    # Normalize ground truth (keep per-annotator separation)
    gt_normalized = [normalize_message(m, merge_annotations=False) for m in ground_truth]

    # Normalize and merge LLM results
    llm_normalized = {}
    for r in results:
        norm = normalize_message(r, merge_annotations=MERGE_COMPARED_ANNOTATIONS_PER_SECTION)
        llm_normalized[norm["id"]] = norm

    evaluations = []
    section_mean_totals = {k: [] for k in TAXONOMY_SECTIONS}
    section_max_totals = {k: [] for k in TAXONOMY_SECTIONS}

    for gt_entry in gt_normalized:
        entry_id = gt_entry["id"]
        llm_entry = llm_normalized.get(entry_id)

        if llm_entry is None:
            continue

        result = compare_message(gt_entry, llm_entry)
        evaluations.append(result)

        for key in TAXONOMY_SECTIONS:
            section = result["sections"].get(key)
            if section is not None:
                section_mean_totals[key].append(section["mean_score"])
                section_max_totals[key].append(section["max_score"])

    # Build summary
    global_section_means = {}
    global_section_maxes = {}
    for key in TAXONOMY_SECTIONS:
        scores = section_mean_totals[key]
        max_scores = section_max_totals[key]
        global_section_means[key] = round(sum(scores) / len(scores), 4) if scores else None
        global_section_maxes[key] = round(sum(max_scores) / len(max_scores), 4) if max_scores else None

    valid_means = [v for v in global_section_means.values() if v is not None]
    valid_maxes = [v for v in global_section_maxes.values() if v is not None]
    global_overall = round(sum(valid_means), 4) if valid_means else 0.0
    global_best_match = round(sum(valid_maxes), 4) if valid_maxes else 0.0

    return {
        "summary": {
            "total_messages": len(evaluations),
            "overall_score": global_overall,
            "best_match_score": global_best_match,
            "section_means": global_section_means,
            "section_best_match_means": global_section_maxes,
        },
        "evaluations": evaluations,
    }


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    # 1. Determine which results files to evaluate
    results_files = []
    if RESULTS_DIR.exists():
        # Get all JSON files matching results_*.json
        results_files = sorted(list(RESULTS_DIR.glob("results_*.json")))
        if not results_files:
            # Fallback to any JSON files in the Results directory
            results_files = sorted(list(RESULTS_DIR.glob("*.json")))

    # Fallback to legacy results.json if no files found in Results/
    if not results_files and RESULTS_PATH.exists():
        results_files = [RESULTS_PATH]

    if not results_files:
        print(f"Error: No results files found in '{RESULTS_DIR}' or at '{RESULTS_PATH}'.", file=sys.stderr)
        sys.exit(1)

    runs_data = []

    # 2. Evaluate each file separately and print its summary
    for file_path in results_files:
        try:
            run_result = evaluate_file(file_path, ground_truth)
            summary = run_result["summary"]
            runs_data.append({
                "filename": file_path.name,
                "summary": summary,
                "evaluations": run_result["evaluations"]
            })

            global_overall = summary["overall_score"]
            global_best_match = summary["best_match_score"]
            global_section_means = summary["section_means"]
            global_section_maxes = summary["section_best_match_means"]

            print(f"\n{'='*60}")
            print(f"  EVALUATION SUMMARY: {file_path.name}")
            print(f"{'='*60}")
            print(f"  Messages evaluated: {summary['total_messages']}")
            print(f"  Overall score (mean):       {global_overall} / 5.0")
            print(f"  Overall score (best match): {global_best_match} / 5.0")
            print(f"{'─'*60}")
            print(f"  {'Section':<16} {'Mean':>8} {'Best':>8}  Bar (mean)")
            print(f"{'─'*60}")
            for key in TAXONOMY_SECTIONS:
                m = global_section_means[key]
                b = global_section_maxes[key]
                bar = "█" * int((m or 0) * 20) + "░" * (20 - int((m or 0) * 20))
                m_str = f"{m:.4f}" if m is not None else "null"
                b_str = f"{b:.4f}" if b is not None else "null"
                print(f"  {key:<16} {m_str:>8} {b_str:>8}  {bar}")
            print(f"{'='*60}")

        except Exception as e:
            print(f"Error evaluating file {file_path}: {e}", file=sys.stderr)

    if not runs_data:
        print("Error: No successful runs evaluated.", file=sys.stderr)
        sys.exit(1)

    # 3. Calculate and print the overall average summary
    avg_overall_mean = sum(r["summary"]["overall_score"] for r in runs_data) / len(runs_data)
    avg_overall_best = sum(r["summary"]["best_match_score"] for r in runs_data) / len(runs_data)

    avg_section_means = {}
    avg_section_bests = {}
    for key in TAXONOMY_SECTIONS:
        section_means = [r["summary"]["section_means"][key] for r in runs_data if r["summary"]["section_means"][key] is not None]
        section_bests = [r["summary"]["section_best_match_means"][key] for r in runs_data if r["summary"]["section_best_match_means"][key] is not None]
        avg_section_means[key] = round(sum(section_means) / len(section_means), 4) if section_means else 0.0
        avg_section_bests[key] = round(sum(section_bests) / len(section_bests), 4) if section_bests else 0.0

    if len(runs_data) > 1:
        print(f"\n{'='*60}")
        print(f"  OVERALL AVERAGE SUMMARY ({len(runs_data)} runs)")
        print(f"{'='*60}")
        print(f"  Average overall score (mean):       {avg_overall_mean:.4f} / 5.0")
        print(f"  Average overall score (best match): {avg_overall_best:.4f} / 5.0")
        print(f"{'─'*60}")
        print(f"  {'Section':<16} {'Mean':>8} {'Best':>8}  Bar (mean)")
        print(f"{'─'*60}")
        for key in TAXONOMY_SECTIONS:
            m = avg_section_means[key]
            b = avg_section_bests[key]
            bar = "█" * int((m or 0) * 20) + "░" * (20 - int((m or 0) * 20))
            m_str = f"{m:.4f}"
            b_str = f"{b:.4f}"
            print(f"  {key:<16} {m_str:>8} {b_str:>8}  {bar}")
        print(f"{'='*60}")

    # 4. Save results to evaluation.json
    output = {
        "summary": {
            "total_runs": len(runs_data),
            "overall_score": round(avg_overall_mean, 4),
            "best_match_score": round(avg_overall_best, 4),
            "section_means": {k: round(v, 4) for k, v in avg_section_means.items()},
            "section_best_match_means": {k: round(v, 4) for k, v in avg_section_bests.items()},
        },
        "runs": runs_data
    }

    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVALUATION_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)

    print(f"\n  Full results saved to {EVALUATION_PATH}")


if __name__ == "__main__":
    main()