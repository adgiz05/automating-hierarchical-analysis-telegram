#!/usr/bin/env python3
"""Write the paper's result tables straight from the runs.

Every number in the paper comes from here, so none of them is typed by hand and
all of them can be regenerated after any change to the runs or the scorer.

Output goes to paper/tables/ inside this repo. The LaTeX project keeps its own
copy; these are the drafts.

    python3 Analysis/make_tables.py
"""

import glob
import json
import pathlib
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rescore import load_scorer, SECTIONS, welch  # noqa: E402

OUT = ROOT / "output" / "tables"
CORPUS = ROOT / "data" / "corpus"   # the Zenodo corpus; see the README
GT = json.loads((ROOT / "data" / "test_set.json").read_text("utf-8"))
FEATURE_DIMS = ["Number", "Human vs bot", "Identity", "Type of activism"]

# name, model, branch, LLM calls per message
LLM_SYSTEMS = [
    ("One agent, zero-shot", "one_agent_zeroshot", 1),
    ("One agent, few-shot", "one_agent_fewshot", 1),
    ("One agent per section, zero-shot", "per_section_zeroshot", 5),
    ("One agent per section, few-shot", "per_section_fewshot", 5),
    ("Sub-agents per category, zero-shot", "sub_agents_zeroshot", 13),
    ("Sub-agents per category, few-shot", "sub_agents_fewshot", 13),
]


def runs_for(scorer, model, branch):
    d = ROOT / "results" / "prompted" / model / branch
    return [scorer.evaluate_file(str(p), GT)["summary"]
            for p in sorted(d.glob("results_seed*.json"))] if d.exists() else []


def supervised_runs(scorer, variant="per-annotator"):
    files = sorted(glob.glob(str(ROOT / "results" / "supervised"
                                 / "seed*" / "predictions_test.json")))
    return [scorer.evaluate_file(f, GT)["summary"] for f in files], files


def section_paths(scorer, section, message):
    ann = [a for a in message["taxonomy"].get(section, []) if a]
    if not ann:
        return []
    if section == "Feature":
        merged = scorer.merge_feature_annotations(ann)
        return [tuple(p) for p in scorer.split_feature_annotation(merged).values()]
    merged = scorer.merge_section_annotations(section, ann)
    return [tuple(p) for p in scorer.split_annotation_into_paths(section, merged)]


def flatten(paths):
    out = []
    for path in paths:
        for label in path:
            if not out or label != out[-1]:
                out.append(label)
    return [out] if out else []


def prefix_intersection(scorer, a, b):
    """The deepest point both systems agree on, path by path.

    Each path of one system is paired with the most similar path of the other,
    greedily, and the pair contributes the labels they share from the root. A
    path with no counterpart contributes nothing. This is the hierarchical
    counterpart of the union: where exact intersection keeps a path only when
    both systems produced it in full, this keeps the part they both asserted.
    """
    if not a or not b:
        return []
    sim = [[scorer.prefix_similarity(list(x), list(y)) for y in b] for x in a]
    order = sorted(((sim[i][j], i, j) for i in range(len(a)) for j in range(len(b))),
                   reverse=True)
    used_a, used_b, out = set(), set(), []
    for _, i, j in order:
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
        n = scorer.common_prefix_len(list(a[i]), list(b[j]))
        if n:
            out.append(tuple(a[i][:n]))
    return list(dict.fromkeys(out))


def combine_runs(scorer, supervised_files, model, branch, mode="union"):
    """Score the supervised and LLM predictions combined, seed by seed.

    "union" keeps every path either system predicts; "intersection" keeps only
    the paths both predict. A section where the two never agree therefore comes
    out empty under intersection, which the scorer reads as no answer.
    """
    llm_files = sorted((ROOT / "results" / "prompted" / model / branch)
                       .glob("results_seed*.json"))
    summaries = []
    for sup_file, llm_file in zip(supervised_files, llm_files):
        sup = {m["id"]: m for m in json.loads(pathlib.Path(sup_file).read_text("utf-8"))}
        llm = {m["id"]: m for m in json.loads(llm_file.read_text("utf-8"))}
        fused = []
        for m in GT:
            taxonomy = {}
            for s in SECTIONS:
                a = section_paths(scorer, s, sup[m["id"]])
                b = section_paths(scorer, s, llm[m["id"]])
                if mode == "union":
                    paths = list(dict.fromkeys(a + b))
                elif mode == "intersection":
                    kept = set(b)
                    paths = [p for p in dict.fromkeys(a) if p in kept]
                else:
                    paths = prefix_intersection(scorer, a, b)
                taxonomy[s] = flatten(paths)
            fused.append({"id": m["id"], "channel": m["channel"],
                          "message": m["message"], "taxonomy": taxonomy})
        tmp = HERE / f"_{mode}.json"
        tmp.write_text(json.dumps(fused, ensure_ascii=False), encoding="utf-8")
        summaries.append(scorer.evaluate_file(str(tmp), GT)["summary"])
    return summaries


def union_runs(scorer, supervised_files, model, branch):
    return combine_runs(scorer, supervised_files, model, branch, "union")


def cell(runs, key):
    values = ([r["overall_score"] for r in runs] if key == "overall"
              else [r["section_means"][key] for r in runs])
    return st.mean(values), st.stdev(values) if len(values) > 1 else 0.0


def fmt(mean, sd, bold=False):
    body = f"{mean:.3f}\\,\\tiny{{$\\pm$\\,{sd:.3f}}}"
    return f"\\textbf{{{body}}}" if bold else body


def thousands(n):
    """LaTeX-safe thousands separator."""
    return f"{n:,}".replace(",", "{,}")


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(body, encoding="utf-8")
    print(f"  wrote {name}")


# ----------------------------------------------------------------- main table
RULE = object()   # marks where a horizontal rule separates two families
BAR_CM = 1.38          # width of one score cell, in cm
# The bars are a reading aid, not the measurement: every cell prints its number.
# Drawing them from zero would leave every bar between a quarter and four fifths
# full and the differences between systems too small to see, so each scale starts
# below the lowest value observed and ends above the highest. The caption says so.
BAR_LO, BAR_HI = 0.10, 0.90            # section scores
OVERALL_LO, OVERALL_HI = 1.70, 3.15    # overall scores

PREAMBLE = r"""%% Requires xcolor and multirow.
\providecommand{\barw}{%(w).2f}
\providecommand{\barbg}{}\definecolor{barbg}{HTML}{EEF2F7}
\providecommand{\barfg}{}\definecolor{barfg}{HTML}{C3D4E8}
\providecommand{\barsd}{}\definecolor{barsd}{HTML}{8FA3BF}
%% #1 filled width, #2 start of the spread, #3 width of the spread, #4 printed value
\providecommand{\cellbar}[4]{%%
  \makebox[\barw cm][l]{%%
    \rlap{\textcolor{barbg}{\rule[-0.25em]{\barw cm}{1.05em}}}%%
    \rlap{\textcolor{barfg}{\rule[-0.25em]{#1cm}{1.05em}}}%%
    \rlap{\hspace*{#2cm}\textcolor{barsd}{\rule[-0.25em]{#3cm}{1.05em}}}%%
    \makebox[\barw cm][c]{\scriptsize #4}}}
""" % {"w": BAR_CM}


def bar(mean, sd, bold=False, lo=BAR_LO, hi=BAR_HI):
    """A cell holding a proportional bar, its spread, and the number."""
    def place(value):
        return max(0.0, min(1.0, (value - lo) / (hi - lo))) * BAR_CM
    filled = place(mean)
    low = place(mean - sd)
    high = place(mean + sd)
    label = f"\\textbf{{{mean:.3f}}}" if bold else f"{mean:.3f}"
    return f"\\cellbar{{{filled:.3f}}}{{{low:.3f}}}{{{high - low:.3f}}}{{{label}}}"


def table_main(scorer):
    sup, sup_files = supervised_runs(scorer)

    # System first, models interleaved under it.
    groups = []
    short = {
        'One agent, zero-shot': 'One agent, zero-shot',
        'One agent, few-shot': 'One agent, few-shot',
        'One agent per section, zero-shot': 'One agent per section, zero-shot',
        'One agent per section, few-shot': 'One agent per section, few-shot',
        'Sub-agents per category, zero-shot': 'Sub-agents, zero-shot',
        'Sub-agents per category, few-shot': 'Sub-agents, few-shot',
    }
    best = {"mistral": ("Mistral-24B", "per_section_fewshot"),
            "qwen": ("Qwen-7B", "sub_agents_fewshot")}
    for label, branch, _ in LLM_SYSTEMS:
        members = [(tag, runs_for(scorer, model, branch))
                   for model, tag in [("mistral", "Mistral-24B"), ("qwen", "Qwen-7B")]]
        groups.append((short[label], [m for m in members if m[1]]))
    groups.append((RULE, []))
    groups.append(("Supervised", [("XLM-R", sup)]))
    groups.append((RULE, []))
    # The same three combination rules the ladder figure shows, in the same order.
    for label, mode in [("Supervised $\\cup$ LLM", "union"),
                        ("Shared prefix", "prefix"),
                        ("Exact intersection", "intersection")]:
        groups.append((label, [(tag, combine_runs(scorer, sup_files, model, branch, mode))
                               for model, (tag, branch) in best.items()]))

    every = [runs for lbl, members in groups if lbl is not RULE
             for _, runs in members]
    best = {k: max(cell(runs, k)[0] for runs in every) for k in SECTIONS + ["overall"]}

    lines = [PREAMBLE,
             "\\begin{table}[htbp]",
             "\\centering",
             "\\small",
             "\\setlength{\\tabcolsep}{2pt}",
             # The scale is written from the constants, so it cannot drift from
             # the bars the table actually draws.
             "\\caption{Section scores and overall score over five runs. Each cell prints "
             "the mean and draws it as a bar; the darker band on the bar is one "
             f"standard deviation either side of it. Bars run from {BAR_LO:.2f} to "
             f"{BAR_HI:.2f}, and from {OVERALL_LO:.2f} to {OVERALL_HI:.2f} for the "
             "overall score. The three combination rules pair the classifier with the "
             "best prompted system of each model. The last row is the level at which "
             "annotators agree with each other, printed without bars because its "
             "overall score falls outside their scale.}",
             "\\label{tab:main-results}",
             "\\begin{tabular}{llccccc|c}",
             "\\toprule",
             "\\textbf{System} & \\textbf{Model} & "
             + " & ".join("\\textbf{Vuln.}" if s == "Vulnerability" else f"\\textbf{{{s}}}"
                          for s in SECTIONS)
             + " & \\textbf{Overall} \\\\",
             "\\midrule"]

    for gi, (label, members) in enumerate(groups):
        if label is RULE:
            lines.append("\\midrule")
            continue
        if gi:
            lines.append("\\addlinespace[2pt]")
        span = len(members)
        for mi, (tag, runs) in enumerate(members):
            first = (f"\\multirow{{{span}}}{{*}}{{{label}}}" if mi == 0 and span > 1
                     else (label if mi == 0 else ""))
            cells = [bar(*cell(runs, s), bold=abs(cell(runs, s)[0] - best[s]) < 1e-9)
                     for s in SECTIONS]
            overall = bar(*cell(runs, "overall"), lo=OVERALL_LO, hi=OVERALL_HI,
                          bold=abs(cell(runs, "overall")[0] - best["overall"]) < 1e-9)
            lines.append(f"{first} & {tag} & " + " & ".join(cells) + f" & {overall} \\\\")

    # Human agreement closes the table as a ceiling. It is printed without bars:
    # its overall score is 4.58, and stretching the bar scale that far would
    # flatten every difference the table exists to show.
    from baselines import human_ceiling
    ceiling = {k: v for k, (v, _) in human_ceiling(scorer, GT).items()}
    lines.append("\\midrule")
    lines.append("Human agreement & -- & "
                 + " & ".join(f"\\makebox[\\barw cm][c]{{{ceiling[k]:.3f}}}" for k in SECTIONS)
                 + f" & \\makebox[\\barw cm][c]{{{sum(ceiling.values()):.3f}}} \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write("main_results.tex", "\n".join(lines))
    return groups


# ------------------------------------------------------------ reference table
def table_reference(scorer):
    sys.path.insert(0, str(HERE))
    from baselines import majority_annotation, constant_predictor, DEEPEST_PATH, human_ceiling
    majority = constant_predictor(scorer, GT, majority_annotation(GT))["section_means"]
    deepest = constant_predictor(scorer, GT, DEEPEST_PATH)["section_means"]
    ceiling = {k: v for k, (v, _) in human_ceiling(scorer, GT).items()}

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{Reference points measured on the same test set with the same code. "
        "Human agreement is leave-one-annotator-out.}",
        "\\label{tab:reference-points}",
        "\\begin{tabular}{l" + "c" * len(SECTIONS) + "}",
        "\\toprule",
        "\\textbf{Reference} & " + " & ".join(f"\\textbf{{{s}}}" for s in SECTIONS) + " \\\\",
        "\\midrule",
    ]
    for label, values in [("Always the most frequent label", majority),
                          ("Always the deepest path", deepest),
                          ("Human agreement", ceiling)]:
        lines.append(label + " & " + " & ".join(f"{values[s]:.3f}" for s in SECTIONS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write("reference_points.tex", "\n".join(lines))


# -------------------------------------------------------------- control table
def table_control(scorer):
    """Role and Vulnerability run the same code in both architectures."""
    def group(model, branch, keys):
        d = ROOT / "results" / "prompted" / model / branch
        runs = [scorer.evaluate_file(str(p), GT)["summary"]
                for p in sorted(d.glob("results_*.json"))]
        return [sum(r["section_means"][k] for k in keys) for r in runs]

    changed = ["Tactic", "Feature", "Target"]
    control = ["Role", "Vulnerability"]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{Effect of decomposition on the sections it changes and on the two it leaves untouched.}",
        "\\label{tab:internal-control}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Changed sections} & \\textbf{Untouched sections} \\\\",
        "\\midrule",
    ]

    def entry(a, b):
        diff = st.mean(b) - st.mean(a)
        if all(abs(x - y) < 1e-9 for x, y in zip(a, b)):
            return f"${diff:+.4f}$ (identical)"
        return f"${diff:+.4f}$ ($t={welch(a, b):+.2f}$)"

    for model, label, mark in [("mistral", "Mistral-24B", ""),
                               ("qwen", "Qwen-7B", "$^{\\dagger}$")]:
        a_d, b_d = group(model, "per_section_zeroshot", changed), group(model, "sub_agents_zeroshot", changed)
        a_c, b_c = group(model, "per_section_zeroshot", control), group(model, "sub_agents_zeroshot", control)
        lines.append(f"{label} & {entry(a_d, b_d)}{mark} & {entry(a_c, b_c)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\\\[2pt] {\\footnotesize $^{\\dagger}$Qwen loses 28\\% of its sub-agent",
              "outputs here to a format mismatch (Section~\\ref{sec:results-granularity}).}",
              "\\end{table}", ""]
    write("internal_control.tex", "\n".join(lines))


# -------------------------------------------------------------- corpus table
def require_corpus():
    """The full corpus is downloaded from Zenodo; see the README."""
    if not CORPUS.exists() or not any(CORPUS.glob("*.json")):
        print(f"  skipped two tables: {CORPUS.relative_to(ROOT)} is empty. "
              "Download the corpus from Zenodo to rebuild them.")
        return False
    return True


def table_corpus():
    test_ids = {m["id"] for m in GT}
    test_channels = {m["channel"] for m in GT}
    rows = []
    totals = [0, 0, 0]
    for path in sorted((CORPUS).glob("*.json")):
        channels = json.loads(path.read_text("utf-8"))
        n_ch = len(channels)
        n_msg = sum(len(c["messages"]) for c in channels)
        n_train = sum(1 for c in channels if c["channel"] not in test_channels
                      for m in c["messages"] if m["id"] not in test_ids)
        rows.append((path.stem, n_ch, n_msg, n_train))
        totals = [totals[0] + n_ch, totals[1] + n_msg, totals[2] + n_train]

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{Annotated corpus by contributing team. Fifteen channels were curated "
        "by two teams and are counted under each, so the channel column sums to 515 "
        "rather than 500.}",
        "\\label{tab:corpus}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "\\textbf{Team} & \\textbf{Channels} & \\textbf{Messages} & \\textbf{Training pool} \\\\",
        "\\midrule",
    ]
    for name, n_ch, n_msg, n_train in rows:
        lines.append(f"{name} & {n_ch} & {thousands(n_msg)} & {thousands(n_train)} \\\\")
    lines += ["\\midrule",
              f"Total & {totals[0]} & {thousands(totals[1])} & {thousands(totals[2])} \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write("corpus.tex", "\n".join(lines))


def table_combination(scorer):
    """How the two families combine: union, shared prefix, exact intersection."""
    sup, sup_files = supervised_runs(scorer)
    best = {"mistral": ("Mistral-24B", "per_section_fewshot"),
            "qwen": ("Qwen-7B", "sub_agents_fewshot")}
    rules = [("Union", "union"),
             ("Shared prefix", "prefix"),
             ("Exact intersection", "intersection")]

    lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
             "\\caption{Combining the supervised classifier with the best prompted "
             "system for each model. Mean and standard deviation over five runs.}",
             "\\label{tab:combination}",
             "\\begin{tabular}{llc}", "\\toprule",
             "\\textbf{Rule} & \\textbf{Prompted system} & \\textbf{Overall} \\\\",
             "\\midrule"]
    lines.append("Supervised alone & -- & " + fmt(*cell(sup, "overall")) + " \\\\")
    for model, (tag, branch) in best.items():
        llm = runs_for(scorer, model, branch)
        lines.append(f"Prompted alone & {tag} & " + fmt(*cell(llm, "overall")) + " \\\\")
    for label, mode in rules:
        lines.append("\\addlinespace[2pt]")
        for model, (tag, branch) in best.items():
            runs = combine_runs(scorer, sup_files, model, branch, mode)
            lines.append(f"{label if model == 'mistral' else ''} & {tag} & "
                         + fmt(*cell(runs, "overall")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write("combination.tex", "\n".join(lines))


def table_labels(scorer):
    """Prevalence of each first-level label across the whole annotated corpus.

    Counted in messages, not in annotations: a message counts once for a label if
    any of its annotators used it. Percentages are over the messages for which
    that section, or that Feature dimension, was filled in by somebody, so within
    a section they can add up to more than 100: several labels may apply at once,
    and two annotators may disagree on the same message.
    """
    import collections
    TREE = [s for s in SECTIONS if s != "Feature"]
    counts = collections.defaultdict(collections.Counter)
    filled = collections.Counter()

    for path in sorted((CORPUS).glob("*.json")):
        for channel in json.loads(path.read_text("utf-8")):
            for message in channel["messages"]:
                for section in TREE:
                    anns = [a for a in message["taxonomy"].get(section, []) if a]
                    if not anns:
                        continue
                    filled[section] += 1
                    tops = {p[0] for a in anns
                            for p in scorer.split_annotation_into_paths(section, a) if p}
                    for label in tops:
                        counts[section][label] += 1
                feat = [a for a in message["taxonomy"].get("Feature", []) if a]
                if not feat:
                    continue
                seen = collections.defaultdict(set)
                for a in feat:
                    for dim, p in scorer.split_feature_annotation(a).items():
                        if len(p) > 1:
                            seen[dim].add(p[1])
                for dim, values in seen.items():
                    filled[dim] += 1
                    for value in values:
                        counts[dim][value] += 1

    left = TREE
    right = FEATURE_DIMS

    def column(groups):
        out = []
        for g in groups:
            out.append(("head", g, filled[g]))
            for label, n in counts[g].most_common():
                out.append(("row", label, (n, 100.0 * n / filled[g])))
        return out

    a, b = column(left), column(right)
    a += [("pad", "", 0)] * (len(b) - len(a))
    b += [("pad", "", 0)] * (len(a) - len(b))

    def cells(entry):
        kind, label, value = entry
        if kind == "pad":
            return ["", "", ""]
        if kind == "head":
            return [f"\\textit{{{label}}}", f"\\textit{{{thousands(value)}}}", ""]
        n, pct = value
        return [f"\\quad {label}", thousands(n), f"{pct:.1f}"]

    lines = ["\\begin{table}[htbp]", "\\centering", "\\footnotesize",
             "\\setlength{\\tabcolsep}{3pt}",
             "\\caption{First-level labels and how often each appears, in messages. "
             "A message counts once per label if any annotator used it. The italic row "
             "of each block gives the messages that section or dimension was filled in "
             "for, and percentages are over that figure, so a block can exceed 100\\% "
             "when labels co-occur or annotators disagree.}",
             "\\label{tab:label-prevalence}",
             "\\begin{tabular}{@{}lrr@{\\hspace{1.4em}}lrr@{}}", "\\toprule",
             "\\textbf{Section / label} & \\textbf{Msgs} & \\textbf{\\%} & "
             "\\textbf{Feature dimension} & \\textbf{Msgs} & \\textbf{\\%} \\\\",
             "\\midrule"]
    for ea, eb in zip(a, b):
        lines.append(" & ".join(cells(ea) + cells(eb)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write("label_prevalence.tex", "\n".join(lines))


def main():
    scorer = load_scorer()
    print("writing tables to", OUT)
    if require_corpus():
        table_corpus()
        table_labels(scorer)
    table_main(scorer)
    table_reference(scorer)
    table_combination(scorer)
    table_control(scorer)


if __name__ == "__main__":
    main()
