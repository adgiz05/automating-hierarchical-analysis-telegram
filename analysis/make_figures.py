#!/usr/bin/env python3
"""Draw the paper's figures from the runs, into paper/figures/.

Two figures earn their place. The main table already carries every number, so a
figure is only worth a page if it shows a shape the table cannot: how score
moves with cost, and how the two families of system split across sections.

    python3 Analysis/make_figures.py
"""

import glob
import json
import pathlib
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rescore import load_scorer, SECTIONS  # noqa: E402
from make_tables import (GT, runs_for, supervised_runs, union_runs,
                         combine_runs, LLM_SYSTEMS)  # noqa: E402

OUT = ROOT / "output" / "figures"

# Two palettes, both checked with the dataviz validator (lightness band, chroma,
# colour-vision separation, contrast). They are kept apart on purpose: one names
# the model that produced a number, the other names a family of system, and the
# same hue never means both things.
MODEL = {"Mistral-24B": "#3B52A0", "Qwen-7B": "#B33A5B", "Supervised": "#6E7F2E"}
FAMILY = {"llm": "#6B4FA0", "supervised": "#0E8F80", "union": "#CC8A18"}
INK, MUTED, GRID, BAND = "#1A1A1A", "#5A5A5A", "#D9D9D9", "#EBEAE6"

# Computer Modern Roman, the face LaTeX sets the paper in. Latin Modern is its
# extension and neither it nor a LaTeX install is on this machine, but matplotlib
# ships cmr10 itself, and at label sizes the two are the same drawing. cmr10 has
# no U+2212, so the ASCII hyphen is used for negative numbers.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "svg.fonttype": "none",   # keep text as text in the SVG
})


def mean_sd(runs, key):
    values = ([r["overall_score"] for r in runs] if key == "overall"
              else [r["section_means"][key] for r in runs])
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def figure_ladder(scorer):
    """Overall score for each system, grouped by family of approach."""
    sup, sup_files = supervised_runs(scorer)
    best = {"Mistral-24B": "per_section_fewshot", "Qwen-7B": "sub_agents_fewshot"}
    calls = {"Mistral-24B": 5, "Qwen-7B": 13}

    # The row label carries only what varies inside a group; the group name moves
    # to the bracket, so "One agent" is written once instead of twice.
    group_of = {
        "One agent, zero-shot": ("One agent", "One agent, zero-shot"),
        "One agent, few-shot": ("One agent", "One agent, few-shot"),
        "One agent per section, zero-shot": ("Per section", "One agent per section, zero-shot"),
        "One agent per section, few-shot": ("Per section", "One agent per section, few-shot"),
        "Sub-agents per category, zero-shot": ("Sub-agents", "Sub-agents, zero-shot"),
        "Sub-agents per category, few-shot": ("Sub-agents", "Sub-agents, few-shot"),
    }

    rows = []
    for label, branch, n in LLM_SYSTEMS:
        group, short = group_of[label]
        rows.append((short, str(n), {
            "Mistral-24B": runs_for(scorer, "mistral", branch),
            "Qwen-7B": runs_for(scorer, "qwen", branch)}, group, "Prompted"))
    rows.append(("Supervised (XLM-R)", "0", {"Supervised": sup}, "Trained", "Supervised"))
    for label, mode in [("Union", "union"), ("Shared prefix", "prefix"),
                        ("Exact intersection", "intersection")]:
        rows.append((label, "/".join(str(calls[t]) for t in best),
                     {tag: combine_runs(scorer, sup_files,
                                        "mistral" if tag.startswith("Mistral") else "qwen",
                                        branch, mode)
                      for tag, branch in best.items()},
                     "Combination", "Combined"))

    offset = {"Mistral-24B": 0.17, "Qwen-7B": -0.17, "Supervised": 0.0}
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    drawn = list(reversed(rows))

    def blocks(index):
        """Contiguous runs of rows sharing the value at `index`."""
        out, start = [], 0
        for y in range(1, len(drawn) + 1):
            if y == len(drawn) or drawn[y][index] != drawn[start][index]:
                out.append((start, y - 1, drawn[start][index]))
                start = y
        return out

    def bracket(x, label_x, groups, size):
        for lo, hi, name in groups:
            ax.plot([x, x], [lo - 0.34, hi + 0.34], color=MUTED, linewidth=0.8,
                    transform=ax.get_yaxis_transform(), clip_on=False, zorder=4)
            ax.text(label_x, (lo + hi) / 2.0, name, transform=ax.get_yaxis_transform(),
                    fontsize=size, color=MUTED, ha="center", va="center", rotation=90)

    # Alternating neutral bands mark the sub-family (one agent, one per section,
    # sub-agents, and so on) while the bracket names the family. They are
    # scaffolding,
    # so they stay achromatic and well below the marks in weight; the hues in the
    # figure mean "which model", and nothing else is allowed to carry a hue.
    for k, (lo, hi, _) in enumerate(blocks(3)):
        if k % 2 == 0:
            ax.axhspan(lo - 0.5, hi + 0.5, color=BAND, zorder=0)

    seen = []
    for y, (_, _, by_model, _, _) in enumerate(drawn):
        for name, runs in by_model.items():
            if not runs:
                continue
            mean, sd = mean_sd(runs, "overall")
            ax.errorbar(mean, y + offset[name], xerr=sd, fmt="o", color=MODEL[name],
                        markersize=4.5, elinewidth=1.1, capsize=2.2, zorder=3,
                        label=name if name not in seen else None)
            seen.append(name)

    ax.set_yticks(range(len(drawn)))
    ax.set_yticklabels([r[0] for r in drawn])
    ax.set_ylim(-0.5, len(drawn) - 0.5)
    ax.set_xlabel("Overall score (sum of five section scores)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=1)
    ax.set_axisbelow(False)

    ax.text(1.04, 1.01, "calls", transform=ax.transAxes, fontsize=7,
            color=MUTED, ha="center", va="bottom")
    for y, (_, n, _, _, _) in enumerate(drawn):
        ax.text(1.04, y, n, transform=ax.get_yaxis_transform(), fontsize=7.5,
                color=INK, ha="center", va="center")

    bracket(1.115, 1.145, blocks(4), 7.4)     # which family the rows belong to

    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.17),
              ncol=3, fontsize=7.5)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "ladder.pdf", bbox_inches="tight")
    fig.savefig(OUT / "ladder.png", bbox_inches="tight")   # preview only
    plt.close(fig)
    print("  wrote ladder.pdf")


def figure_sections(scorer):
    """Section by section, the supervised model against one LLM configuration."""
    sys.path.insert(0, str(HERE))
    from baselines import human_ceiling

    sup, sup_files = supervised_runs(scorer)
    llm = runs_for(scorer, "mistral", "per_section_fewshot")
    union = union_runs(scorer, sup_files, "mistral", "per_section_fewshot")
    ceiling = {k: v for k, (v, _) in human_ceiling(scorer, GT).items()}

    # Named for the configuration it is, not "best LLM": this one has the highest
    # overall score, but four of the five sections have a better LLM elsewhere, and
    # it is the configuration the union actually merges.
    series = [("One agent per section, few-shot (Mistral)", llm, FAMILY["llm"]),
              ("Supervised (XLM-R)", sup, FAMILY["supervised"]),
              (r"Supervised $\cup$ LLM (Mistral)", union, FAMILY["union"])]
    width, x = 0.26, range(len(SECTIONS))
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for k, (label, runs, colour) in enumerate(series):
        means = [mean_sd(runs, s)[0] for s in SECTIONS]
        sds = [mean_sd(runs, s)[1] for s in SECTIONS]
        ax.bar([i + (k - 1) * width for i in x], means, width * 0.92, label=label,
               color=colour, yerr=sds, error_kw={"elinewidth": 0.9, "ecolor": MUTED,
                                                 "capsize": 1.8})
    for i, s in enumerate(SECTIONS):
        ax.plot([i - 1.6 * width, i + 1.6 * width], [ceiling[s]] * 2,
                color=MUTED, linewidth=1.1, linestyle=(0, (1, 1.6)),
                label="Human agreement" if i == 0 else None)

    ax.set_xticks(list(x))
    ax.set_xticklabels(SECTIONS)
    ax.set_ylabel("Section score")
    ax.set_ylim(0, 1.02)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, fontsize=7.2, loc="upper center",
              bbox_to_anchor=(0.5, 1.20))
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "sections.pdf", bbox_inches="tight")
    fig.savefig(OUT / "sections.png", bbox_inches="tight")   # preview only
    plt.close(fig)
    print("  wrote sections.pdf")


def figure_comparison(scorer):
    """Paired differences: what examples do, and what more agents do.

    Every bar is one factor changed on one model. The difference is taken seed by
    seed, so the five runs are paired rather than pooled, and the error bar is the
    standard deviation of those five differences. Stars report Welch's t on the
    same pair of systems, Holm-corrected inside the panel's own family.
    """
    from significance import pvalue, holm

    BR = {("zero", 1): "one_agent_zeroshot", ("zero", 5): "per_section_zeroshot", ("zero", 13): "sub_agents_zeroshot",
          ("few", 1): "one_agent_fewshot", ("few", 5): "per_section_fewshot",
          ("few", 13): "sub_agents_fewshot"}
    MODELS = [("mistral", "Mistral-24B"), ("qwen", "Qwen-7B")]

    cache = {}

    def ov(model, regime, n):
        key = (model, regime, n)
        if key not in cache:
            cache[key] = [r["overall_score"] for r in runs_for(scorer, model, BR[(regime, n)])]
        return cache[key]

    def diff(model, hi, lo):
        """Seed-by-seed difference, plus the Welch test on the same two systems."""
        a, b = ov(model, *lo), ov(model, *hi)
        paired = [y - x for x, y in zip(a, b)]
        t, df, p = pvalue(a, b)
        return st.mean(paired), st.stdev(paired), t, df, p

    # Panel (a): examples, at each level of granularity.    Panel (b): granularity,
    # measured against a single call, in each prompting regime.
    bars_a = [(f"{n}", tag, model, ("few", n), ("zero", n))
              for n in (1, 5, 13) for model, tag in MODELS]
    bars_b = [(f"{regime}|{n}", tag, model, (regime, n), (regime, 1))
              for regime in ("zero", "few") for n in (5, 13) for model, tag in MODELS]

    def measure(bars):
        rows = []
        for key, tag, model, hi, lo in bars:
            m, sd, t, df, p = diff(model, hi, lo)
            rows.append({"key": key, "tag": tag, "model": model,
                         "mean": m, "sd": sd, "t": t, "df": df, "p": p})
        adj = {name: a for name, _, _, _, a in
               holm([(f"{r['key']}|{r['tag']}", r["t"], r["df"], r["p"]) for r in rows])}
        for r in rows:
            r["holm"] = adj[f"{r['key']}|{r['tag']}"]
        return rows

    rows_a, rows_b = measure(bars_a), measure(bars_b)

    def stars(q):
        return "***" if q < 1e-3 else "**" if q < 1e-2 else "*" if q < 0.05 else "n.s."

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    width = 0.34

    def draw(ax, rows, groups, ticks, title, letter):
        pos = {g: i for i, g in enumerate(groups)}
        for k, (_, tag) in enumerate(MODELS):
            sel = [r for r in rows if r["tag"] == tag]
            xs = [pos[r["key"]] + (k - 0.5) * width for r in sel]
            ax.bar(xs, [r["mean"] for r in sel], width * 0.92, color=MODEL[tag],
                   yerr=[r["sd"] for r in sel], label=tag,
                   error_kw={"elinewidth": 0.9, "ecolor": MUTED, "capsize": 1.8})
            for x, r in zip(xs, sel):
                up = r["mean"] >= 0
                y = r["mean"] + (r["sd"] + 0.012 if up else -r["sd"] - 0.012)
                ax.text(x, y, stars(r["holm"]), fontsize=6.4, color=MUTED,
                        ha="center", va="bottom" if up else "top")
        ax.axhline(0, color=INK, linewidth=0.9, zorder=3)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(ticks)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(f"({letter}) {title}", fontsize=8, pad=6)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    draw(axes[0], rows_a, ["1", "5", "13"],
         ["One agent\n1 call", "Per section\n5 calls", "Sub-agents\n13 calls"],
         "Few-shot $-$ zero-shot", "a")
    draw(axes[1], rows_b, ["zero|5", "zero|13", "few|5", "few|13"],
         ["Per section\n5 calls", "Sub-agents\n13 calls"] * 2,
         "More agents $-$ one agent (1 call)", "b")

    for ax in axes:
        ax.set_ylabel("Score difference (overall)")

    axes[0].set_ylim(0, 0.78)
    axes[1].set_ylim(-0.52, 0.17)

    # Panel (b) carries two factors on one axis, so the regime is named under it.
    for lo, hi, name in ((0, 1, "zero-shot"), (2, 3, "few-shot")):
        axes[1].text((lo + hi) / 2.0, -0.28, name, transform=
                     axes[1].get_xaxis_transform(), fontsize=7.4, color=INK,
                     ha="center", va="top")
        axes[1].plot([lo - 0.42, hi + 0.42], [-0.235] * 2, transform=
                     axes[1].get_xaxis_transform(), color=MUTED, linewidth=0.7,
                     clip_on=False)

    bad = next(r for r in rows_b if r["key"] == "zero|13" and r["model"] == "qwen")
    axes[1].annotate("format failure (Sec. 6.1)",
                     xy=(1 + 0.5 * width, bad["mean"] - bad["sd"]),
                     xytext=(1.42, -0.30), fontsize=6.2, color=MUTED, style="italic",
                     ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, fontsize=7.5,
               loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"comparison_models_architectures.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("  wrote comparison_models_architectures.pdf / .svg")
    return rows_a, rows_b


def main():
    scorer = load_scorer()
    print("writing figures to", OUT)
    figure_ladder(scorer)
    figure_sections(scorer)
    figure_comparison(scorer)


if __name__ == "__main__":
    main()
