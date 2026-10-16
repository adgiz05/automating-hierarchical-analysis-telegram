#!/usr/bin/env python3
"""Welch's t, two-sided p, and Holm correction for every comparison in the paper.

No scipy on this machine, so the Student-t tail is computed from the regularised
incomplete beta function with a continued fraction (Lentz's method).
"""
import json, math, pathlib, statistics as st, sys
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rescore import load_scorer, SECTIONS
from make_tables import runs_for, supervised_runs, combine_runs

ALPHA = 0.05


def _betacf(a, b, x, itmax=300, eps=3e-16, fpmin=1e-300):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < fpmin: d = fpmin
    d = 1.0 / d; h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin: d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin: c = fpmin
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin: d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin: c = fpmin
        d = 1.0 / d; delta = d * c; h *= delta
        if abs(delta - 1.0) < eps: break
    return h


def betainc(a, b, x):
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta + b * math.log1p(-x) + a * math.log(x)) * _betacf(b, a, 1.0 - x) / b


def welch(a, b):
    """t and Welch-Satterthwaite df for mean(b) - mean(a)."""
    va, vb, na, nb = st.variance(a), st.variance(b), len(a), len(b)
    se2 = va / na + vb / nb
    if se2 == 0:
        return float("inf"), float(na + nb - 2)
    t = (st.mean(b) - st.mean(a)) / math.sqrt(se2)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return t, df


def pvalue(a, b):
    t, df = welch(a, b)
    if math.isinf(t):
        return t, df, 0.0
    return t, df, betainc(df / 2.0, 0.5, df / (df + t * t))


def holm(tests):
    """tests: list of (name, t, df, p). Returns them with Holm-adjusted p."""
    ordered = sorted(tests, key=lambda r: r[3])
    m = len(ordered)
    out, running = [], 0.0
    for i, (name, t, df, p) in enumerate(ordered):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out.append((name, t, df, p, adj))
    return out


def report(title, tests):
    print(f"\n=== {title} ({len(tests)} comparisons, Holm within family, alpha={ALPHA}) ===")
    print(f"{'comparison':<44}{'delta':>9}{'t':>9}{'df':>7}{'p':>11}{'p_holm':>11}  ")
    for name, t, df, p, adj in holm(tests):
        mark = "*" if adj < ALPHA else " "
        print(f"{name:<44}{DELTA[name]:>+9.3f}{t:>9.2f}{df:>7.2f}{p:>11.2e}{adj:>11.2e} {mark}")


DELTA = {}


def add(tests, name, a, b):
    t, df, p = pvalue(a, b)
    DELTA[name] = st.mean(b) - st.mean(a)
    tests.append((name, t, df, p))


def main():
    sc = load_scorer()
    GT = json.loads((ROOT / "data" / "test_set.json").read_text("utf-8"))
    sup, supf = supervised_runs(sc)
    ov = lambda r: [x["overall_score"] for x in r]
    sec = lambda r, k: [x["section_means"][k] for x in r]
    BEST = {"mistral": "per_section_fewshot", "qwen": "sub_agents_fewshot"}
    G = [("one agent", "one_agent_zeroshot", "one_agent_fewshot"),
         ("one per section", "per_section_zeroshot", "per_section_fewshot"),
         ("sub-agents", "sub_agents_zeroshot", "sub_agents_fewshot")]

    t1 = []
    for m in ("mistral", "qwen"):
        for n, z, f in G:
            add(t1, f"{m}, {n}: zero-shot -> few-shot",
                ov(runs_for(sc, m, z)), ov(runs_for(sc, m, f)))
    report("Examples in the prompt", t1)

    t2 = []
    for m in ("mistral", "qwen"):
        for reg, (b1, b5, b13) in (("zero-shot", ("one_agent_zeroshot", "per_section_zeroshot", "sub_agents_zeroshot")),
                                   ("few-shot", ("one_agent_fewshot", "per_section_fewshot",
                                                 "sub_agents_fewshot"))):
            add(t2, f"{m}, {reg}: 1 -> 5 agents",
                ov(runs_for(sc, m, b1)), ov(runs_for(sc, m, b5)))
            add(t2, f"{m}, {reg}: 5 -> 13 agents",
                ov(runs_for(sc, m, b5)), ov(runs_for(sc, m, b13)))
    report("Granularity", t2)

    t3 = []
    llm = runs_for(sc, "mistral", BEST["mistral"])
    add(t3, "overall: best LLM -> supervised", ov(llm), ov(sup))
    for k in SECTIONS:
        add(t3, f"{k}: best LLM -> supervised", sec(llm, k), sec(sup, k))
    report("Supervised against the best prompted system", t3)

    t4 = []
    for m in ("mistral", "qwen"):
        u = combine_runs(sc, supf, m, BEST[m], "union")
        add(t4, f"{m}: supervised -> union", ov(sup), ov(u))
        add(t4, f"{m}: prompted -> union", ov(runs_for(sc, m, BEST[m])), ov(u))
    report("The union against its two parts", t4)


if __name__ == "__main__":
    main()
