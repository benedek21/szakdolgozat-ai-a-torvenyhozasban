# Páros statisztika kérdésenként (bootstrap CI, Wilcoxon, előjelpróba, Holm); az evaluate_batch report köre hívja.
# A ismétlések átlaga egy kérdésnek számít; a különbség mindig A − B.

from collections import defaultdict

import numpy as np
from scipy import stats

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261103
ALPHA = 0.05
TYPES = ("ÖSSZES", "multi_section", "single_section", "nem_időbeli", "időbeli")
# az időbeli kérdések a category "temporal"
TEMPORAL_TYPES = {"nem_időbeli": False, "időbeli": True}

RETRIEVAL_METRICS = ("recall@5", "recall@10", "ndcg@10", "recall@ctx", "precision@10")
TRIAD_METRICS = ("context_relevance", "groundedness", "answer_relevance")

# (A, B, szerep)
RETRIEVAL_PAIRS = [
    ("kg/full", "rerank", "fő"),
    ("kg/full", "rerank_matched/kg", "méretkontroll"),  # ugyanakkora kontextusú rerank: az előny forrását mutatja
    ("kg/full", "rerank_budget", "feltáró"),
    ("graphrag", "rerank_matched/graphrag", "feltáró"),
    ("kg/full", "graphrag", "feltáró"),
    ("graphrag", "rerank", "feltáró"),
]
TRIAD_PAIRS = [
    ("kg/full", "rerank_matched/kg", "méretkontroll"),
    ("kg/full", "rerank", "feltáró"),
    ("graphrag", "rerank", "feltáró"),
    ("kg/full", "graphrag", "feltáró"),
    ("kg/full", "kg/no_related", "feltáró"),
]
PRIMARY = {"pair": ("kg/full", "rerank"), "type": "multi_section", "metrics": ("recall@ctx", "ndcg@10")}
PRIMARY_VEGLEGES = {"pair": ("kg/full", "rerank"), "type": "nem_időbeli", "metrics": ("recall@ctx", "ndcg@10")}

def primary_for(question_set):
    """A fő döntési pár és metrikák az adott kérdéskészlethez."""
    return {"vegleges": PRIMARY_VEGLEGES}.get(question_set, PRIMARY)


def record_label(r):
    """A rekord címkéje: ``mód`` vagy ``mód/változat``."""
    return r["mode"] if r.get("variant") is None else f"{r['mode']}/{r['variant']}"

def per_question(records, metric, value_of):
    """Kérdésenkénti érték: ``(címke, kérdés)`` -> az ismétlések átlaga.

    A ``None`` értéket kihagyja; ha minden ismétlés ``None``, a kérdés kimarad. Visszatérés: ``(értékek, típusok)``.
    """
    acc = defaultdict(list)
    types = {}
    for r in records:
        v = value_of(r, metric)
        types[r["question_id"]] = (r["type"], r.get("category") == "temporal")
        if v is not None:
            acc[(record_label(r), r["question_id"])].append(float(v))
    return {k: sum(v) / len(v) for k, v in acc.items()}, types

def bootstrap_ci(diffs, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """Az átlagos különbség 95%-os bootstrap konfidencia-intervalluma, rögzített seeddel."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, dtype=float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)

def paired_test(a, b):
    """Páros összevetés: átlagok, különbség, nyer/veszít/döntetlen, bootstrap CI, Wilcoxon- és előjelpróba."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    ties = len(d) - wins - losses
    out = {"n": len(d), "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()), "wins": wins, "losses": losses, "ties": ties}
    out["ci_low"], out["ci_high"] = bootstrap_ci(d)
    out["wilcoxon_p"] = (float(stats.wilcoxon(d, zero_method="pratt", alternative="two-sided").pvalue) if wins + losses else None)
    out["sign_p"] = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else None
    return out

def holm(pvalues):
    """A Holm–Bonferroni lépcsős korrekcióval igazított p-értékek; a ``None`` (nem értelmezett) érték ``None`` marad."""
    idx = sorted((i for i, p in enumerate(pvalues) if p is not None), key=lambda i: pvalues[i])
    m = len(idx)
    adj = [None] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj

def pair_table(records, pairs, metrics, value_of):
    """A páros statisztika sorai metrikánként, páronként és kérdéstípusonként."""
    rows = []
    for metric in metrics:
        vals, types = per_question(records, metric, value_of)
        labels = {lab for lab, _ in vals}
        for a, b, role in pairs:
            if a not in labels or b not in labels:
                continue
            for qtype in TYPES:
                if qtype in TEMPORAL_TYPES and not any(tmp for _, tmp in types.values()):
                    continue
                qids = sorted(q for q, (t, tmp) in types.items()
                              if (qtype == "ÖSSZES" or t == qtype or TEMPORAL_TYPES.get(qtype) == tmp)
                              and (a, q) in vals and (b, q) in vals)
                if not qids:
                    continue
                res = paired_test([vals[(a, q)] for q in qids], [vals[(b, q)] for q in qids])
                rows.append({"a": a, "b": b, "role": role, "metric": metric, "type": qtype, **res})
    for qtype in TYPES:
        fam = [r for r in rows if r["type"] == qtype]
        for r, p in zip(fam, holm([r["wilcoxon_p"] for r in fam])):
            r["wilcoxon_p_holm_table"] = p
    return rows

def decide(rows, primary=PRIMARY):
    """Az előre rögzített döntési szabály a fő páron: CI és Holm-korrigált Wilcoxon-p metrikánként.

    Visszatérés: a döntés (metrikánkénti ítélet és az összesítő), vagy ``None``, ha a fő pár hiányzik.
    """
    a, b = primary["pair"]
    prim = [next((r for r in rows if (r["a"], r["b"]) == (a, b) and r["type"] == primary["type"] and r["metric"] == m), None) for m in primary["metrics"]]
    if any(r is None for r in prim):
        return None
    for r, p in zip(prim, holm([r["wilcoxon_p"] for r in prim])):
        r["wilcoxon_p_holm_primary"] = p
        if r["ci_low"] > 0 and p is not None and p < ALPHA:
            r["verdict"] = "a tudásgráf jobb"
        elif r["ci_high"] < 0:
            r["verdict"] = "a rerank jobb"
        elif r["ci_low"] <= 0 <= r["ci_high"]:
            r["verdict"] = "nincs kimutatható különbség"
        else:
            r["verdict"] = "CI > 0, de a Wilcoxon (Holm) nem szignifikáns"
    wins = [r["verdict"] == "a tudásgráf jobb" for r in prim]
    overall = (("teljesül mindkét metrikán" if len(prim) == 2 else "teljesül minden metrikán") if all(wins) else
               "részleges: csak " + ", ".join(r["metric"] for r, w in zip(prim, wins) if w) if any(wins) else
               "nem teljesül")
    return {"pair": f"{a} − {b}", "type": primary["type"], "overall": overall,
            "tests": [{k: r[k] for k in ("metric", "n", "mean_diff", "ci_low", "ci_high", "wilcoxon_p",
                                         "wilcoxon_p_holm_primary", "sign_p", "wins", "losses", "ties", "verdict")}
                      for r in prim]}

def fmt(v, d=3):
    """Szám formázása ``d`` tizedesre; ``None`` esetén ``n/a``."""
    return "n/a" if v is None else f"{v:.{d}f}"

def print_table(rows, title):
    """Kiírja a páros statisztika táblázatát; a fő pár sorát ``*`` jelöli."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    header = (f"{'pár (A − B)':<42}{'metrika':<19}{'típus':<16}{'n':<4}{'A':<7}{'B':<7}{'Δ':<8}"
              f"{'95% CI':<18}{'W p':<8}{'W p Holm':<10}{'sign p':<8}{'+/−/=':<9}")
    print(header)
    print("-" * len(header))
    for r in rows:
        mark = " *" if r["role"] == "fő" else ""
        print(f"{r['a'] + ' − ' + r['b'] + mark:<42}{r['metric']:<19}{r['type']:<16}{r['n']:<4}"
              f"{fmt(r['mean_a']):<7}{fmt(r['mean_b']):<7}{r['mean_diff']:+.3f}  "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  {fmt(r['wilcoxon_p']):<8}"
              f"{fmt(r['wilcoxon_p_holm_table']):<10}{fmt(r['sign_p']):<8}"
              f"{r['wins']}/{r['losses']}/{r['ties']}")

def retrieval_value(r, metric):
    """A rekord retrieval-metrikája."""
    return r["retrieval"].get(metric)

def triad_value(r, metric):
    """A rekord triád-pontja."""
    return r.get(metric)

def correct_value(r, metric):
    """A rekord helyesség-értéke (0/1, a válaszminta alapján)."""
    return r.get("correct")

def print_decision(dec):
    """Kiírja a döntési szabály eredményét metrikánként."""
    if not dec:
        print("\nDöntési szabály: a fő pár hiányzik a bemenetből.")
        return
    print(f"\nDöntési szabály ({dec['pair']}, {dec['type']}): {dec['overall']}")
    for t in dec["tests"]:
        print(f"  {t['metric']:<11} Δ={t['mean_diff']:+.3f} CI [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}], "
              f"Wilcoxon p={fmt(t['wilcoxon_p'], 4)} (Holm {fmt(t['wilcoxon_p_holm_primary'], 4)}), "
              f"előjelpróba p={fmt(t['sign_p'], 4)}, +/−/= {t['wins']}/{t['losses']}/{t['ties']} → {t['verdict']}")
