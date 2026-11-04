# Páros statisztika kérdésenként (SEED_P0_MERETKONTROLL.md 2.4, előregisztráció: munkanaplo.md 2026-11-03 késő este).
# A ismétlések átlaga egy kérdésnek számít; a különbség mindig A − B.
#
#  docker compose run --rm embedder python /app/paired_stats.py --self-test
#  docker compose run --rm embedder python /app/paired_stats.py --retrieval /app/eval_out_p0_retrieve/retrieval.json \
#      --triad /app/eval_out_t7/scores.json --out /app/eval_out_p0_retrieve/paired_stats.json

import sys
import json
import argparse
from collections import defaultdict

import numpy as np
from scipy import stats

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261103
ALPHA = 0.05
TYPES = ("ÖSSZES", "multi_section", "single_section")

RETRIEVAL_METRICS = ("recall@5", "recall@10", "ndcg@10", "recall@ctx", "precision@10")
TRIAD_METRICS = ("context_relevance", "groundedness", "answer_relevance")

# (A, B, szerep); a fő pár az előregisztráció döntési szabályának tárgya
RETRIEVAL_PAIRS = [
    ("kg/full", "rerank_matched/kg", "fő"),
    ("kg/full", "rerank_budget", "feltáró"),
    ("graphrag", "rerank_matched/graphrag", "feltáró"),
    ("kg/full", "graphrag", "feltáró"),
    ("kg/full", "rerank", "feltáró"),
    ("graphrag", "rerank", "feltáró"),
]
TRIAD_PAIRS = [
    ("kg/full", "rerank_matched/kg", "méretkontroll"),
    ("kg/full", "rerank", "feltáró"),
    ("graphrag", "rerank", "feltáró"),
    ("kg/full", "graphrag", "feltáró"),
    ("kg/full", "kg/no_related", "feltáró"),
]
PRIMARY = {"pair": ("kg/full", "rerank_matched/kg"), "type": "multi_section", "metrics": ("recall@ctx", "ndcg@10")}


def record_label(r):
    return r["mode"] if r.get("variant") is None else f"{r['mode']}/{r['variant']}"

def per_question(records, metric, value_of):
    # (címke, kérdés) -> az ismétlések átlaga; None-t kihagy, ha minden ismétlés None, a kérdés kimarad
    acc = defaultdict(list)
    types = {}
    for r in records:
        v = value_of(r, metric)
        types[r["question_id"]] = r["type"]
        if v is not None:
            acc[(record_label(r), r["question_id"])].append(float(v))
    return {k: sum(v) / len(v) for k, v in acc.items()}, types

def bootstrap_ci(diffs, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    # percentilis CI; tesztenként saját, azonos seedű generátor, így az eredmény nem függ a tábla sorrendjétől
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, dtype=float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)

def paired_test(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    ties = len(d) - wins - losses
    out = {"n": len(d), "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()),
           "wins": wins, "losses": losses, "ties": ties}
    out["ci_low"], out["ci_high"] = bootstrap_ci(d)
    # minden különbség 0: a próba nem értelmezett (scipy hibát dobna)
    out["wilcoxon_p"] = (float(stats.wilcoxon(d, zero_method="pratt", alternative="two-sided").pvalue)
                         if wins + losses else None)
    out["sign_p"] = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else None
    return out

def holm(pvalues):
    # Holm–Bonferroni lépcsős korrekció; a None (nem értelmezett) a családból kimarad
    idx = sorted((i for i, p in enumerate(pvalues) if p is not None), key=lambda i: pvalues[i])
    m = len(idx)
    adj = [None] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj

def pair_table(records, pairs, metrics, value_of):
    rows = []
    for metric in metrics:
        vals, types = per_question(records, metric, value_of)
        labels = {lab for lab, _ in vals}
        for a, b, role in pairs:
            if a not in labels or b not in labels:
                continue
            for qtype in TYPES:
                qids = sorted(q for q, t in types.items() if (qtype == "ÖSSZES" or t == qtype)
                              and (a, q) in vals and (b, q) in vals)
                if not qids:
                    continue
                res = paired_test([vals[(a, q)] for q in qids], [vals[(b, q)] for q in qids])
                rows.append({"a": a, "b": b, "role": role, "metric": metric, "type": qtype, **res})
    # feltáró korrekció: kérdéstípusonként a teljes tábla (párok × metrikák) egy család
    for qtype in TYPES:
        fam = [r for r in rows if r["type"] == qtype]
        for r, p in zip(fam, holm([r["wilcoxon_p"] for r in fam])):
            r["wilcoxon_p_holm_table"] = p
    return rows

def decide(rows):
    # az előregisztrált szabály a fő páron, a multi_section kérdéseken; Holm a két elsődleges tesztre
    a, b = PRIMARY["pair"]
    prim = [next((r for r in rows if (r["a"], r["b"]) == (a, b) and r["type"] == PRIMARY["type"]
                  and r["metric"] == m), None) for m in PRIMARY["metrics"]]
    if any(r is None for r in prim):
        return None
    for r, p in zip(prim, holm([r["wilcoxon_p"] for r in prim])):
        r["wilcoxon_p_holm_primary"] = p
        if r["ci_low"] > 0 and p is not None and p < ALPHA:
            r["verdict"] = "a KG jobban választ"
        elif r["ci_high"] < 0:
            r["verdict"] = "a méret magyarázza, a rerank karakterenként jobb"
        elif r["ci_low"] <= 0 <= r["ci_high"]:
            r["verdict"] = "nem választható szét a méret-hatástól"
        else:
            r["verdict"] = "CI > 0, de a Wilcoxon (Holm) nem szignifikáns"
    wins = [r["verdict"] == "a KG jobban választ" for r in prim]
    overall = ("teljesül mindkét metrikán" if all(wins) else
               "részleges: csak " + ", ".join(r["metric"] for r, w in zip(prim, wins) if w) if any(wins) else
               "nem teljesül")
    return {"pair": f"{a} − {b}", "type": PRIMARY["type"], "overall": overall,
            "tests": [{k: r[k] for k in ("metric", "n", "mean_diff", "ci_low", "ci_high", "wilcoxon_p",
                                         "wilcoxon_p_holm_primary", "sign_p", "wins", "losses", "ties", "verdict")}
                      for r in prim]}

def fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"

def print_table(rows, title):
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
    return r["retrieval"].get(metric)

def triad_value(r, metric):
    return r.get(metric)

def run(retrieval_path=None, triad_path=None, out_path=None):
    out = {"meta": {"bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED, "ci": "percentilis 95%",
                    "wilcoxon": "kétoldalú, zero_method=pratt", "sign_test": "binomtest p=0,5, a döntetlenek nélkül",
                    "holm_table": "kérdéstípusonként a párok × metrikák családja (feltáró)",
                    "holm_primary": "a fő pár két elsődleges tesztje (döntés)"}}
    if retrieval_path:
        with open(retrieval_path, encoding="utf-8") as fh:
            data = json.load(fh)
        rows = pair_table(data["records"], RETRIEVAL_PAIRS, RETRIEVAL_METRICS, retrieval_value)
        out["retrieval"] = {"source": retrieval_path, "rows": rows, "decision": decide(rows)}
        print_table(rows, f"Páros statisztika, retrieval ({retrieval_path}); * = fő pár")
        print_decision(out["retrieval"]["decision"])
    if triad_path:
        with open(triad_path, encoding="utf-8") as fh:
            data = json.load(fh)
        rows = pair_table(data["records"], TRIAD_PAIRS, TRIAD_METRICS, triad_value)
        out["triad"] = {"source": triad_path, "groundedness_method": data["meta"].get("groundedness_method"),
                        "judge_model": data["meta"].get("judge_model"), "rows": rows,
                        "context_source": data["meta"].get("context_source"),
                        "caveat": None if data["meta"].get("context_source") else
                        "a bíró és az NLI a deduplikált rekord-context-et kapta, nem a generátor kontextusát"}
        print_table(rows, f"Páros statisztika, triád ({triad_path})")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"\nMentve: {out_path}")
    return out

def print_decision(dec):
    if not dec:
        print("\nDöntési szabály: a fő pár hiányzik a bemenetből.")
        return
    print(f"\nDöntési szabály ({dec['pair']}, {dec['type']}): {dec['overall']}")
    for t in dec["tests"]:
        print(f"  {t['metric']:<11} Δ={t['mean_diff']:+.3f} CI [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}], "
              f"Wilcoxon p={fmt(t['wilcoxon_p'], 4)} (Holm {fmt(t['wilcoxon_p_holm_primary'], 4)}), "
              f"előjelpróba p={fmt(t['sign_p'], 4)}, +/−/= {t['wins']}/{t['losses']}/{t['ties']} → {t['verdict']}")

def _self_test():
    # Holm: ismert példa (p rendezve 0,01 0,02 0,03 -> 0,03 0,04 0,04), None kimarad
    assert holm([0.03, 0.01, None, 0.02]) == [0.04, 0.03, None, 0.04], holm([0.03, 0.01, None, 0.02])
    # konstans különbség: a CI ráhúzódik, a Wilcoxon minden nyert pár mellett kicsi p
    r = paired_test([1.0] * 10, [0.5] * 10)
    assert abs(r["ci_low"] - 0.5) < 1e-12 and abs(r["ci_high"] - 0.5) < 1e-12, r
    assert r["wins"] == 10 and r["sign_p"] < 0.01 and r["wilcoxon_p"] < 0.01, r
    # csupa döntetlen: a próbák nem értelmezettek
    r = paired_test([0.3] * 5, [0.3] * 5)
    assert r["wilcoxon_p"] is None and r["sign_p"] is None and r["ties"] == 5, r
    # reprodukálhatóság: ugyanaz a bemenet -> ugyanaz a CI
    d = [0.1, -0.2, 0.3, 0.0, 0.5, -0.1]
    assert bootstrap_ci(d) == bootstrap_ci(d)
    # ismétlések átlaga egy kérdés; a hiányzó érték kimarad
    recs = [{"mode": "kg", "variant": "full", "question_id": "Q1", "type": "multi_section", "x": 1.0},
            {"mode": "kg", "variant": "full", "question_id": "Q1", "type": "multi_section", "x": 0.0},
            {"mode": "rerank", "variant": None, "question_id": "Q1", "type": "multi_section", "x": None}]
    vals, _ = per_question(recs, "x", triad_value)
    assert vals == {("kg/full", "Q1"): 0.5}, vals
    print("paired_stats önteszt: OK")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Páros statisztika kérdésenként (bootstrap CI, Wilcoxon, előjelpróba, Holm)")
    p.add_argument("--retrieval", help="retrieval.json (evaluate_batch --phase retrieve)")
    p.add_argument("--triad", help="scores.json (evaluate_batch --phase score + grounding)")
    p.add_argument("--out", help="kimeneti JSON")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        _self_test()
        sys.exit(0)
    run(a.retrieval, a.triad, a.out)
