# bemenet: az ask_structured "sources" listája  + a relevánsnak ítélt (law, section) párok halmaza a kérdéssorból.

import json
import math
import re

K_VALUES = (3, 5, 10)
QUESTIONS_FILE = "/app/tesztkerdesek.json"

_WS = re.compile(r"\s+")

def normalize_key(law_name, section_number):
    law = _WS.sub(" ", str(law_name or "")).strip().casefold()
    section = _WS.sub(" ", str(section_number or "")).strip().casefold()
    return (law, section)

def relevant_set(relevant_sections):
    return {normalize_key(r["law"], r["section"]) for r in relevant_sections}

def ranked_keys(sources):
    return [normalize_key(s.get("law_name"), s.get("paragraph")) for s in sources]

def graph_keys(sources):
    return [
        normalize_key(s.get("law_name"), s.get("paragraph"))
        for s in sources
        if s.get("similarity") is None
    ]

def recall_at_k(ranked, relevant, k):
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / len(relevant)

def precision_at_k(ranked, relevant, k):
    # a RAGAS Context Precision determinisztikus megfelelője - a top-k hányad része releváns
    window = ranked[:k]
    if not window:
        return 0.0
    return sum(1 for key in window if key in relevant) / len(window)

def mrr(ranked, relevant):
    for rank, key in enumerate(ranked, start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0

def ndcg_at_k(ranked, relevant, k):
    # bináris relevancia: rel=1 ha releváns. IDCG = az ideális sorrend DCG-je
    if not relevant:
        return None
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, key in enumerate(ranked[:k], start=1)
        if key in relevant
    )
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else None

def graph_utilization(sources, relevant, graph_stats=None):
    from_graph = set(graph_keys(sources))
    all_keys = set(ranked_keys(sources))
    from_seeds = all_keys - from_graph

    relevant_by_graph = sorted(from_graph & relevant)
    relevant_by_seeds = sorted(from_seeds & relevant)

    return {
        "graph_pulled_count": len(from_graph),
        "graph_pulled_relevant_count": len(relevant_by_graph),
        "graph_pulled_relevant": [f"{law} {section}" for law, section in relevant_by_graph],
        "graph_pulled_noise_count": len(from_graph - relevant),
        "relevant_from_seeds_count": len(relevant_by_seeds),
        "graph_helped": bool(relevant_by_graph),
        "graph_used": None if graph_stats is None else graph_stats.get("used"),
        "graph_neighbours_kept": None if graph_stats is None else graph_stats.get("neighbours_kept"),
    }

def context_metrics(ranked, relevant, context_chars):
    # a kontextusba ténylegesen bekerült összes szakaszon
    sections = set(ranked)
    hits = len(sections & relevant)
    return {
        "recall@ctx": hits / len(relevant) if relevant else None,
        "n_sections": len(sections),
        "context_chars": context_chars,
        "relevant_per_1k": hits / (context_chars / 1000) if context_chars else None,
    }

def question_metrics(sources, relevant_sections, graph_stats=None, k_values=K_VALUES, context_chars=None):
    relevant = relevant_set(relevant_sections)
    ranked = ranked_keys(sources)

    metrics = {
        "relevant_count": len(relevant),
        "hit_count": len(ranked),
        "mrr": mrr(ranked, relevant),
    }
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        metrics[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, relevant, k)
    metrics.update(context_metrics(ranked, relevant, context_chars))

    metrics["graph"] = graph_utilization(sources, relevant, graph_stats)
    return metrics

def mean(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)

def summarize(metrics_list, k_values=K_VALUES):
    if not metrics_list:
        return {"n": 0}
    out = {"n": len(metrics_list), "mrr": mean([m["mrr"] for m in metrics_list])}
    for k in k_values:
        for name in (f"recall@{k}", f"precision@{k}", f"ndcg@{k}"):
            out[name] = mean([m[name] for m in metrics_list])
    # a recall@ctx előtti rekordokban ezek a kulcsok hiányoznak -> None
    for name in ("recall@ctx", "n_sections", "context_chars", "relevant_per_1k"):
        out[name] = mean([m.get(name) for m in metrics_list])
    out["graph_helped_count"] = sum(1 for m in metrics_list if m["graph"]["graph_helped"])
    out["graph_helped_ratio"] = out["graph_helped_count"] / len(metrics_list)
    out["graph_pulled_relevant_total"] = sum(
        m["graph"]["graph_pulled_relevant_count"] for m in metrics_list
    )
    out["graph_pulled_noise_total"] = sum(m["graph"]["graph_pulled_noise_count"] for m in metrics_list)
    return out

QUESTION_SETS = ("alap", "nav2026", "vegleges", "felsorolo", "felsorolo2", "all")

def load_questions(path=QUESTIONS_FILE, question_set="alap"):
    # question_set: "alap" = a set nélküli régi 36 kérdés, "vegleges" = a végleges készlet, "all" = mind
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    questions = [q for q in data["questions"] if question_set == "all" or q.get("set", "alap") == question_set]
    return data["meta"], questions

# a válasz helyes, ha az expected_patterns minden csoportjából legalább egy minta illeszkedik
_DIGIT_GROUP = re.compile(r"(?<=\d)[ .](?=\d{3}(?!\d))")

def normalize_answer(text):
    text = re.sub(r"[  -  ]", " ", str(text or "")).lower()
    prev = None
    while prev != text:
        prev, text = text, _DIGIT_GROUP.sub("", text)
    return text

def answer_correct(answer, expected_patterns):
    text = normalize_answer(answer)
    return int(all(any(re.search(p, text) for p in group) for group in expected_patterns))
