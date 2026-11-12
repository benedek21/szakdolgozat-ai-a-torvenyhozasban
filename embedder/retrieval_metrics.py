# bemenet: az ask_structured "sources" listája  + a relevánsnak ítélt (law, section) párok halmaza a kérdéssorból.

import json
import math
import re

K_VALUES = (3, 5, 10)
QUESTIONS_FILE = "/app/tesztkerdesek.json"

_WS = re.compile(r"\s+")

def normalize_key(law_name, section_number):
    """A ``(törvény, szakasz)`` kulcs kisbetűs, szóköz-egységesített alakja."""
    law = _WS.sub(" ", str(law_name or "")).strip().casefold()
    section = _WS.sub(" ", str(section_number or "")).strip().casefold()
    return (law, section)

def relevant_set(relevant_sections):
    """A kérdéshez tartozó releváns szakaszok kulcshalmaza."""
    return {normalize_key(r["law"], r["section"]) for r in relevant_sections}

def ranked_keys(sources):
    """A források kulcsai a visszakeresés sorrendjében."""
    return [normalize_key(s.get("law_name"), s.get("paragraph")) for s in sources]

def graph_keys(sources):
    """A gráfból jött (``similarity = None``) források kulcsai."""
    return [normalize_key(s.get("law_name"), s.get("paragraph")) for s in sources if s.get("similarity") is None]

def recall_at_k(ranked, relevant, k):
    """A releváns szakaszok hányada az első ``k`` találatban; releváns szakasz nélkül ``None``."""
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / len(relevant)

def precision_at_k(ranked, relevant, k):
    """Az első ``k`` találat releváns hányada (a RAGAS Context Precision determinisztikus megfelelője)."""
    window = ranked[:k]
    if not window:
        return 0.0
    return sum(1 for key in window if key in relevant) / len(window)

def mrr(ranked, relevant):
    """Az első releváns találat reciprok rangja; ha nincs ilyen, 0."""
    for rank, key in enumerate(ranked, start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0

def ndcg_at_k(ranked, relevant, k):
    """nDCG@k bináris relevanciával (az IDCG az ideális sorrend DCG-je); releváns szakasz nélkül ``None``."""
    if not relevant:
        return None
    dcg = sum(1.0 / math.log2(rank + 1) for rank, key in enumerate(ranked[:k], start=1) if key in relevant)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else None

def graph_utilization(sources, relevant, graph_stats=None):
    """Mit hozott a gráf: a gráfból jött szakaszok, ebből a relevánsak és a zaj, és hogy segített-e."""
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
    """A kontextusba ténylegesen bekerült összes szakaszon mért recall, a szakaszszám és a releváns szakasz / 1000 karakter."""
    sections = set(ranked)
    hits = len(sections & relevant)
    return {
        "recall@ctx": hits / len(relevant) if relevant else None,
        "n_sections": len(sections),
        "context_chars": context_chars,
        "relevant_per_1k": hits / (context_chars / 1000) if context_chars else None,
    }

def question_metrics(sources, relevant_sections, graph_stats=None, context_chars=None):
    """Egy kérdés összes retrieval-metrikája (recall, precision, nDCG, MRR, kontextus, gráfhasznosítás)."""
    relevant = relevant_set(relevant_sections)
    ranked = ranked_keys(sources)

    metrics = {"relevant_count": len(relevant), "hit_count": len(ranked), "mrr": mrr(ranked, relevant)}
    for k in K_VALUES:
        metrics[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        metrics[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, relevant, k)
    metrics.update(context_metrics(ranked, relevant, context_chars))

    metrics["graph"] = graph_utilization(sources, relevant, graph_stats)
    return metrics

def mean(values):
    """Átlag a ``None`` értékek nélkül; ha nincs érték, ``None``."""
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None

def summarize(metrics_list):
    """Kérdéstípusonkénti összesítés: a metrikák átlaga és a gráfhasznosítás számai."""
    if not metrics_list:
        return {"n": 0}
    out = {"n": len(metrics_list), "mrr": mean(m["mrr"] for m in metrics_list)}
    names = [f"{name}@{k}" for k in K_VALUES for name in ("recall", "precision", "ndcg")]
    for name in names + ["recall@ctx", "n_sections", "context_chars", "relevant_per_1k"]:
        out[name] = mean(m[name] for m in metrics_list)
    out["graph_helped_count"] = sum(1 for m in metrics_list if m["graph"]["graph_helped"])
    out["graph_helped_ratio"] = out["graph_helped_count"] / len(metrics_list)
    out["graph_pulled_relevant_total"] = sum(m["graph"]["graph_pulled_relevant_count"] for m in metrics_list)
    out["graph_pulled_noise_total"] = sum(m["graph"]["graph_pulled_noise_count"] for m in metrics_list)
    return out

QUESTION_SETS = ("vegleges", "felsorolo", "fuggetlen", "all")

def load_questions(path=QUESTIONS_FILE, question_set="vegleges"):
    """A tesztkérdések a megadott készletből: ``vegleges`` (54), ``felsorolo`` (35), ``fuggetlen`` (20), ``all``.

    Visszatérés: ``(meta, kérdések)``.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    questions = [q for q in data["questions"] if question_set == "all" or q.get("set") == question_set]
    return data["meta"], questions

# a válasz helyes, ha az expected_patterns minden csoportjából legalább egy minta illeszkedik
_DIGIT_GROUP = re.compile(r"(?<=\d)[ .](?=\d{3}(?!\d))")

def normalize_answer(text):
    """A válasz kisbetűs alakja, a szóközöket egységesítve és a számjegycsoportokat összevonva."""
    text = re.sub(r"[  -  ]", " ", str(text or "")).lower()
    prev = None
    while prev != text:
        prev, text = text, _DIGIT_GROUP.sub("", text)
    return text

def answer_correct(answer, expected_patterns):
    """1, ha a válasz minden mintacsoportból illeszkedik legalább egy mintára, különben 0."""
    text = normalize_answer(answer)
    return int(all(any(re.search(p, text) for p in group) for group in expected_patterns))
