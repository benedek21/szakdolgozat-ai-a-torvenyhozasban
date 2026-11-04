# bemenet: az ask_structured "sources" listája (rangsorolt) + a relevánsnak ítélt
# (law, section) párok halmaza a kérdéssorból.

import json
import math
import re

K_VALUES = (3, 5, 10)
QUESTIONS_FILE = "/app/tesztkerdesek.json"

_WS = re.compile(r"\s+")

def normalize_key(law_name, section_number):
    # a kérdéssor a DB-ből vett short_name / section_number stringeket tartalmazza;
    # a normalizálás csak whitespace + kisbetű, nem próbál formátumot kitalálni
    law = _WS.sub(" ", str(law_name or "")).strip().casefold()
    section = _WS.sub(" ", str(section_number or "")).strip().casefold()
    return (law, section)

def relevant_set(relevant_sections):
    return {normalize_key(r["law"], r["section"]) for r in relevant_sections}

def ranked_keys(sources):
    # a sources sorrendje a rangsor: a seedek (rerank-sorrendben) elöl, a gráf-szomszédok utánuk
    return [normalize_key(s.get("law_name"), s.get("paragraph")) for s in sources]

def graph_keys(sources):
    # a gráfból behúzott sorok similarity-je None (fetch_neighbour_texts 6. eleme None),
    # a seedeknek mindig van koszinusz-hasonlóságuk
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
    # a RAGAS Context Precision determinisztikus megfelelője: a top-k hányad része releváns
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
    # Mit tett hozzá a gráf: a relevánsnak ítélt szakaszok közül hányat a gráf húzott be
    # úgy, hogy a seedek között nem volt ott. A triád ezt nem tudja mérni.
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
    # a kontextusba ténylegesen bekerült összes szakaszon (a generátor ezt látja; a @k a rangsor elejét méri)
    sections = set(ranked)
    hits = len(sections & relevant)
    return {
        "recall@ctx": hits / len(relevant) if relevant else None,
        "n_sections": len(sections),
        "context_chars": context_chars,
        "relevant_per_1k": hits / (context_chars / 1000) if context_chars else None,
    }

def question_metrics(sources, relevant_sections, graph_stats=None, k_values=K_VALUES, context_chars=None):
    # context_chars: a generátornak átadott kontextus hossza (rag.build_context(results)); None, ha nincs mérve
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
    # metrics_list: question_metrics() kimenetek listája (egy mód + egy kérdéstípus csoportja)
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

def load_questions(path=QUESTIONS_FILE):
    # a kérdéssor + a korpusz-metaadat betöltése; a séma-ellenőrzés itt egy helyen van
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    questions = data["questions"]
    for q in questions:
        if q["type"] not in data["meta"]["type_values"]:
            raise ValueError(f"{q['id']}: ismeretlen tipus: {q['type']}")
        if not q["relevant_sections"]:
            raise ValueError(f"{q['id']}: nincs relevans szakasz")
    return data["meta"], questions

def _self_test():
    # determinizmus- és helyesség-ellenőrzés DB és LLM nélkül: a modul önállóan futtatható
    sources = [
        {"law_name": "ÁFA törvény", "paragraph": "188. §", "similarity": 0.91},   # 1. rang, releváns
        {"law_name": "ÁFA törvény", "paragraph": "2. §", "similarity": 0.84},     # 2. rang, nem releváns
        {"law_name": "ÁFA törvény", "paragraph": "195. §", "similarity": None},   # gráf, nem releváns
        {"law_name": "ÁFA törvény", "paragraph": "193. §", "similarity": None},   # gráf, releváns
    ]
    relevant = [
        {"law": "ÁFA törvény", "section": "188. §"},
        {"law": "ÁFA törvény", "section": "193. §"},
    ]
    m = question_metrics(sources, relevant, graph_stats={"used": True, "neighbours_kept": 2})

    assert m["mrr"] == 1.0, m["mrr"]
    assert m["recall@3"] == 0.5, m["recall@3"]          # csak a 188. § van a top-3-ban
    assert m["recall@5"] == 1.0, m["recall@5"]          # a 193. § a 4. rangon bejön
    assert m["precision@5"] == 0.5, m["precision@5"]    # 4 találatból 2 releváns
    # nDCG@5: DCG = 1/log2(2) + 1/log2(5) = 1 + 0,4307; IDCG = 1 + 1/log2(3) = 1,6309
    assert abs(m["ndcg@5"] - 0.8772) < 1e-4, m["ndcg@5"]
    assert m["graph"]["graph_helped"] is True
    assert m["graph"]["graph_pulled_relevant"] == ["áfa törvény 193. §"]
    assert m["graph"]["graph_pulled_noise_count"] == 1

    # normalizálás: whitespace és kisbetű igen, formátum-találgatás nem
    assert normalize_key("ÁFA törvény", "188.  §") == normalize_key("áfa törvény", "188. §")

    empty = question_metrics([], relevant)
    assert empty["recall@5"] == 0.0 and empty["mrr"] == 0.0
    assert empty["recall@ctx"] == 0.0 and empty["relevant_per_1k"] is None

    # recall@ctx: a teljes kontextus, a rangtól függetlenül; a 12. rangon álló releváns is számít
    long_sources = [{"law_name": "ÁFA törvény", "paragraph": f"{i}. §", "similarity": 0.8} for i in range(300, 311)]
    long_sources += [{"law_name": "ÁFA törvény", "paragraph": "193. §", "similarity": None},
                     {"law_name": "ÁFA törvény", "paragraph": "193. §", "similarity": None}]   # ismétlődő szakasz
    m = question_metrics(long_sources, relevant, context_chars=4000)
    assert m["recall@10"] == 0.0 and m["recall@ctx"] == 0.5, (m["recall@10"], m["recall@ctx"])
    assert m["n_sections"] == 12, m["n_sections"]
    assert m["relevant_per_1k"] == 0.25, m["relevant_per_1k"]
    s = summarize([m, question_metrics(sources, relevant, context_chars=2000)])
    assert s["recall@ctx"] == 0.75 and s["context_chars"] == 3000, s

    print("retrieval_metrics önteszt: OK")

if __name__ == "__main__":
    _self_test()