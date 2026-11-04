import os
import sys
import json
import time
import datetime
from functools import lru_cache

import requests
import psycopg2
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
RERANK_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL     = "gemma3:4b"

RETRIEVAL_LIMIT = 5
IVFFLAT_PROBES = 100
SEARCH_MODE     = "graphrag"  # "dense" / "hybrid" / "rerank" / "mmr" / "graphrag" / "kg"
SHOW_VALIDATION = True      # a parancssori ask: False esetén csak a válasz jelenik meg
MIN_SIMILARITY  = 0.78      # küszöb-gárda: ez alatt nem generálunk (determinisztikus "nem tudom")

# GRAPHRAG paraméterek
GRAPH_HOPS = 1
GRAPH_MAX_NEIGHBOURS = 8
CONTEXT_CHAR_BUDGET = 16800

# rerank_budget (P0 méretkontroll): a dense jelöltkészlet mérete, a mérés előtt rögzítve
RERANK_BUDGET_CANDIDATES = 100

GUARD_ANSWERS = {"no_results": "Nem találtam releváns szakaszt a megadott időpontban és feltételekkel.",
                 "min_similarity": "A megadott forrásokban nem találtam választ."}

# verziónkénti hatályosság: a valid_to a következő verzió valid_from-ja előtti nap
VERSION_DATES = """version_dates AS (
            SELECT id AS version_id, law_id, valid_from,
                (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        )"""

# lazy loading: a modellek csak az első híváskor töltődnek be, CPU-ra
@lru_cache(maxsize=None)
def get_embedding_model():
    print(f"Embedding modell betöltése: {EMBEDDING_MODEL} (device=cpu)")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    print("Embedding modell betöltve.")
    return model

@lru_cache(maxsize=None)
def get_reranker():
    print(f"Reranker modell betöltése: {RERANK_MODEL} (device=cpu)")
    model = CrossEncoder(RERANK_MODEL, device="cpu")
    print("Reranker modell betöltve.")
    return model

def detect_law_filter(query: str):
    query_lower = query.lower()
    if any(w in query_lower for w in ["áfa", "általános forgalmi", "forgalmi adó", "áfá"]):
        return "AFA"
    if any(w in query_lower for w in ["szja", "személyi jövedelemadó", "jövedelemadó", "személyi"]):
        return "SZJA"
    return None

def search_dense(cursor, embedding, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    cursor.execute("SELECT '[1]'::vector;")
    cursor.execute(f"SET ivfflat.probes = {int(IVFFLAT_PROBES)};")
    law_sql = "AND l.topic = %s" if law_filter else ""
    d = target_date or datetime.date.today()
    cursor.execute(f"""
        WITH {VERSION_DATES}
        SELECT l.short_name, vd.valid_from, vd.valid_to, ls.section_number, dc.chunk_text,
               1 - (dc.embedding <=> %s::vector) AS similarity
        FROM document_chunks dc
        JOIN law_sections ls ON dc.section_id = ls.id
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        JOIN laws l ON lv.law_id = l.id
        WHERE dc.embedding IS NOT NULL
          {law_sql}
          AND lv.valid_from <= %s::date
          AND (vd.valid_to IS NULL OR vd.valid_to >= %s::date)
        ORDER BY dc.embedding <=> %s::vector
        LIMIT %s;
    """, (embedding, *([law_filter] if law_filter else []), d, d, embedding, limit))
    return cursor.fetchall()

def search_hybrid(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    law_sql = "AND l.topic = %s" if law_filter else ""
    d = target_date or datetime.date.today()
    params = ["[" + ",".join(str(x) for x in embedding) + "]", d, d,
              *([law_filter] if law_filter else []), query, limit]
    cursor.execute(f"""
        WITH {VERSION_DATES},
        vector_scores AS (
            SELECT dc.id,
                   1 - (dc.embedding <=> %s::vector) AS vec_score
            FROM document_chunks dc
            JOIN law_sections ls ON dc.section_id = ls.id
            JOIN version_dates vd ON ls.version_id = vd.version_id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE dc.embedding IS NOT NULL
              AND lv.valid_from <= %s::date
              AND (vd.valid_to IS NULL OR vd.valid_to >= %s::date)
              {law_sql}
        ),
        text_scores AS (
            SELECT dc.id,
                   ts_rank(to_tsvector('simple', dc.chunk_text),
                           plainto_tsquery('simple', %s)) AS txt_score
            FROM document_chunks dc
            WHERE dc.id IN (SELECT id FROM vector_scores)   -- csak a dátumra hatályos chunkokon
        ),
        combined AS (
            SELECT vs.id,
                   (vs.vec_score * 0.7 + COALESCE(ts.txt_score, 0) * 0.3) AS combined_score
            FROM vector_scores vs
            LEFT JOIN text_scores ts ON vs.id = ts.id
        )
        SELECT l.short_name, vd.valid_from, vd.valid_to, ls.section_number, dc.chunk_text,
               c.combined_score AS similarity
        FROM combined c
        JOIN document_chunks dc ON c.id = dc.id
        JOIN law_sections ls ON dc.section_id = ls.id
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        JOIN laws l ON lv.law_id = l.id
        ORDER BY c.combined_score DESC
        LIMIT %s;
    """, params)
    return cursor.fetchall()

def _rerank(query, candidates):
    # cross-encoder rangsor; a pont 7. elemként a sor végére kerül
    scores = get_reranker().predict([(query, row[4]) for row in candidates])
    return [(*row, score) for score, row in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)]

def search_rerank(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=limit * 3, target_date=target_date)
    return _rerank(query, candidates)[:limit] if candidates else []

def _fill_budget(seeds, ranked, char_budget):
    # a seedek változatlanul elöl, utána a rangsor szakaszonként 1 chunkkal (az első előfordulás a legjobb pontú).
    # Egész chunk vagy semmi: ami nem fér a build_context-hosszba, kimarad, és a következő jelölt jön (kg.search emit).
    rows = list(seeds)
    seen = {(r[0], r[3]) for r in seeds}
    used = seed_chars = len(build_context(rows))
    added = dropped = 0
    for row in ranked:
        key = (row[0], row[3])
        if key in seen:
            continue
        extra = len(_context_part(row)) + (2 if rows else 0)
        if used + extra > char_budget:
            dropped += 1
            continue
        rows.append(row)
        seen.add(key)
        used += extra
        added += 1
    stats = {"char_budget": char_budget, "chars_used": used, "seed_count": len(seeds),
             "seed_chars": seed_chars, "added": added, "dropped_budget": dropped,
             "sections": len(seen), "seed_over_budget": seed_chars > char_budget,
             # ha egy jelölt sem esett ki a keret miatt, a jelöltek fogytak el előbb: a keret nem telt meg
             "exhausted": dropped == 0}
    return rows, stats

def search_rerank_budget(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None,
                         char_budget=CONTEXT_CHAR_BUDGET):
    # P0 méretkontroll: a sima rerank top-limit sora + több rerank, a gráfos módokkal egyező karaktermennyiségig.
    # A sor 6. eleme a dense similarity marad (MIN_SIMILARITY-gárda), a 7. a cross-encoder pont.
    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"char_budget": char_budget, "chars_used": 0, "candidates": 0, "sections": 0, "reason": "nincs seed"}
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=RERANK_BUDGET_CANDIDATES,
                              target_date=target_date)
    rows, stats = _fill_budget(seeds, _rerank(query, candidates), char_budget)
    stats["candidates"] = len(candidates)
    return rows, stats

def search_mmr(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, lambda_param=0.7, target_date=None):
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=limit * 4, target_date=target_date)
    if not candidates:
        return []
    emb = get_embedding_model().encode([f"passage: {row[4]}" for row in candidates], normalize_embeddings=True)
    selected, remaining = [], list(range(len(candidates)))
    while len(selected) < limit and remaining:
        best = remaining[0] if not selected else max(
            remaining,
            key=lambda i: lambda_param * candidates[i][5]
            - (1 - lambda_param) * max(float(np.dot(emb[i], emb[j])) for j in selected))
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected]

def search_graphrag(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    import graph_rag

    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"used": False, "fallback_rerank": False, "reason": "nincs seed"}

    seed_chars = sum(len(r[4]) for r in seeds)
    maps = graph_rag._law_maps(cursor)
    seed_nodes = graph_rag.resolve_seed_nodes(cursor, seeds, maps=maps)
    neighbours, gstats = graph_rag.expand_neighbours(cursor, seed_nodes, target_date=target_date, hops=GRAPH_HOPS,
                                                     max_neighbours=GRAPH_MAX_NEIGHBOURS, maps=maps)
    gstats["seed_chars"] = seed_chars
    if not neighbours:
        gstats.update({"used": False, "fallback_rerank": True})
        return seeds, gstats

    rows, bstats = graph_rag.fetch_neighbour_texts(cursor, neighbours, target_date=target_date,
                                                   char_budget=max(0, CONTEXT_CHAR_BUDGET - seed_chars))
    gstats.update(bstats)
    gstats.update({"used": bool(rows), "fallback_rerank": not rows})
    return seeds + rows, gstats

def search_kg(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, kg_variant=None):
    # tudásgráf-mód: rerank seedek + fogalom-alapú bővítés (kg/search.py); a tuple-szerződés változatlan
    from kg import search as kg_search

    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"used": False, "fallback_rerank": False, "reason": "nincs seed"}

    seed_chars = sum(len(r[4]) for r in seeds)
    budget = max(0, min(kg_search.KG_CHAR_BUDGET, CONTEXT_CHAR_BUDGET - seed_chars))
    rows, kstats = kg_search.search_kg(cursor, query, embedding, seeds, law_filter=law_filter,
                                    target_date=target_date, char_budget=budget, variant=kg_variant)
    kstats["seed_chars"] = seed_chars
    return seeds + rows, kstats

def retrieve(cursor, query_embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, search_mode=SEARCH_MODE, kg_variant=None,
             char_budget=None):
    # vissza: (sorok, stats | None); kg_variant csak a kg módra hat (kg_search.KG_VARIANT_TYPES),
    # char_budget csak a rerank_budget módra (None esetén CONTEXT_CHAR_BUDGET)
    kw = {"law_filter": law_filter, "limit": limit, "target_date": target_date}
    if search_mode in (None, "dense"):
        return search_dense(cursor, query_embedding, **kw), None
    plain = {"hybrid": search_hybrid, "rerank": search_rerank, "mmr": search_mmr}
    if search_mode in plain:
        return plain[search_mode](cursor, query_embedding, query, **kw), None
    if search_mode == "graphrag":
        return search_graphrag(cursor, query_embedding, query, **kw)
    if search_mode == "kg":
        return search_kg(cursor, query_embedding, query, kg_variant=kg_variant, **kw)
    if search_mode == "rerank_budget":
        return search_rerank_budget(cursor, query_embedding, query, **kw,
                                    char_budget=CONTEXT_CHAR_BUDGET if char_budget is None else char_budget)
    raise ValueError(f"ismeretlen keresési mód: {search_mode}")

def _date(d):
    return d.strftime("%Y.%m.%d") if d else "Visszavonásig"

def retrieve_sources(query, target_date=None, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None, kg_variant=None,
                     char_budget=None):
    # a generálás előtti rész (keresés, küszöb-gárda, forráslista); az ask_structured, az
    # ask_structured_stream és az evaluate_batch --phase retrieve ugyanezt használja, így a retrieval-metrika azonos
    target_date = target_date or datetime.date.today()
    law_filter = law_filter_override if law_filter_override is not None else detect_law_filter(query)
    query_embedding = get_embedding_model().encode(f"query: {query}", normalize_embeddings=True).tolist()

    conn = psycopg2.connect(DB_URL)
    cursor = conn.cursor()
    try:
        search_start = time.time()
        results, graph_stats = retrieve(cursor, query_embedding, query, law_filter, limit=limit, target_date=target_date,
                                        search_mode=search_mode, kg_variant=kg_variant, char_budget=char_budget)
        search_time = (time.time() - search_start) * 1000
    finally:
        cursor.close()
        conn.close()

    out = {"results": results, "sources": [], "graph_stats": graph_stats, "search_time": search_time, "guard": None}
    if not results:
        out["guard"] = "no_results"
        return out
    best_sim = max((float(r[5]) for r in results if r[5] is not None), default=None)
    if best_sim is None or best_sim < MIN_SIMILARITY:
        out["guard"] = "min_similarity"
        return out

    seen = set()
    for short_name, valid_from, valid_to, section_number, chunk_text, similarity, *_ in results:
        if (short_name, section_number, valid_from) in seen:
            continue
        seen.add((short_name, section_number, valid_from))
        out["sources"].append({
            "law_name": short_name,
            "paragraph": section_number,
            "valid_from": _date(valid_from),
            "valid_to": _date(valid_to),
            "year": valid_from.year,
            "chunk_text": chunk_text,
            "similarity": round(float(similarity), 3) if similarity is not None else None
        })
    return out

def _search_stats(r, search_mode, generation_time=None):
    stats = {"search_time": r["search_time"], "chunks_processed": len(r["results"])}
    if generation_time is not None:
        stats["generation_time"] = generation_time
    return {**stats, "search_mode": search_mode, "graph": r["graph_stats"]}

def ask_structured(query, target_date=None, run_validation=False, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None, kg_variant=None,
                   char_budget=None):
    r = retrieve_sources(query, target_date=target_date, search_mode=search_mode, limit=limit,
                         law_filter_override=law_filter_override, kg_variant=kg_variant, char_budget=char_budget)
    # a "context" a generátornak ténylegesen átadott szöveg; a kiértékelés (bíró, NLI) ezt kapja
    if r["guard"]:
        return {"answer": GUARD_ANSWERS[r["guard"]], "sources": [], "stats": None, "triad": None, "context": ""}

    context = build_context(r["results"])
    gen_start = time.time()
    answer = generate(query, context)
    stats = _search_stats(r, search_mode, generation_time=time.time() - gen_start)

    triad_scores = None
    if run_validation:
        from validator import validate
        triad_scores = validate(query, context, answer)
    return {"answer": answer, "sources": r["sources"], "stats": stats, "triad": triad_scores, "context": context}

def ask_structured_stream(query, target_date=None, run_validation=False, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None):
    r = retrieve_sources(query, target_date=target_date, search_mode=search_mode, limit=limit,
                         law_filter_override=law_filter_override)
    if r["guard"]:
        yield {"type": "done", "answer": GUARD_ANSWERS[r["guard"]], "sources": [], "stats": None, "triad": None,
               "generation_time": 0.0, "ttft": None}
        return

    sources, context = r["sources"], build_context(r["results"])
    stats = _search_stats(r, search_mode)
    yield {"type": "sources", "sources": sources, "stats": stats}

    gen_start = time.time()
    ttft = None
    answer_parts = []
    for chunk in generate_stream(query, context):
        if ttft is None:
            ttft = time.time() - gen_start
        answer_parts.append(chunk)
        yield {"type": "token", "text": chunk}
    answer = "".join(answer_parts).strip()
    stats["generation_time"] = gen_time = time.time() - gen_start

    triad_scores = None
    if run_validation:
        from validator import validate
        triad_scores = validate(query, context, answer)
    yield {"type": "done", "answer": answer, "sources": sources, "stats": stats,
           "triad": triad_scores, "generation_time": gen_time, "ttft": ttft}

def _context_part(row):
    short_name, valid_from, valid_to, section_number, chunk_text = row[:5]
    return f"[{short_name} | {section_number} | Hatályos: {_date(valid_from)} - {_date(valid_to)}]\n{chunk_text}"

def build_context(results):
    return "\n\n".join(_context_part(row) for row in results)

def _build_prompt(query, context):
    return f"""FORRÁSSZÖVEGEK:
{context}

Te egy magyar adójogi asszisztens vagy. A fenti forrásszövegek alapján válaszolj a kérdésre,
folyó szöveggel, felsorolás nélkül, részletesen kifejtve: térj ki a forrásokban szereplő minden
releváns feltételre, kivételre és jogszabályi hivatkozásra.

KÉRDÉS: {query}

VÁLASZ:"""

_GEN_OPTIONS = {"temperature": 0.1, "num_predict": 1024, "num_ctx": 8192}

def _ollama_post(query, context, stream):
    return requests.post(f"{OLLAMA_HOST}/api/generate", stream=stream, timeout=200,
                         json={"model": LLM_MODEL, "prompt": _build_prompt(query, context), "stream": stream,
                               "options": _GEN_OPTIONS})

def _ollama_error(e):
    if isinstance(e, requests.exceptions.ConnectionError):
        return f"Hiba: Nem sikerült csatlakozni az Ollama-hoz ({OLLAMA_HOST}). Ellenőrizd hogy fut-e az Ollama."
    return f"Hiba: {e}"

def generate(query, context):
    try:
        response = _ollama_post(query, context, stream=False)
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception as e:
        return _ollama_error(e)

def generate_stream(query, context):
    try:
        with _ollama_post(query, context, stream=True) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("response"):
                    yield data["response"]
                if data.get("done"):
                    break
    except Exception as e:
        yield _ollama_error(e)

def ask(query):
    # parancssori kérdezés: ugyanaz az út, mint az appé (ask_structured), a SEARCH_MODE móddal
    print(f"\n{'=' * 60}\nKérdés: {query}\nKeresési mód: {SEARCH_MODE.upper()}\n{'=' * 60}")
    print(f"Törvény szűrő: {detect_law_filter(query) or 'nincs (mindkét törvényben keres)'}")
    r = ask_structured(query, run_validation=SHOW_VALIDATION, search_mode=SEARCH_MODE)

    if r["sources"]:
        print("\nForrások:")
        for s in r["sources"]:
            # a gráfból behúzott szomszédoknak nincs koszinusz-hasonlósága (similarity=None)
            sim = "  gráf" if s["similarity"] is None else f"{s['similarity']:.3f}"
            print(f"  {sim} | {s['law_name']} — {s['paragraph']} ({s['valid_from']} - {s['valid_to']})")
    if r["stats"] and r["stats"]["graph"]:
        print(f"\nGráf: {r['stats']['graph']}")
    print(f"\nVÁLASZ:\n{r['answer']}")

    if r["triad"]:
        print(f"\nRAG TRIAD Validáció:")
        for key, label, desc in [("context_relevance", "Context Relevance: ", "mennyire releváns a visszakeresett szöveg"),
                                 ("groundedness", "Groundedness:      ", "a válasz a forrásból következik-e"),
                                 ("answer_relevance", "Answer Relevance:  ", "megválaszolja-e a kérdést")]:
            v = r["triad"][key]
            print(f"  {label} {'Hiba' if v is None else f'{v:.2f}'} — {desc}")
        valid = [v for v in r["triad"].values() if v is not None]
        if valid:
            print(f"  Átlag:              {sum(valid) / len(valid):.2f}  (n={len(valid)}, hibás mérések kihagyva)")
        else:
            print(f"  Átlag:              nincs érvényes mérés (minden mérő hibázott)")

if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or input("Kérdés: ").strip()
    if not query:
        print("Nem adtál meg kérdést.")
        sys.exit(0)
    ask(query)
