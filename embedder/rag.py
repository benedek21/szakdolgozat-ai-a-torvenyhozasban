import os
import sys
import requests
import psycopg2
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
# EMBEDDING_MODEL = "BAAI/bge-m3"
RERANK_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL     = "gemma3:4b"

RETRIEVAL_LIMIT = 5
IVFFLAT_PROBES = 100
SEARCH_MODE     = "graphrag"  # "dense" / "hybrid" / "rerank" / "mmr" / "graphrag" / "kg"
SHOW_VALIDATION = True      # False esetén csak a válasz jelenik meg
MIN_SIMILARITY  = 0.78      # küszöb-gárda: ez alatt nem generálunk (determinisztikus "nem tudom")

# GRAPHRAG paraméterek
GRAPH_HOPS = 1
GRAPH_MAX_NEIGHBOURS = 8
CONTEXT_CHAR_BUDGET = 16800

# rerank_budget (P0 méretkontroll): a dense jelöltkészlet mérete, a mérés előtt rögzítve
RERANK_BUDGET_CANDIDATES = 100

# lazy loading: a modellek csak az első híváskor töltődnek be
_embedding_model = None
_reranker_model = None

def get_device():

    return "cpu"

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        device = get_device()
        print(f"Embedding modell betöltése: {EMBEDDING_MODEL} (device={device})")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        print("Embedding modell betöltve.")
    return _embedding_model

def get_reranker():
    global _reranker_model
    if _reranker_model is None:
        device = get_device()
        print(f"Reranker modell betöltése: {RERANK_MODEL} (device={device})")
        _reranker_model = CrossEncoder(RERANK_MODEL, device=device)
        print("Reranker modell betöltve.")
    return _reranker_model

def detect_law_filter(query: str):
    query_lower = query.lower()
    if any(w in query_lower for w in ["áfa", "általános forgalmi", "forgalmi adó", "áfá"]):
        return "AFA"
    if any(w in query_lower for w in ["szja", "személyi jövedelemadó", "jövedelemadó", "személyi"]):
        return "SZJA"
    return None

def _set_ivfflat_probes(cursor):
    cursor.execute("SELECT '[1]'::vector;")
    cursor.execute(f"SET ivfflat.probes = {int(IVFFLAT_PROBES)};")

def search_dense(cursor, embedding, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    import datetime
    if target_date is None:
        target_date = datetime.date.today()

    _set_ivfflat_probes(cursor)
    
    if law_filter:
        cursor.execute("""
            WITH version_dates AS (
                SELECT id AS version_id, law_id, valid_from,
                    (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
                FROM law_versions
            )
            SELECT l.short_name, vd.valid_from, vd.valid_to, ls.section_number, dc.chunk_text,
                   1 - (dc.embedding <=> %s::vector) AS similarity
            FROM document_chunks dc
            JOIN law_sections ls ON dc.section_id = ls.id
            JOIN version_dates vd ON ls.version_id = vd.version_id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE dc.embedding IS NOT NULL
              AND l.topic = %s
              AND lv.valid_from <= %s::date
            ORDER BY dc.embedding <=> %s::vector
            LIMIT %s;
        """, (embedding, law_filter, target_date, embedding, limit))
    else:
        cursor.execute("""
            WITH version_dates AS (
                SELECT id AS version_id, law_id, valid_from,
                    (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
                FROM law_versions
            )
            SELECT l.short_name, vd.valid_from, vd.valid_to, ls.section_number, dc.chunk_text,
                   1 - (dc.embedding <=> %s::vector) AS similarity
            FROM document_chunks dc
            JOIN law_sections ls ON dc.section_id = ls.id
            JOIN version_dates vd ON ls.version_id = vd.version_id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE dc.embedding IS NOT NULL
              AND lv.valid_from <= %s::date
            ORDER BY dc.embedding <=> %s::vector
            LIMIT %s;
        """, (embedding, target_date, embedding, limit))
    return cursor.fetchall()

def search_hybrid(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    import datetime
    if target_date is None:
        target_date = datetime.date.today()
        
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
    law_filter_clause = "AND l.topic = %s" if law_filter else ""

    params = [embedding_str, target_date]
    if law_filter:
        params.append(law_filter)
    params += [query, limit]

    sql = f"""
        WITH version_dates AS (
            SELECT id AS version_id, law_id, valid_from,
                (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        ),
        vector_scores AS (
            SELECT dc.id,
                   1 - (dc.embedding <=> %s::vector) AS vec_score
            FROM document_chunks dc
            JOIN law_sections ls ON dc.section_id = ls.id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE dc.embedding IS NOT NULL
              AND lv.valid_from <= %s::date
              {law_filter_clause}
        ),
        text_scores AS (
            SELECT dc.id,
                   ts_rank(to_tsvector('simple', dc.chunk_text),
                           plainto_tsquery('simple', %s)) AS txt_score
            FROM document_chunks dc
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
    """
    cursor.execute(sql, params)
    return cursor.fetchall()

def search_rerank(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=limit * 3, target_date=target_date)
    if not candidates:
        return []
    reranker = get_reranker()
    pairs = [(query, row[4]) for row in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [(*row, score) for score, row in ranked[:limit]]

def _fill_budget(seeds, ranked, char_budget):
    # a seedek változatlanul elöl, utána a rangsor szakaszonként 1 chunkkal (az első előfordulás a legjobb pontú).
    # Egész chunk vagy semmi: ami nem fér a build_context-hosszba, kimarad, és a következő jelölt jön (kg_rag emit).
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
    scores = get_reranker().predict([(query, row[4]) for row in candidates])
    ranked = [(*row, score) for score, row in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)]
    rows, stats = _fill_budget(seeds, ranked, char_budget)
    stats["candidates"] = len(candidates)
    return rows, stats

def search_mmr(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, lambda_param=0.7, target_date=None):
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=limit * 4, target_date=target_date)
    if not candidates:
        return []
    model = get_embedding_model()
    candidate_texts = [f"passage: {row[4]}" for row in candidates]
    candidate_embeddings = model.encode(candidate_texts, normalize_embeddings=True)

    selected_indices = []
    remaining = list(range(len(candidates)))

    while len(selected_indices) < limit and remaining:
        if not selected_indices:
            best = remaining[0]
        else:
            best = max(
                remaining,
                key=lambda i: lambda_param * candidates[i][5]
                - (1 - lambda_param) * max(
                    float(np.dot(candidate_embeddings[i], candidate_embeddings[j]))
                    for j in selected_indices
                )
            )
        selected_indices.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected_indices]

def search_graphrag(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    import graph_rag

    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)

    if not seeds:
        return [], {"used": False, "fallback_rerank": False, "reason": "nincs seed"}

    seed_chars = sum(len(r[4]) for r in seeds)
    maps = graph_rag._law_maps(cursor)
    seed_nodes = graph_rag.resolve_seed_nodes(cursor, seeds, maps=maps)
    neighbours, gstats = graph_rag.expand_neighbours(cursor, seed_nodes, target_date=target_date, hops=GRAPH_HOPS, max_neighbours=GRAPH_MAX_NEIGHBOURS, maps=maps)

    gstats["seed_chars"] = seed_chars
    if not neighbours:
        gstats.update({"used": False, "fallback_rerank": True})
        return seeds, gstats

    remainder = max(0, CONTEXT_CHAR_BUDGET - seed_chars)
    rows, bstats = graph_rag.fetch_neighbour_texts(cursor, neighbours, target_date=target_date, char_budget=remainder)
    gstats.update(bstats)
    gstats.update({"used": bool(rows), "fallback_rerank": not rows})

    return seeds + rows, gstats

def search_kg(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, kg_variant=None):
    # tudásgráf-mód: rerank seedek + fogalom-alapú bővítés (kg_rag.py); a tuple-szerződés változatlan
    import kg_rag

    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"used": False, "fallback_rerank": False, "reason": "nincs seed"}

    seed_chars = sum(len(r[4]) for r in seeds)
    budget = max(0, min(kg_rag.KG_CHAR_BUDGET, CONTEXT_CHAR_BUDGET - seed_chars))
    rows, kstats = kg_rag.search_kg(cursor, query, embedding, seeds, law_filter=law_filter,
                                    target_date=target_date, char_budget=budget, variant=kg_variant)
    kstats["seed_chars"] = seed_chars
    return seeds + rows, kstats

def retrieve(cursor, query_embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, search_mode=SEARCH_MODE, kg_variant=None,
             char_budget=None):
    # kg_variant: a kg mód ablációs változata (kg_rag.KG_VARIANT_TYPES), a többi módra nem hat
    # char_budget: csak a rerank_budget módra hat, None esetén CONTEXT_CHAR_BUDGET
    if search_mode == "dense":
        return search_dense(cursor, query_embedding, law_filter=law_filter, limit=limit, target_date=target_date), None
    elif search_mode == "hybrid":
        return search_hybrid(cursor, query_embedding, query, law_filter=law_filter, limit=limit, target_date=target_date), None
    elif search_mode == "rerank":
        return search_rerank(cursor, query_embedding, query, law_filter=law_filter, limit=limit, target_date=target_date), None
    elif search_mode == "mmr":
        return search_mmr(cursor, query_embedding, query, law_filter=law_filter, limit=limit, target_date=target_date), None
    elif search_mode == "graphrag":
        return search_graphrag(cursor, query_embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    elif search_mode == "kg":
        return search_kg(cursor, query_embedding, query, law_filter=law_filter, limit=limit, target_date=target_date, kg_variant=kg_variant)
    elif search_mode == "rerank_budget":
        budget = CONTEXT_CHAR_BUDGET if char_budget is None else char_budget
        return search_rerank_budget(cursor, query_embedding, query, law_filter=law_filter, limit=limit,
                                    target_date=target_date, char_budget=budget)
    else:
        if search_mode not in ("dense", None):
            raise ValueError(f"ismeretlen keresési mód: {search_mode}")
        return search_dense(cursor, query_embedding, law_filter=law_filter, limit=limit, target_date=target_date), None

def retrieve_sources(query, target_date=None, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None, kg_variant=None,
                     char_budget=None):
    # a generálás előtti rész (keresés, küszöb-gárda, forráslista); az ask_structured, az
    # ask_structured_stream és az evaluate_batch --phase retrieve ugyanezt használja, így a retrieval-metrika azonos
    import time, datetime

    if target_date is None:
        target_date = datetime.date.today()

    law_filter = law_filter_override if law_filter_override is not None else detect_law_filter(query)
    model = get_embedding_model()
    query_embedding = model.encode(f"query: {query}", normalize_embeddings=True).tolist()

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

    best_sim = max((float(r[5]) for r in results if len(r) > 5 and r[5] is not None), default=None)
    if best_sim is None or best_sim < MIN_SIMILARITY:
        out["guard"] = "min_similarity"
        return out

    seen_sources = set()
    for row in results:
        short_name, valid_from, valid_to, section_number = row[0], row[1], row[2], row[3]
        chunk_text = row[4]
        similarity = float(row[5]) if len(row) > 5 and row[5] is not None else None
        identifier = (short_name, section_number, valid_from)
        if identifier not in seen_sources:
            seen_sources.add(identifier)
            valid_to_str = valid_to.strftime("%Y.%m.%d") if valid_to else "Visszavonásig"
            out["sources"].append({
                "law_name": short_name,
                "paragraph": section_number,
                "valid_from": valid_from.strftime("%Y.%m.%d"),
                "valid_to": valid_to_str,
                "year": valid_from.year,
                "chunk_text": chunk_text,
                "similarity": round(similarity, 3) if similarity is not None else None
            })
    return out

def ask_structured(query, target_date=None, run_validation=False, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None, kg_variant=None,
                   char_budget=None):
    import time

    r = retrieve_sources(query, target_date=target_date, search_mode=search_mode, limit=limit,
                         law_filter_override=law_filter_override, kg_variant=kg_variant, char_budget=char_budget)
    # a "context" a generátornak ténylegesen átadott szöveg; a kiértékelés (bíró, NLI) ezt kapja
    if r["guard"] == "no_results":
        return {"answer": "Nem találtam releváns szakaszt a megadott időpontban és feltételekkel.", "sources": [], "stats": None, "triad": None, "context": ""}
    if r["guard"] == "min_similarity":
        return {"answer": "A megadott forrásokban nem találtam választ.", "sources": [], "stats": None, "triad": None, "context": ""}

    results, graph_stats, search_time, sources = r["results"], r["graph_stats"], r["search_time"], r["sources"]
    context = build_context(results)

    gen_start = time.time()
    answer = generate(query, context)
    gen_time = time.time() - gen_start

    triad_scores = None
    if run_validation:
        from validator import validate
        triad_scores = validate(query, context, answer)

    stats = {
        "search_time": search_time,
        "chunks_processed": len(results),
        "generation_time": gen_time,
        "search_mode": search_mode,
        "graph": graph_stats
    }

    return {
        "answer": answer,
        "sources": sources,
        "stats": stats,
        "triad": triad_scores,
        "context": context
    }

def ask_structured_stream(query, target_date=None, run_validation=False, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None):
    import time

    r = retrieve_sources(query, target_date=target_date, search_mode=search_mode, limit=limit,
                         law_filter_override=law_filter_override)
    if r["guard"]:
        answer = ("Nem találtam releváns szakaszt a megadott időpontban és feltételekkel." if r["guard"] == "no_results"
                  else "A megadott forrásokban nem találtam választ.")
        yield {"type": "done", "answer": answer, "sources": [], "stats": None, "triad": None,
               "generation_time": 0.0, "ttft": None}
        return

    results, sources = r["results"], r["sources"]
    context = build_context(results)
    stats = {
        "search_time": r["search_time"],
        "chunks_processed": len(results),
        "search_mode": search_mode,
        "graph": r["graph_stats"]
    }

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
    gen_time = time.time() - gen_start
    stats["generation_time"] = gen_time

    triad_scores = None
    if run_validation:
        from validator import validate
        triad_scores = validate(query, context, answer)

    yield {"type": "done", "answer": answer, "sources": sources, "stats": stats,
           "triad": triad_scores, "generation_time": gen_time, "ttft": ttft}

def _context_part(row):
    short_name, valid_from, valid_to, section_number, chunk_text = row[:5]
    valid_to_str = valid_to.strftime("%Y.%m.%d") if valid_to else "Visszavonásig"
    return f"[{short_name} | {section_number} | Hatályos: {valid_from.strftime('%Y.%m.%d')} - {valid_to_str}]\n{chunk_text}"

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

def generate(query, context):

    prompt = _build_prompt(query, context)
    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": _GEN_OPTIONS
            },
            timeout=200
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return f"Hiba: Nem sikerült csatlakozni az Ollama-hoz ({OLLAMA_HOST}). Ellenőrizd hogy fut-e az Ollama."
    except Exception as e:
        return f"Hiba: {e}"

def generate_stream(query, context):

    prompt = _build_prompt(query, context)
    try:
        import json as _json
        with requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": True,
                "options": _GEN_OPTIONS
            },
            stream=True,
            timeout=200
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data = _json.loads(line)
                chunk = data.get("response", "")
                if chunk:
                    yield chunk
                if data.get("done"):
                    break
    except requests.exceptions.ConnectionError:
        yield f"Hiba: Nem sikerült csatlakozni az Ollama-hoz ({OLLAMA_HOST}). Ellenőrizd hogy fut-e az Ollama."
    except Exception as e:
        yield f"Hiba: {e}"

def ask(query):
    print(f"\n{'=' * 60}")
    print(f"Kérdés: {query}")
    print(f"Keresési mód: {SEARCH_MODE.upper()}")
    print(f"{'=' * 60}")

    law_filter = detect_law_filter(query)
    if law_filter:
        print(f"Törvény szűrő: {law_filter}")
    else:
        print(f"Törvény szűrő: nincs (mindkét törvényben keres)")

    model = get_embedding_model()
    query_embedding = model.encode(f"query: {query}", normalize_embeddings=True).tolist()

    conn = psycopg2.connect(DB_URL)
    cursor = conn.cursor()
    results, graph_stats = retrieve(cursor, query_embedding, query, law_filter, search_mode=SEARCH_MODE)

    if not results:
        print("Nem találtam releváns szakaszt az adatbázisban.")
        cursor.close()
        conn.close()
        return

    context = build_context(results)

    print("\nForrások:")
    seen_sources = set()
    for row in results:
        short_name, valid_from, valid_to, section_number = row[0], row[1], row[2], row[3]
        similarity = row[5] if len(row) > 5 else row[-1]
        identifier = (short_name, section_number, valid_from)
        if identifier not in seen_sources:
            seen_sources.add(identifier)
            valid_to_str = valid_to.strftime("%Y.%m.%d") if valid_to else "Visszavonásig"
            # a gráfból behúzott szomszédoknak nincs koszinusz-hasonlósága (similarity=None)
            sim_str = f"{float(similarity):.3f}" if similarity is not None else "  gráf"
            print(f"  {sim_str} | {short_name} — {section_number} ({valid_from.strftime('%Y.%m.%d')} - {valid_to_str})")

    if graph_stats:
        print(f"\nGráf: {graph_stats}")

    print("\nVálasz generálása...")
    answer = generate(query, context)
    print(f"\nVÁLASZ:\n{answer}")

    if SHOW_VALIDATION:
        from validator import validate
        scores = validate(query, context, answer)
        def fmt(v):
            return "Hiba" if v is None else f"{v:.2f}"
        print(f"\nRAG TRIAD Validáció:")
        print(f"  Context Relevance:  {fmt(scores['context_relevance'])} — mennyire releváns a visszakeresett szöveg")
        print(f"  Groundedness:       {fmt(scores['groundedness'])} — a válasz a forrásból következik-e")
        print(f"  Answer Relevance:   {fmt(scores['answer_relevance'])} — megválaszolja-e a kérdést")
        ervenyes = [v for v in scores.values() if v is not None]
        if ervenyes:
            print(f"  Átlag:              {sum(ervenyes) / len(ervenyes):.2f}  (n={len(ervenyes)}, hibás mérések kihagyva)")
        else:
            print(f"  Átlag:              nincs érvényes mérés (minden mérő hibázott)")

    cursor.close()
    conn.close()

def _self_test():
    # a rerank_budget kitöltése DB és modell nélkül: seedek elöl, szakaszonként 1 chunk, egész chunk vagy semmi
    import datetime
    d = datetime.date(2026, 1, 1)
    def row(sec, text, sim, ce):
        return ("ÁFA törvény", d, None, sec, text, sim, ce)
    seeds = [row("1. §", "a" * 100, 0.90, 5.0), row("1. §", "b" * 100, 0.89, 4.0), row("2. §", "c" * 100, 0.88, 3.0)]
    ranked = [row("1. §", "a" * 100, 0.90, 5.0), row("3. §", "d" * 300, 0.85, 2.5), row("3. §", "e" * 50, 0.86, 2.0),
              row("4. §", "f" * 2000, 0.84, 1.5), row("5. §", "g" * 100, 0.83, 1.0)]
    budget = len(build_context(seeds + [ranked[1], ranked[4]])) + 10
    rows, st = _fill_budget(seeds, ranked, budget)
    assert rows[:3] == seeds, "a seedek változatlanul elöl"
    assert [r[3] for r in rows[3:]] == ["3. §", "5. §"], [r[3] for r in rows]   # 3. § egyszer, 4. § nem fér be
    assert rows[3][4] == "d" * 300, "a szakasz legjobb pontú chunkja"
    assert st["chars_used"] == len(build_context(rows)) <= budget, st
    assert st["dropped_budget"] == 1 and not st["exhausted"] and st["sections"] == 4, st
    assert all(r[5] is not None for r in rows), "a gárda a dense similarity-t olvassa"
    rows, st = _fill_budget(seeds, ranked, 10)
    assert rows == seeds and st["seed_over_budget"] and st["added"] == 0, st
    rows, st = _fill_budget(seeds, ranked[:3], 10 ** 6)
    assert st["exhausted"] and st["added"] == 1, st
    print("rag önteszt (rerank_budget kitöltés): OK")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        _self_test()
        sys.exit(0)
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Kérdés: ").strip()
        if not query:
            print("Nem adtál meg kérdést.")
            sys.exit(0)

    ask(query)