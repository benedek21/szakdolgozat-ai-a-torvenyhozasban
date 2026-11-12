import os
import json
import time
import datetime
from functools import lru_cache

import requests
import psycopg2
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
RERANK_MODEL    = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
_RERANK_MAX_LENGTHS = {"BAAI/bge-reranker-v2-m3": 1024}
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "0")) or _RERANK_MAX_LENGTHS.get(RERANK_MODEL)
LLM_MODEL     = "gemma3:4b"

# a Hugging Face-modellek
MODEL_REVISIONS = {
    "intfloat/multilingual-e5-large": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli": "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
}

RETRIEVAL_LIMIT = 5

SEED_PER_SECTION = int(os.getenv("SEED_PER_SECTION", "3"))
SEED_POOL = 30              # a seed-lépés ennyi sűrű találatból indul
SEED_WHOLE_CHARS = 1500     # SEED_PER_SECTION = 3: eddig a hosszig megy a teljes szakasz a kontextusba
IVFFLAT_PROBES = 100
MIN_SIMILARITY  = 0.78      # küszöb ez alatt nem generálunk

# GRAPHRAG paraméterek
GRAPH_HOPS = 1
GRAPH_MAX_NEIGHBOURS = 8
CONTEXT_CHAR_BUDGET = 16800

RERANK_BUDGET_CANDIDATES = 100

GUARD_ANSWERS = {"no_results": "Nem találtam releváns szakaszt a megadott időpontban és feltételekkel.",
                 "min_similarity": "A megadott forrásokban nem találtam választ."}

# verziónkénti hatályosság: a valid_to a következő verzió valid_from-ja előtti nap
VERSION_DATES = """version_dates AS (
            SELECT id AS version_id, law_id, valid_from,
                (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        )"""

# lazy loading: a modellek csak az első híváskor töltődnek be
@lru_cache(maxsize=None)
def get_embedding_model():
    """Az e5-large embedding-modell (CPU), az első híváskor töltődik be, utána gyorsítótárból jön."""
    print(f"Embedding modell betöltése: {EMBEDDING_MODEL} (device=cpu)")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu", revision=MODEL_REVISIONS.get(EMBEDDING_MODEL))
    print("Embedding modell betöltve.")
    return model

@lru_cache(maxsize=None)
def get_reranker():
    """A cross-encoder reranker (CPU, ``RERANK_MAX_LENGTH``), az első híváskor töltődik be, utána gyorsítótárból jön."""
    print(f"Reranker modell betöltése: {RERANK_MODEL} (device=cpu, max_length={RERANK_MAX_LENGTH or 'alap'})")
    model = CrossEncoder(RERANK_MODEL, device="cpu", max_length=RERANK_MAX_LENGTH, revision=MODEL_REVISIONS.get(RERANK_MODEL))
    print("Reranker modell betöltve.")
    return model

def detect_law_filter(query: str):
    """A kérdésben említett törvény: ``"AFA"``, ``"SZJA"`` vagy ``None``.

    Ha a kérdés mindkettőt vagy egyiket sem említi, nincs szűrés (``None``).
    """
    query_lower = query.lower()
    afa = any(w in query_lower for w in ["áfa", "általános forgalmi", "forgalmi adó", "áfá"])
    szja = any(w in query_lower for w in ["szja", "személyi jövedelemadó", "jövedelemadó", "személyi"])
    # ha a kérdés mindkét törvényt említi, nincs szűrés
    return None if afa == szja else "AFA" if afa else "SZJA"

def search_dense(cursor, embedding, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    """Sűrű vektoros keresés a ``target_date`` napon hatályos chunkok között.

    Visszatérés: legfeljebb ``limit`` sor ``(short_name, valid_from, valid_to, section_number, chunk_text, similarity)`` alakban, hasonlóság szerint csökkenő sorrendben.
    """
    cursor.execute("SELECT '[1]'::vector;")        # betölti a pgvectort, különben a SET nem ismeri az ivfflat.probes-t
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

def _rerank(query, candidates):
    """A jelölteket a cross-encoder pontja szerint rendezi; a pont 7. elemként a sor végére kerül."""
    scores = get_reranker().predict([(query, row[4]) for row in candidates],batch_size=4)
    return [(*row, score) for score, row in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)]

def search_rerank(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    """A közös seed-lépés: sűrű keresés, majd rerank (minden keresési mód ebből indul).

    A sűrű top-``SEED_POOL`` első ``limit*3`` szakaszának chunkjait pontozza a reranker; ``SEED_PER_SECTION``
    szerint szakaszonként egy vagy több chunk marad, ``limit`` szakaszig. ``SEED_PER_SECTION = 3`` esetén a rövid
    szakaszok egészben kerülnek a kontextusba (``_whole_sections``).
    """
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=SEED_POOL if SEED_PER_SECTION else limit * 3, target_date=target_date)
    if not candidates:
        return []
    if not SEED_PER_SECTION:
        return _rerank(query, candidates)[:limit]
    # a sűrű sorrend első limit*3 szakaszának chunkjait pontozza a reranker
    keep = set(list(dict.fromkeys((row[0], row[3]) for row in candidates))[:limit * 3])
    out, secs = [], set()
    for i, row in enumerate(_rerank(query, [row for row in candidates if (row[0], row[3]) in keep])):
        sec = (row[0], row[3])
        if (SEED_PER_SECTION >= 2 and i < limit) or (sec not in secs and len(secs) < limit):
            out.append(row)
            secs.add(sec)
    return _whole_sections(cursor, out, target_date) if SEED_PER_SECTION == 3 else out

def _whole_sections(cursor, rows, target_date):
    """A legfeljebb ``SEED_WHOLE_CHARS`` hosszú szakaszok chunksorait a szakasz teljes szövegére cseréli.

    A chunkoló a felsorolást pontonként darabolja, egy pont önmagában nem értelmezhető. A sor a szakasz legjobb
    chunkjának helyére kerül, annak reranker-pontjával; a hasonlóság a szakasz chunkjainak maximuma.
    """
    d = target_date or datetime.date.today()
    cursor.execute(f"""
        WITH {VERSION_DATES}
        SELECT l.short_name, ls.section_number, ls.content
        FROM law_sections ls
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        JOIN laws l ON lv.law_id = l.id
        WHERE (l.short_name, ls.section_number) IN (SELECT * FROM unnest(%s::text[], %s::text[]))
          AND lv.valid_from <= %s::date
          AND (vd.valid_to IS NULL OR vd.valid_to >= %s::date)
          AND length(ls.content) <= %s;
    """, ([r[0] for r in rows], [r[3] for r in rows], d, d, SEED_WHOLE_CHARS))
    whole = {(name, sec): content for name, sec, content in cursor.fetchall()}
    out, done = [], set()
    for r in rows:
        key = (r[0], r[3])
        if key not in whole:
            out.append(r)
        elif key not in done:       # a szakasz legjobb chunkjának helyén; a hasonlóság a szakasz chunkjainak maximuma (MIN_SIMILARITY-gárda)
            sim = max(x[5] for x in rows if (x[0], x[3]) == key)
            out.append((*r[:4], r[4].split("\n", 1)[0] + "\n" + whole[key], sim, *r[6:]))
            done.add(key)
    return out

def _fill_budget(seeds, ranked, char_budget):
    """A seedek után a rangsor szerinti további szakaszokat ad hozzá, amíg a ``char_budget`` keret engedi.

    Visszatérés: ``(sorok, stats)``; a stats a felhasznált és az eldobott karaktereket, szakaszokat írja le.
    """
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
             "exhausted": dropped == 0}
    return rows, stats

def search_rerank_budget(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, char_budget=CONTEXT_CHAR_BUDGET):
    """Kontrollmód: a rerank seedjei, a kontextus feltöltve a megadott karakterkeretig (gráf nélkül)."""
    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"char_budget": char_budget, "chars_used": 0, "candidates": 0, "sections": 0, "reason": "nincs seed"}
    candidates = search_dense(cursor, embedding, law_filter=law_filter, limit=RERANK_BUDGET_CANDIDATES, target_date=target_date)
    rows, stats = _fill_budget(seeds, _rerank(query, candidates), char_budget)
    stats["candidates"] = len(candidates)
    return rows, stats

def search_graphrag(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None):
    """Hivatkozási-gráfos keresés: a seed-szakaszokból a ``section_references`` élein bővít.

    Visszatérés: ``(sorok, gráfstatisztika)``; ha nincs szomszéd, a seedekkel tér vissza (visszaesés rerankra).
    """
    import graph_rag

    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"used": False, "fallback_rerank": False, "reason": "nincs seed"}

    seed_chars = sum(len(r[4]) for r in seeds)
    maps = graph_rag._law_maps(cursor)
    seed_nodes = graph_rag.resolve_seed_nodes(seeds, maps)
    neighbours, gstats = graph_rag.expand_neighbours(cursor, seed_nodes, target_date, GRAPH_HOPS, GRAPH_MAX_NEIGHBOURS, maps)
    gstats["seed_chars"] = seed_chars
    if not neighbours:
        gstats.update({"used": False, "fallback_rerank": True})
        return seeds, gstats

    rows, bstats = graph_rag.fetch_neighbour_texts(cursor, neighbours, target_date, max(0, CONTEXT_CHAR_BUDGET - seed_chars))
    gstats.update(bstats)
    gstats["nodes"], gstats["edges"] = graph_rag.subgraph(seed_nodes, rows, gstats.get("edges", []), maps)
    gstats.update({"used": bool(rows), "fallback_rerank": not rows})
    return seeds + rows, gstats

def search_kg(cursor, embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, kg_variant=None):
    """Tudásgráfos keresés: a seedek után a ``kg.search`` jelöltjei és segédsorai jönnek.

    A gráf legfeljebb ``KG_CHAR_BUDGET`` karaktert adhat, a teljes kontextus ``CONTEXT_CHAR_BUDGET`` alatt marad.
    A ``merge`` ablációban a seedek és a gráfszakaszok közös cross-encoder-rangsorba kerülnek.
    """
    from kg import search as kg_search

    seeds = search_rerank(cursor, embedding, query, law_filter=law_filter, limit=limit, target_date=target_date)
    if not seeds:
        return [], {"used": False, "fallback_rerank": False, "reason": "nincs seed"}

    seed_chars = sum(len(r[4]) for r in seeds)
    budget = max(0, min(kg_search.KG_CHAR_BUDGET, CONTEXT_CHAR_BUDGET - seed_chars))
    rows, kstats = kg_search.search_kg(cursor, query, embedding, seeds, law_filter=law_filter, target_date=target_date, char_budget=budget, variant=kg_variant)
    kstats["seed_chars"] = seed_chars
    n = kstats.get("neighbours_kept", 0)        # a rows első n sora gráfból jött szakasz, utána a segédsorok
    kstats["merged"] = bool(n) and kg_search.variant_switches(kg_variant)["merge"]
    if kstats["merged"]:
        # közös rangsor: a gráfból jött szakaszokat ugyanaz a cross-encoder pontozza, mint a seedeket
        return sorted(seeds + _rerank(query, rows[:n]), key=lambda r: -r[6]) + rows[n:], kstats
    return seeds + rows, kstats

def retrieve(cursor, query_embedding, query, law_filter=None, limit=RETRIEVAL_LIMIT, target_date=None, search_mode="rerank", kg_variant=None, char_budget=None):
    """Keresés a megadott módban (``dense``, ``rerank``, ``graphrag``, ``kg``, ``rerank_budget``).

    Visszatérés: ``(sorok, stats | None)``; egy sor ``(short_name, valid_from, valid_to, section_number, chunk_text, similarity)``, a rerank 7. elemként a pontot fűzi hozzá, a gráfból jött
    sor ``similarity`` értéke ``None``.
    """
    kw = {"law_filter": law_filter, "limit": limit, "target_date": target_date}
    if search_mode == "dense":
        return search_dense(cursor, query_embedding, **kw), None
    if search_mode == "rerank":
        return search_rerank(cursor, query_embedding, query, **kw), None
    if search_mode == "graphrag":
        return search_graphrag(cursor, query_embedding, query, **kw)
    if search_mode == "kg":
        return search_kg(cursor, query_embedding, query, kg_variant=kg_variant, **kw)
    if search_mode == "rerank_budget":
        return search_rerank_budget(cursor, query_embedding, query, **kw, char_budget=CONTEXT_CHAR_BUDGET if char_budget is None else char_budget)
    raise ValueError(f"ismeretlen keresési mód: {search_mode}")

def _date(d):
    """A dátum ``ÉÉÉÉ.HH.NN`` alakban; ``None`` esetén ``Visszavonásig``."""
    return d.strftime("%Y.%m.%d") if d else "Visszavonásig"

def retrieve_sources(query, target_date=None, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None, kg_variant=None, char_budget=None):
    """Teljes visszakeresés egy kérdésre: törvényszűrő, kérdés-embedding, keresés és gárdák.

    Visszatérés: szótár ``results``, ``sources``, ``graph_stats``, ``search_time`` és ``guard`` kulcsokkal; a
    ``guard`` ``no_results`` vagy ``min_similarity``, ha nem szabad generálni.
    """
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
    """A felületnek és a mérésnek szóló statisztika: keresési idő, sorok száma, mód, gráfadatok."""
    stats = {"search_time": r["search_time"], "chunks_processed": len(r["results"])}
    if generation_time is not None:
        stats["generation_time"] = generation_time
    return {**stats, "search_mode": search_mode, "graph": r["graph_stats"]}

def ask_structured(query, target_date=None, run_validation=False, search_mode="rerank", limit=RETRIEVAL_LIMIT, law_filter_override=None, kg_variant=None,
                   char_budget=None):
    """Kérdés megválaszolása egy lépésben: visszakeresés, generálás, opcionálisan RAG-triád.

    Visszatérés: szótár ``answer``, ``sources``, ``stats``, ``triad`` és ``context`` kulcsokkal; gárda esetén a
    rögzített gárdaválasz.
    """
    r = retrieve_sources(query, target_date=target_date, search_mode=search_mode, limit=limit,
                         law_filter_override=law_filter_override, kg_variant=kg_variant, char_budget=char_budget)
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
    """Mint az ``ask_structured``, de eseményeket ad: ``sources``, ``token`` (szövegdarab), végül ``done``.

    A ``done`` esemény a teljes választ, a statisztikát, a triádot, a generálási időt és az első token idejét viszi.
    """
    r = retrieve_sources(query, target_date=target_date, search_mode=search_mode, limit=limit, law_filter_override=law_filter_override)
    if r["guard"]:
        yield {"type": "done", "answer": GUARD_ANSWERS[r["guard"]], "sources": [], "stats": None, "triad": None, "generation_time": 0.0, "ttft": None}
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
    yield {"type": "done", "answer": answer, "sources": sources, "stats": stats, "triad": triad_scores, "generation_time": gen_time, "ttft": ttft}

def _context_part(row):
    """Egy sor kontextusblokkja: ``[törvény | szakasz | Hatályos: tól - ig]`` fejléc és a szöveg."""
    short_name, valid_from, valid_to, section_number, chunk_text = row[:5]
    return f"[{short_name} | {section_number} | Hatályos: {_date(valid_from)} - {_date(valid_to)}]\n{chunk_text}"

def build_context(results):
    """A sorokból összeállított kontextus, blokkonként üres sorral elválasztva."""
    return "\n\n".join(_context_part(row) for row in results)

def _build_prompt(query, context):
    """A generátor promptja: a forrásszövegek, a válaszadás szabályai és a kérdés."""
    return f"""FORRÁSSZÖVEGEK:
{context}

Te egy magyar adójogi asszisztens vagy. Kizárólag a fenti forrásszövegek alapján válaszolj a kérdésre,
folyó szöveggel, felsorolás nélkül.
- A kérdés minden részére válaszolj, a forrásban szereplő összeggel, mértékkel vagy határidővel.
- Csak azt írd le, ami a kérdés megválaszolásához kell; a kérdéshez nem tartozó forrásokat hagyd figyelmen kívül.
- Minden állítás után zárójelben nevezd meg a forrás szakaszát, például (ÁFA törvény 188. §).
- A [Fogalom], [Számszerű tény], [Kapcsolat] és [Időbeli változás] kezdetű sorok a megjelölt szakaszból kiemelt adatok, ugyanúgy hivatkozhatsz rájuk.
- Záró vagy átmeneti rendelkezést, illetve korábbi évre szóló szabályt csak akkor használj, ha a kérdés arra az időszakra vonatkozik.
- Ha a források nem tartalmazzák a választ, ezt mondd meg, és ne találgass.
- A válaszban ne használj szögletes zárójelet.

KÉRDÉS: {query}

VÁLASZ:"""

_GEN_OPTIONS = {"temperature": 0.1, "num_predict": 1024, "num_ctx": 8192}

def _ollama_post(query, context, stream):
    """Generálási kérés az Ollamának (``LLM_MODEL``, ``_GEN_OPTIONS``), streamelve vagy egyben."""
    return requests.post(f"{OLLAMA_HOST}/api/generate", stream=stream, timeout=200,
                         json={"model": LLM_MODEL, "prompt": _build_prompt(query, context), "stream": stream,
                               "options": _GEN_OPTIONS})

def _ollama_error(e):
    """Olvasható hibaüzenet az Ollama-hívás kivételéből (a kapcsolódási hibát külön jelzi)."""
    if isinstance(e, requests.exceptions.ConnectionError):
        return f"Hiba: Nem sikerült csatlakozni az Ollama-hoz ({OLLAMA_HOST}). Ellenőrizd hogy fut-e az Ollama."
    return f"Hiba: {e}"

def generate(query, context):
    """A válasz egyben; hiba esetén a hibaüzenet szövege."""
    try:
        response = _ollama_post(query, context, stream=False)
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception as e:
        return _ollama_error(e)

def generate_stream(query, context):
    """A válasz szövegdarabonként; hiba esetén egyetlen hibaüzenet."""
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
