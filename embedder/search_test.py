from sentence_transformers import SentenceTransformer, CrossEncoder
import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

# --- BEÁLLÍTÁSOK ---
query  = "Hogyan kell meghatározni az adó alapját termékértékesítésnél?"
limit  = 5
SEARCH_MODE = "dense"   # "dense" / "hybrid" / "rerank" / "mmr"
# -------------------

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
RERANK_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# dense retrieval: tisztán vektoros cosine similarity alapú keresés
def search_dense(cursor, embedding, limit):
    cursor.execute("""
        WITH version_dates AS (
            SELECT id AS version_id, valid_from,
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
          AND lv.valid_from <= CURRENT_DATE
              AND (vd.valid_to IS NULL OR vd.valid_to >= CURRENT_DATE)
        ORDER BY dc.embedding <=> %s::vector
        LIMIT %s;
    """, (embedding, embedding, limit))
    return cursor.fetchall()

# hybrid search: vektoros + kulcsszavas keresés kombinálva
# a két pontszámot normalizálva összegzi, így mindkét módszer egyenlő súlyt kap
def search_hybrid(cursor, embedding, query, limit):
    # hybrid keresés: psycopg2 mogrify-kompatibilis named paraméterekkel
    # az embedding vektort stringgé alakítja 
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
    sql = f"""
        WITH version_dates AS (
            SELECT id AS version_id, valid_from,
                (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        ),
        vector_scores AS (
            SELECT dc.id,
                   1 - (dc.embedding <=> '{embedding_str}'::vector) AS vec_score
            FROM document_chunks dc
            JOIN law_sections ls ON dc.section_id = ls.id
            JOIN law_versions lv ON ls.version_id = lv.id
            WHERE dc.embedding IS NOT NULL
              AND lv.valid_from <= CURRENT_DATE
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
    cursor.execute(sql, (query, limit))
    return cursor.fetchall()

# rerank: először 3x annyi jelöltet kér le vektoros kereséssel,
# majd egy cross-encoder modell újrarangsorolja őket pontosabb relevancia alapján
def search_rerank(cursor, embedding, query, limit):
    candidates = search_dense(cursor, embedding, limit * 3)
    if not candidates:
        return []

    reranker = CrossEncoder(RERANK_MODEL)
    pairs = [(query, row[4]) for row in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [(*row, score) for score, row in ranked[:limit]]

# mmr: diverzitást biztosít a találatok között
# elkerüli hogy ugyanannak a szakasznak a különböző verziói töltsék meg a top találatokat
# lambda=0.7: 70% relevancia + 30% diverzitás
def search_mmr(cursor, embedding, query, limit, lambda_param=0.7):
    import numpy as np

    candidates = search_dense(cursor, embedding, limit * 4)
    if not candidates:
        return []

    # chunk szövegek vektorizálása a diverzitás számításhoz
    model = SentenceTransformer(EMBEDDING_MODEL)
    candidate_texts = [f"passage: {row[4]}" for row in candidates]
    candidate_embeddings = model.encode(candidate_texts, normalize_embeddings=True)
    query_emb = np.array(embedding, dtype=float)

    selected_indices = []
    remaining = list(range(len(candidates)))

    while len(selected_indices) < limit and remaining:
        if not selected_indices:
            # első körben a legjobb vektoros találatot vesszük
            best = remaining[0]
        else:
            # relevancia - diverzitás egyensúly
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

def format_results(results, mode):
    print(f"\nKérdés: {query}")
    print(f"Keresési mód: {mode.upper()}")
    print(f"{'=' * 60}")
 
    if not results:
        print("Nincs találat.")
        return

    for row in results:
        short_name, valid_from, valid_to, section_number, chunk_text = row[0], row[1], row[2], row[3], row[4]
        similarity = row[5] if len(row) > 5 else row[-1]
        valid_to_str = valid_to.strftime("%Y.%m.%d") if valid_to else "Visszavonásig"
        print(f"\nSimilarity: {float(similarity):.4f}")
        print(f"Törvény:    {short_name} — {section_number}")
        print(f"Hatályos:   {valid_from.strftime('%Y.%m.%d')} - {valid_to_str}")
        print(f"Szöveg:     {chunk_text}")
        print(f"{'-' * 60}")

# --- FŐPROGRAM ---
model = SentenceTransformer(EMBEDDING_MODEL)
query_embedding = model.encode(f"query: {query}", normalize_embeddings=True).tolist()
 
conn = psycopg2.connect(DB_URL)
cursor = conn.cursor()

if SEARCH_MODE == "dense":
    results = search_dense(cursor, query_embedding, limit)
elif SEARCH_MODE == "hybrid":
    results = search_hybrid(cursor, query_embedding, query, limit)
elif SEARCH_MODE == "rerank":
    results = search_rerank(cursor, query_embedding, query, limit)
elif SEARCH_MODE == "mmr":
    results = search_mmr(cursor, query_embedding, query, limit)
else:
    print(f"Ismeretlen keresési mód: {SEARCH_MODE}")
    results = []

format_results(results, SEARCH_MODE)

cursor.close()
conn.close()