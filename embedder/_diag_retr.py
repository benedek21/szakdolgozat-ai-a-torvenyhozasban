import sys
sys.path.append('/app/embedder')
import rag, psycopg2

q = "Mekkora az alanyi adomentesseg felso ertekhatara az AFA torveny szerint?"
model = rag.get_embedding_model()
emb = model.encode(f"query: {q}", normalize_embeddings=True).tolist()
conn = psycopg2.connect(rag.DB_URL)
cur = conn.cursor()

print("=== DENSE top-8 ===")
for row in rag.search_dense(cur, emb, law_filter="AFA", limit=8):
    sec, txt = row[3], row[4]
    has = "20 000 000" in txt or "20000000" in txt
    print(f"[{sec}] has20M={has} :: {txt[:120]}")

print("\n=== RERANK top-3 ===")
for row in rag.search_rerank(cur, emb, q, law_filter="AFA", limit=3):
    sec, txt = row[3], row[4]
    has = "20 000 000" in txt or "20000000" in txt
    print(f"[{sec}] has20M={has} :: {txt[:120]}")

cur.close()
conn.close()
