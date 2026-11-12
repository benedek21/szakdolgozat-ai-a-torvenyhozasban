import os
import psycopg2
import torch
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

from rag import MODEL_REVISIONS

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 64

def get_device():
    """``cuda``, ha van GPU, különben ``cpu``; a választást kiírja."""
    if torch.cuda.is_available():
        print(f"GPU elérhető: {torch.cuda.get_device_name(0)}")
        return "cuda"
    print("GPU nem elérhető, CPU-n fut (lassabb)")
    return "cpu"

def run_embedding():
    """Feltölti az embedding-vektorokat a ``document_chunks`` táblába.

    Csak a vektor nélküli chunkokat dolgozza fel. Előbb átveszi a vektort a szó szerint azonos szövegű, már
    vektorizált chunktól, a maradékot szövegenként egyszer kódolja (``passage:`` előtaggal, normalizálva).
    """
    device = get_device()

    print(f"Modell betöltése: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device, revision=MODEL_REVISIONS.get(MODEL_NAME))
    print("Modell betöltve.")

    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE document_chunks t SET embedding = s.embedding
            FROM (SELECT DISTINCT ON (chunk_text) chunk_text, embedding FROM document_chunks
                  WHERE embedding IS NOT NULL ORDER BY chunk_text, id) s
            WHERE t.embedding IS NULL AND t.chunk_text = s.chunk_text;
        """)
        print(f"Átvett embedding (azonos chunk_text): {cursor.rowcount}")
        conn.commit()

        cursor.execute("""
            SELECT chunk_text, array_agg(id ORDER BY id)
            FROM document_chunks
            WHERE embedding IS NULL
            GROUP BY chunk_text
            ORDER BY min(id);
        """)
        chunks = cursor.fetchall()
        total = len(chunks)
        print(f"\nVektorizálandó egyedi szövegek: {total} ({sum(len(r[1]) for r in chunks)} chunk)")

        if total == 0:
            print("Nincs vektorizálandó chunk.")
            return

        processed = 0
        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[batch_start:batch_start + BATCH_SIZE]
            # normalize_embeddings: a cosine similarity-hez szükséges
            embeddings = model.encode([f"passage: {row[0]}" for row in batch], batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True)
            for (_text, chunk_ids), embedding in zip(batch, embeddings):
                cursor.execute("UPDATE document_chunks SET embedding = %s WHERE id = ANY(%s)", (embedding.tolist(), chunk_ids))
            conn.commit()
            processed += len(batch)
            print(f"  [{processed}/{total}] {100 * processed / total:.1f}% kész")

        print(f"\nFeldolgozott egyedi szövegek: {processed}, vektor dimenziók: {embeddings.shape[1]}")

    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    run_embedding()
