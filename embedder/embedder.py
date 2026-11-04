import os
import psycopg2
import torch
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

# MODEL_NAME = "BAAI/bge-m3"
# BATCH_SIZE = 32
MODEL_NAME = "intfloat/multilingual-e5-large"
BATCH_SIZE = 64

def get_device():
    if torch.cuda.is_available():
        print(f"GPU elérhető: {torch.cuda.get_device_name(0)}")
        return "cuda"
    print("GPU nem elérhető, CPU-n fut (lassabb)")
    return "cpu"

def run_embedding(dry_run: bool = True):
    # feltölti az embedding vektorokat a document_chunks táblába
    # csak azokat a chunkokat dolgozza fel, amelyekhez még nincs vektor (embedding IS NULL)
    # így újrafuttatás esetén csak az új chunkokat vektorizálja
    # args:
    # dry_run: ha True, csak az első batch-et dolgozza fel és megmutatja az eredményt, nem menti el

    device = get_device()

    print(f"Modell betöltése: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    print("Modell betöltve.")

    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        # újrahasznosítás: ugyanaz a chunk_text (pl. változatlan szakasz egy másik verzióban) ugyanazt a
        # vektort kapja, amit már kódoltunk; a vektor csak a chunk_text-től függ
        reuse_src = """(SELECT DISTINCT ON (chunk_text) chunk_text, embedding FROM document_chunks
                        WHERE embedding IS NOT NULL ORDER BY chunk_text, id) s"""
        reuse_cond = "t.embedding IS NULL AND t.chunk_text = s.chunk_text"
        if dry_run:
            cursor.execute(f"SELECT count(*) FROM document_chunks t, {reuse_src} WHERE {reuse_cond};")
            print(f"Átvehető embedding (azonos chunk_text): {cursor.fetchone()[0]}")
        else:
            cursor.execute(f"UPDATE document_chunks t SET embedding = s.embedding FROM {reuse_src} WHERE {reuse_cond};")
            print(f"Átvett embedding (azonos chunk_text): {cursor.rowcount}")
            conn.commit()

        # a még nem vektorizált chunkok; az azonos szövegűek egyszer kódolódnak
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

        if dry_run:
            # dry run módban csak az első batch-et dolgozza fel
            chunks = chunks[:BATCH_SIZE]
            print(f"DRY RUN: csak az első {len(chunks)} chunk feldolgozása.")

        processed = 0
        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[batch_start:batch_start + BATCH_SIZE]
            ids = [row[1] for row in batch]

            # e5-large: indexeléskor "passage: ", lekérdezéskor "query: " előtag
            texts = [f"passage: {row[0]}" for row in batch]

            embeddings = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True  # cosine similarity-hez szükséges
            )

            if not dry_run:
                for chunk_ids, embedding in zip(ids, embeddings):
                    cursor.execute("""
                        UPDATE document_chunks
                        SET embedding = %s
                        WHERE id = ANY(%s)
                    """, (embedding.tolist(), chunk_ids))
                conn.commit()

            processed += len(batch)
            pct = 100 * processed / total
            print(f"  [{processed}/{total}] {pct:.1f}% kész")

        print(f"\n{'=' * 60}")
        print(f"EREDMÉNY {'(DRY RUN - nincs mentés)' if dry_run else '(MENTVE)'}")
        print(f"{'=' * 60}")
        print(f"Feldolgozott egyedi szövegek: {processed}")
        print(f"Vektor dimenziók:     {embeddings.shape[1]}")

        if dry_run:
            print(f"\nDRY RUN módban futott. A vektorok NEM lettek mentve.")
            print(f"Az éles futtatáshoz: run_embedding(dry_run=False)")

    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    print("ÉLES futtatás - vektorok mentése:")
    run_embedding(dry_run=False)
