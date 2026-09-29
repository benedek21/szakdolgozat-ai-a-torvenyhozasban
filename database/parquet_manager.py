"""
parquet_manager.py – Denormalizált Parquet export / import / in-memory betöltés
================================================================================

Egyetlen tömörített Parquet fájlba menti a teljes vektorizált korpuszt
(laws + law_versions + law_sections + document_chunks JOIN-olva),
majd onnan visszatöltheti PostgreSQL-be, vagy közvetlenül memóriából
szolgálja ki a RAG keresést pgvector nélkül.

Használat (lokálisan, .env-ből olvassa a DB elérést):
    python database/parquet_manager.py export
    python database/parquet_manager.py import
    python database/parquet_manager.py import --file data/snapshots/corpus_20260929.parquet
    python database/parquet_manager.py info

Python API (in-memory RAG fallback):
    from database.parquet_manager import load_in_memory
    df, embeddings = load_in_memory()  # df: DataFrame, embeddings: np.ndarray (N x 1024)
"""

import os
import sys
import argparse
from datetime import datetime, date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

# .env betöltése – a projekt gyökeréből is működjön
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")

DB_URL = os.getenv("DATABASE_URL")
if DB_URL is None:
    # Lokális futtatás: összerakjuk a .env-ből
    _user = os.getenv("POSTGRES_USER")
    _pass = os.getenv("POSTGRES_PASSWORD")
    _db = os.getenv("POSTGRES_DB")
    if _user and _pass and _db:
        DB_URL = f"postgresql://{_user}:{_pass}@localhost:5432/{_db}"

SNAPSHOT_DIR = _project_root / "data" / "snapshots"
EMBEDDING_DIM = 1024
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

# A nagy JOIN lekérdezés ami denormalizálja az adatot
EXPORT_QUERY = """
    SELECT
        dc.id              AS chunk_id,
        dc.chunk_index,
        dc.metadata_text,
        dc.chunk_text,
        dc.token_count,
        dc.embedding::text AS embedding_text,

        ls.id              AS section_id,
        ls.section_number,
        ls.content         AS section_content,
        ls.content_hash,
        ls.page_number,

        lv.id              AS version_id,
        lv.valid_from,
        lv.source_pdf_path,

        l.id               AS law_id,
        l.law_identifier,
        l.short_name,
        l.full_title,
        l.topic
    FROM document_chunks dc
    JOIN law_sections ls   ON dc.section_id  = ls.id
    JOIN law_versions lv   ON ls.version_id  = lv.id
    JOIN laws l            ON lv.law_id      = l.id
    WHERE dc.embedding IS NOT NULL
    ORDER BY dc.id
"""


# ---------------------------------------------------------------------------
# EXPORT
# ---------------------------------------------------------------------------
def export_to_parquet(output_path: Path = None) -> Path:
    """A teljes vektorizált korpuszt egyetlen denormalizált Parquet fájlba menti."""
    if output_path is None:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = SNAPSHOT_DIR / f"corpus_{timestamp}.parquet"

    print(f"Kapcsolódás az adatbázishoz...")
    conn = psycopg2.connect(DB_URL)
    cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    print(f"Lekérdezés futtatása (denormalizált JOIN)...")
    cursor.execute(EXPORT_QUERY)
    rows = cursor.fetchall()
    print(f"  {len(rows)} chunk kiolvasva")

    if not rows:
        print("FIGYELMEZTETÉS: Nincs vektorizált chunk az adatbázisban!")
        cursor.close()
        conn.close()
        return None

    # Embedding szövegből → float lista
    print("Embedding vektorok konvertálása...")
    for row in rows:
        emb_text = row.pop("embedding_text")
        if emb_text:
            # PostgreSQL vector::text formátum: "[0.123,0.456,...]"
            row["embedding"] = [float(x) for x in emb_text.strip("[]").split(",")]
        else:
            row["embedding"] = None

    df = pd.DataFrame(rows)

    # Dátum típus biztosítása
    df["valid_from"] = pd.to_datetime(df["valid_from"]).dt.date

    # Metaadatok a Parquet fájl metaadat mezőjébe
    metadata = {
        b"export_date": datetime.now().isoformat().encode(),
        b"embedding_model": EMBEDDING_MODEL.encode(),
        b"embedding_dim": str(EMBEDDING_DIM).encode(),
        b"total_chunks": str(len(df)).encode(),
        b"unique_laws": str(df["law_id"].nunique()).encode(),
        b"unique_versions": str(df["version_id"].nunique()).encode(),
        b"unique_sections": str(df["section_id"].nunique()).encode(),
    }

    # PyArrow tábla létrehozása explicit sémával
    table = pa.Table.from_pandas(df)

    # Metaadatok hozzáadása
    existing_meta = table.schema.metadata or {}
    existing_meta.update(metadata)
    table = table.replace_schema_metadata(existing_meta)

    # Parquet kiírás ZSTD tömörítéssel
    print(f"Parquet kiírása: {output_path}")
    pq.write_table(
        table,
        output_path,
        compression="zstd",
        compression_level=3,
    )

    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    cursor.close()
    conn.close()

    print(f"\nExport kész.")
    print(f"  Fájl:       {output_path}")
    print(f"  Méret:      {file_size_mb:.1f} MB")
    print(f"  Chunkok:    {len(df)}")
    print(f"  Törvények:  {df['law_id'].nunique()}")
    print(f"  Verziók:    {df['version_id'].nunique()}")
    print(f"  Szakaszok:  {df['section_id'].nunique()}")
    print(f"  Tömörítés:  ZSTD (level 3)")

    return output_path


# ---------------------------------------------------------------------------
# IMPORT TO DB
# ---------------------------------------------------------------------------
def import_to_db(input_path: Path):
    """Parquet fájlból visszatölti a normalizált PostgreSQL táblákat."""
    if not input_path.exists():
        print(f"HIBA: A fájl nem található: {input_path}")
        sys.exit(1)

    print(f"Parquet beolvasása: {input_path}")
    df = pd.read_parquet(input_path)
    print(f"  {len(df)} chunk beolvasva")

    conn = psycopg2.connect(DB_URL)
    cursor = conn.cursor()

    # Séma inicializálása
    schema_path = Path(__file__).parent / "schema.sql"
    if schema_path.exists():
        print("  Séma inicializálása (schema.sql)...")
        cursor.execute(schema_path.read_text(encoding="utf-8"))
        conn.commit()

    # Meglévő adatok törlése (fordított FK sorrend)
    print("  Meglévő adatok törlése...")
    for table in ["document_chunks", "section_changes", "law_sections", "law_versions", "laws"]:
        cursor.execute(f"TRUNCATE TABLE {table} CASCADE")
    conn.commit()

    # 1. laws tábla
    laws_df = df[["law_id", "law_identifier", "short_name", "full_title", "topic"]].drop_duplicates()
    print(f"  laws: {len(laws_df)} sor beszúrása...")
    for _, row in laws_df.iterrows():
        cursor.execute("""
            INSERT INTO laws (id, law_identifier, short_name, full_title, topic)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
        """, (int(row.law_id), row.law_identifier, row.short_name, row.full_title, row.topic))
    conn.commit()

    # 2. law_versions tábla
    versions_df = df[["version_id", "law_id", "valid_from", "source_pdf_path"]].drop_duplicates()
    print(f"  law_versions: {len(versions_df)} sor beszúrása...")
    # A Parquet export csak vektorizált chunkokat tartalmaz (dc.embedding IS NOT NULL),
    # tehát minden visszatöltött verzió már végigment a teljes pipeline-on
    # (parser -> chunker -> embedder). Ezért 'processed' státusszal töltjük vissza,
    # nem 'extracted'-ként — így a chunker.py nem futna újra a már chunkolt szakaszokon.
    for _, row in versions_df.iterrows():
        cursor.execute("""
            INSERT INTO law_versions (id, law_id, valid_from, source_pdf_path, processing_status)
            VALUES (%s, %s, %s, %s, 'processed')
            ON CONFLICT (id) DO NOTHING
        """, (int(row.version_id), int(row.law_id), row.valid_from, row.source_pdf_path))
    conn.commit()

    # 3. law_sections tábla
    sections_df = df[["section_id", "version_id", "section_number",
                       "section_content", "content_hash", "page_number"]].drop_duplicates()
    print(f"  law_sections: {len(sections_df)} sor beszúrása...")
    for _, row in sections_df.iterrows():
        cursor.execute("""
            INSERT INTO law_sections (id, version_id, section_number, content, content_hash, page_number)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
        """, (int(row.section_id), int(row.version_id), row.section_number,
              row.section_content, row.content_hash,
              int(row.page_number) if pd.notna(row.page_number) else None))
    conn.commit()

    # 4. document_chunks tábla (embeddingekkel)
    print(f"  document_chunks: {len(df)} sor beszúrása (embeddingekkel)...")
    batch_size = 100
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i + batch_size]
        for _, row in batch.iterrows():
            embedding_list = row.embedding
            if embedding_list is not None and not (isinstance(embedding_list, float) and np.isnan(embedding_list)):
                emb_str = "[" + ",".join(str(x) for x in embedding_list) + "]"
                cursor.execute("""
                    INSERT INTO document_chunks (id, section_id, chunk_index, metadata_text,
                                                  chunk_text, token_count, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (id) DO NOTHING
                """, (int(row.chunk_id), int(row.section_id), int(row.chunk_index),
                      row.metadata_text, row.chunk_text,
                      int(row.token_count) if pd.notna(row.token_count) else None,
                      emb_str))
            else:
                cursor.execute("""
                    INSERT INTO document_chunks (id, section_id, chunk_index, metadata_text,
                                                  chunk_text, token_count)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                """, (int(row.chunk_id), int(row.section_id), int(row.chunk_index),
                      row.metadata_text, row.chunk_text,
                      int(row.token_count) if pd.notna(row.token_count) else None))
        conn.commit()

        processed = min(i + batch_size, len(df))
        print(f"    [{processed}/{len(df)}] {100 * processed / len(df):.0f}%")

    # Szekvenciák szinkronizálása
    print("  Szekvenciák szinkronizálása...")
    for table in ["laws", "law_versions", "law_sections", "document_chunks"]:
        cursor.execute(f"""
            SELECT setval(
                pg_get_serial_sequence('{table}', 'id'),
                COALESCE((SELECT MAX(id) FROM {table}), 1)
            )
        """)
    conn.commit()

    # IVFFlat index újraépítése
    print("  IVFFlat index újraépítése...")
    cursor.execute("REINDEX INDEX idx_document_chunks_embedding")
    conn.commit()

    cursor.close()
    conn.close()

    print(f"\nImport kész. Az adatbázis használatra kész.")


# ---------------------------------------------------------------------------
# IN-MEMORY BETÖLTÉS (PostgreSQL nélküli RAG fallback)
# ---------------------------------------------------------------------------
def load_in_memory(parquet_path: Path = None):
    """
    Betölti a Parquet fájlt memóriába.

    Returns:
        df:         pd.DataFrame – a teljes denormalizált tábla (embedding nélkül)
        embeddings: np.ndarray   – (N, 1024) float32 mátrix, normalizálva

    Használat a RAG-ban:
        df, embeddings = load_in_memory()
        query_emb = model.encode("query: ...", normalize_embeddings=True)
        similarities = embeddings @ query_emb  # cosine sim (mert normalizált)
        top_k_idx = np.argsort(similarities)[::-1][:3]
        results = df.iloc[top_k_idx]
    """
    if parquet_path is None:
        parquet_path = _find_latest_snapshot()
    if parquet_path is None:
        raise FileNotFoundError(
            f"Nincs Parquet snapshot a {SNAPSHOT_DIR} könyvtárban. "
            f"Futtasd először: python database/parquet_manager.py export"
        )

    print(f"Parquet betöltése memóriába: {parquet_path}")
    df = pd.read_parquet(parquet_path)

    # Embedding oszlop → numpy mátrix
    emb_list = df["embedding"].tolist()
    embeddings = np.array(emb_list, dtype=np.float32)
    print(f"  {len(df)} chunk, embedding shape: {embeddings.shape}")

    # Az embedding oszlopot kiszedhetjük a DataFrame-ből (memóriatakarékosság)
    df_without_emb = df.drop(columns=["embedding"])

    return df_without_emb, embeddings


def search_in_memory(query_embedding: np.ndarray, df: pd.DataFrame,
                     embeddings: np.ndarray, law_filter: str = None,
                     target_date=None, limit: int = 3):
    """
    Cosine similarity alapú keresés a memóriában tárolt korpuszban.

    Args:
        query_embedding: (1024,) normalizált query vektor
        df:              a load_in_memory()-ból kapott DataFrame
        embeddings:      (N, 1024) normalizált embedding mátrix
        law_filter:      "AFA" / "SZJA" / None
        target_date:     date objektum, pont-időbeli szűréshez
        limit:           top-k találat

    Returns:
        Lista tuple-ökből: (short_name, valid_from, valid_to, section_number,
                            chunk_text, similarity)
        – ugyanolyan formátumban, mint a PostgreSQL keresés eredménye.
    """
    import datetime

    if target_date is None:
        target_date = datetime.date.today()

    # Szűrés: törvény és dátum
    mask = pd.Series(True, index=df.index)

    if law_filter:
        mask &= df["topic"] == law_filter

    if target_date:
        mask &= df["valid_from"] <= target_date

    filtered_indices = df.index[mask].to_numpy()

    if len(filtered_indices) == 0:
        return []

    # Cosine similarity (az embeddingek már normalizáltak)
    filtered_embeddings = embeddings[filtered_indices]
    similarities = filtered_embeddings @ query_embedding

    # Top-k
    k = min(limit, len(similarities))
    top_k_local = np.argsort(similarities)[::-1][:k]
    top_k_global = filtered_indices[top_k_local]

    # Eredmények összeállítása – valid_to számítása
    results = []
    for idx, local_idx in zip(top_k_global, top_k_local):
        row = df.iloc[idx]
        sim = float(similarities[local_idx])

        # valid_to: következő verzió valid_from - 1 nap (egyszerűsített)
        valid_to = None  # a denormalizált Parquet-ben nincs explicit valid_to

        results.append((
            row["short_name"],
            row["valid_from"],
            valid_to,
            row["section_number"],
            row["chunk_text"],
            sim
        ))

    return results


# ---------------------------------------------------------------------------
# SEGÉDFÜGGVÉNYEK
# ---------------------------------------------------------------------------
def _find_latest_snapshot() -> Path | None:
    if not SNAPSHOT_DIR.exists():
        return None
    snapshots = sorted(SNAPSHOT_DIR.glob("corpus_*.parquet"), reverse=True)
    return snapshots[0] if snapshots else None


def show_info(parquet_path: Path = None):
    """Kiírja a Parquet fájl metaadatait és statisztikáit."""
    if parquet_path is None:
        parquet_path = _find_latest_snapshot()
    if parquet_path is None:
        print("Nincs snapshot a data/snapshots/ könyvtárban.")
        return

    file_size_mb = parquet_path.stat().st_size / (1024 * 1024)
    pf = pq.read_metadata(parquet_path)

    print(f"Fájl:         {parquet_path}")
    print(f"Méret:        {file_size_mb:.1f} MB")
    print(f"Sorok:        {pf.num_rows}")
    print(f"Oszlopok:     {pf.num_columns}")
    print(f"Row groups:   {pf.num_row_groups}")

    # Egyedi metaadatok
    schema = pq.read_schema(parquet_path)
    meta = schema.metadata or {}
    if meta:
        print(f"\nMetaadatok:")
        for k, v in meta.items():
            key = k.decode() if isinstance(k, bytes) else k
            val = v.decode() if isinstance(v, bytes) else v
            if key == "pandas":
                continue  # pandas séma túl hosszú
            print(f"  {key}: {val}")

    # Gyors statisztikák
    df = pd.read_parquet(parquet_path, columns=["law_id", "version_id", "section_id", "topic"])
    print(f"\nKorpusz statisztikák:")
    print(f"  Törvények:  {df['law_id'].nunique()}")
    print(f"  Verziók:    {df['version_id'].nunique()}")
    print(f"  Szakaszok:  {df['section_id'].nunique()}")
    print(f"  Chunkok:    {len(df)}")
    print(f"\n  Megoszlás:")
    for topic, count in df["topic"].value_counts().items():
        print(f"    {topic}: {count} chunk")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Denormalizalt Parquet export/import a vektorizalt jogi korpuszhoz"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # export
    exp = subparsers.add_parser("export", help="Adatbazis -> Parquet")
    exp.add_argument("--file", "-f", type=Path, default=None)

    # import
    imp = subparsers.add_parser("import", help="Parquet -> Adatbazis")
    imp.add_argument("--file", "-f", type=Path, default=None)

    # info
    inf = subparsers.add_parser("info", help="Snapshot informaciok")
    inf.add_argument("--file", "-f", type=Path, default=None)

    args = parser.parse_args()

    if args.command == "export":
        export_to_parquet(args.file)
    elif args.command == "import":
        path = args.file or _find_latest_snapshot()
        if path is None:
            print("HIBA: Nincs elérhető snapshot. Adj meg fájlt: --file <útvonal>")
            sys.exit(1)
        import_to_db(path)
    elif args.command == "info":
        show_info(args.file)


if __name__ == "__main__":
    main()
