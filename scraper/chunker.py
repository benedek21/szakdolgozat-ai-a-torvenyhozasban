import os
import psycopg2
import re
from dotenv import load_dotenv

# környezeti változók betöltése
load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

# az EDA notebook alapján meghatározott chunk méret
CHUNK_SIZE_LIMIT = 1600


def split_into_chunks(text, limit=CHUNK_SIZE_LIMIT):
    # 1. Bekezdések (pl. "(1)", "(2)") azonosítása és vágása a jogi struktúra szerint
    paragraphs = re.split(r'(?=\(\d+\)\s)', text)
    chunks = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # 2. Alpontok (pl. "a)", "b)") vágása a bekezdésen belül
        points = re.split(r'(?=\b[a-z]{1,2}\)\s)', para)
        parent_context = points[0].strip()

        if len(points) == 1:
            _append_recursive(chunks, para, limit)
        else:
            # Szülő-gyermek kontextus örökítése: a bevezetőt minden alponthoz hozzáfűzzük
            for point in points[1:]:
                # Felesleges ismétlések elkerülése
                combined = parent_context if parent_context == point.strip() else f"{parent_context} {point.strip()}"
                _append_recursive(chunks, combined, limit)

    return chunks

def _append_recursive(chunks, text, limit):
    # Ha a hierarchikus szakasz átlépi a limitet, alkalmazza az eredeti átfedéses mondatvágást
    if len(text) <= limit:
        if text not in chunks:
            chunks.append(text)
        return

    sentences = re.split(r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÖŐÚÜŰ])', text)
    current_chunk = ""
    prev_sentence = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= limit:
            current_chunk += (sentence + " ")
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = prev_sentence + " " + sentence + " "
        prev_sentence = sentence

    if current_chunk.strip() and current_chunk.strip() not in chunks:
        chunks.append(current_chunk.strip())

def process_chunks(dry_run: bool = True):
    # chunkolási stratégia:
    # 1. minden szakasz legfrissebb verziója -> jelenlegi állapot kereshetősége
    # 2. a jogszabályi hierarchia a chunk szövegének elejére kerül
    # args:
    # dry_run: ha True, csak megmutatja az eredményeket, de nem menti el

    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        print(f"Szakaszok lekérése (limit: {CHUNK_SIZE_LIMIT} karakter)")

        cursor.execute("""
            WITH version_dates AS (
                SELECT
                    id AS version_id,
                    law_id,
                    valid_from,
                    (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
                FROM law_versions
            )
            SELECT 
                ls.id AS section_id, 
                l.short_name, 
                vd.valid_from, 
                vd.valid_to, 
                ls.section_number, 
                ls.content,
                ls.part,
                ls.chapter,
                ls.chapter_title,
                ls.section_title
            FROM law_sections ls
            JOIN version_dates vd ON ls.version_id = vd.version_id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE lv.processing_status IN ('extracted', 'processed')
              AND lv.valid_from <= CURRENT_DATE
              AND (vd.valid_to IS NULL OR vd.valid_to >= CURRENT_DATE)
            ORDER BY l.short_name, ls.section_number;
        """)

        sections = cursor.fetchall()
        print(f"Összesen {len(sections)} jelenleg hatályos szakasz")

        chunk_counter = 0
        sample_chunks = []

        for (s_id, short_name, valid_from, valid_to, sec_num, content,
             part, chapter, chapter_title, section_title) in sections:

            start_date = valid_from.strftime("%Y.%m.%d")
            end_date = valid_to.strftime("%Y.%m.%d") if valid_to else "Visszavonásig"

            # a jogszabályi hierarchia egy soros kontextusa
            hierarchy = [p for p in (part, chapter, chapter_title) if p]
            hierarchy_text = " > ".join(hierarchy)

            metadata = (
                f"Törvény: {short_name} | "
                f"{hierarchy_text + ' | ' if hierarchy_text else ''}"
                f"Szakasz: {sec_num}"
                f"{f' ({section_title})' if section_title else ''} | "
                f"Hatályos: {start_date} - {end_date}"
            )

            # az embedder a chunk_text-et vektorizálja
            context_bits = [short_name]
            if chapter_title:
                context_bits.append(chapter_title)
            elif part:
                context_bits.append(part)
            context_bits.append(sec_num)
            if section_title:
                context_bits.append(section_title)
            context_prefix = " | ".join(context_bits)

            chunks = split_into_chunks(content)

            for i, chunk in enumerate(chunks):
                chunk_with_context = f"{context_prefix}\n{chunk}"

                if len(sample_chunks) < 5:
                    sample_chunks.append({
                        'section': sec_num,
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'length': len(chunk_with_context),
                        'preview': chunk_with_context[:140]
                    })

                if not dry_run:
                    cursor.execute("""
                        INSERT INTO document_chunks
                            (section_id, chunk_index, metadata_text, chunk_text, token_count)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (section_id, chunk_index) DO UPDATE
                            SET metadata_text = EXCLUDED.metadata_text,
                                chunk_text = EXCLUDED.chunk_text,
                                token_count = EXCLUDED.token_count,
                                embedding = NULL;
                    """, (s_id, i, metadata, chunk_with_context, len(chunk_with_context)))

                chunk_counter += 1

        print(f"\n{'=' * 60}")
        print(f"Eredmény {'(DRY RUN - nincs mentés)' if dry_run else '(MENTVE)'}")
        print(f"{'=' * 60}")
        print(f"Feldolgozott szakaszok: {len(sections)}")
        print(f"Generált chunkok:       {chunk_counter}")
        if len(sections) > 0:
            print(f"Átlag chunk/szakasz:   {chunk_counter / len(sections):.1f}")

        if sample_chunks:
            print(f"\nMinta chunkok (első {len(sample_chunks)}):")
            for sc in sample_chunks:
                parts_info = f"({sc['chunk_index']+1}/{sc['total_chunks']})" if sc['total_chunks'] > 1 else ""
                print(f"\n  {sc['section']} {parts_info} — {sc['length']} karakter")
                print(f"  {sc['preview']}...")

        if not dry_run:
            cursor.execute("""
                UPDATE law_versions
                SET processing_status = 'processed'
                WHERE processing_status = 'extracted';
            """)
            conn.commit()
            print(f"\nMentés sikeres.")
        else:
            print(f"\nDRY RUN módban futott. A változások nem lettek mentve.")
            print(f"Az éles futtatáshoz: process_chunks(dry_run=False)")

    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    print("Chunker futtatás - változások mentése:")
    process_chunks(dry_run=False)