import re

from main import session, VERSION_DATES, CURRENT_FILTER

# az EDA notebook alapján meghatározott chunk méret
CHUNK_SIZE_LIMIT = 1600

# bekezdés-kezdet: mondatvég után álló "(n)" / "(na)" jel, amelyet nem kisbetűs szó követ a szövegközi hivatkozás ("a (3) és (4) bekezdésben") nem bekezdés-kezdet
_PARA_SPLIT = re.compile(r'(?<=[.:;!?] )(?=\(\d+[a-z]?\) (?![a-záéíóöőúüű]))')
# pont-kezdet: felsorolás eleme (":", ";", ",", "–" után, a felsorolás utolsó elemeként ", és" / "; valamint"
# stb. után, a felsorolás első eleme ("a)", "ga)") írásjel nélkül is: "…, ha a) …"); nem az, ha a jelet csak további
# pontjelek és kötőszavak követik a "pont" szóig ("a 71. § (1) bekezdés a) vagy b) pontja")
_POINT_SPLIT = re.compile(
    r'(?:(?<=[:;,–] )|(?<=[,;] és )|(?<=[,;] vagy )|(?<=[,;] illetve )|(?<=[,;] valamint )|(?<=\w )(?=[a-z]?a\) ))'
    r'(?=[a-z]{1,2}\) (?!(?:(?:[a-z]{1,2}\)|és|vagy|illetve|valamint|[,–-])\s*)*(?:pont|alpont)))')

def split_into_chunks(text, limit=CHUNK_SIZE_LIMIT):
    """Egy szakasz szövegét a jogi szerkezet (bekezdés, pont) mentén legfeljebb ``limit`` karakteres darabokra vágja."""
    # 1. Bekezdések (pl. "(1)", "(2)", "(1a)") azonosítása és vágása a jogi struktúra szerint
    paragraphs = _PARA_SPLIT.split(text)
    chunks = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # 2. Alpontok (pl. "a)", "b)") vágása a bekezdésen belül
        points = _POINT_SPLIT.split(para)
        parent_context = points[0].strip()

        if len(points) == 1:
            _append_recursive(chunks, para, limit)
        else:
            # Szülő-gyermek kontextus örökítése
            for point in points[1:]:
                # Felesleges ismétlések elkerülése
                combined = parent_context if parent_context == point.strip() else f"{parent_context} {point.strip()}"
                _append_recursive(chunks, combined, limit)

    return chunks

# a korlátnál hosszabb mondat vágáspontjai, ebben a sorrendben (felsorolás, tagmondat, vagy szó)
_LONG_SEPARATORS = ("; ", ", ", " ")

def _split_long(text, limit, seps=_LONG_SEPARATORS):
    """A ``limit``-nél hosszabb szöveget a ``seps`` elválasztók sorrendjében, végső esetben karakterre vágja."""
    if len(text) <= limit:
        return [text]
    if not seps:
        return [text[i:i + limit] for i in range(0, len(text), limit)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    out, cur = [], ""
    for i, part in enumerate(parts):
        piece = part + (sep.rstrip() if i < len(parts) - 1 else "")
        if len(piece) > limit:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_split_long(piece, limit, rest))
            continue
        joined = f"{cur} {piece}" if cur else piece
        if len(joined) <= limit:
            cur = joined
        else:
            out.append(cur)
            cur = piece
    if cur:
        out.append(cur)
    return out

def _append_recursive(chunks, text, limit):
    """A szöveget mondatonként ``limit`` alatti darabokra bontja (egy mondat átfedéssel), és a ``chunks``-hoz fűzi."""
    if len(text) <= limit:
        if text not in chunks:
            chunks.append(text)
        return

    sentences = [piece for s in re.split(r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÖŐÚÜŰ])', text) for piece in _split_long(s, limit)]
    current_chunk = ""
    prev_sentence = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= limit:
            current_chunk += (sentence + " ")
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            # átfedés az előző mondattal, ha a kettő együtt belefér a limitbe
            overlap = prev_sentence + " " if len(prev_sentence) + 1 + len(sentence) <= limit else ""
            current_chunk = overlap + sentence + " "
        prev_sentence = sentence

    if current_chunk.strip() and current_chunk.strip() not in chunks:
        chunks.append(current_chunk.strip())

def section_chunks(short_name, valid_from, valid_to, sec_num, content, part, chapter, chapter_title, section_title):
    """Egy szakasz metaadat-sora és chunkjai.

    A chunkok elejére a hierarchia-előtag kerül (törvény, fejezet, szakasz, cím), mert az embedder a chunk
    szövegét vektorizálja. Visszatérés: ``(metaadat, [chunk, ...])``.
    """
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

    # az embedder a chunk_text-et vektorizálja, ezért a hierarchia a chunk elejére kerül
    context_prefix = " | ".join(b for b in (short_name, chapter_title or part, sec_num, section_title) if b)
    return metadata, [f"{context_prefix}\n{chunk}" for chunk in split_into_chunks(content)]

def fetch_sections(cursor, all_versions=False):
    """A chunkolandó szakaszok: a ma hatályosak, vagy ``all_versions`` esetén minden feldolgozott verzió."""
    where = CURRENT_FILTER if not all_versions else "lv.processing_status IN ('extracted', 'processed')"
    cursor.execute(f"""
        WITH {VERSION_DATES}
        SELECT ls.id, l.short_name, vd.valid_from, vd.valid_to, ls.section_number, ls.content,
               ls.part, ls.chapter, ls.chapter_title, ls.section_title
        FROM law_sections ls
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        JOIN laws l ON lv.law_id = l.id
        WHERE {where}
        ORDER BY l.short_name, vd.valid_from, ls.section_number;
    """)
    return cursor.fetchall()

def process_chunks(all_versions: bool = False):
    """Chunkolja a szakaszokat a ``document_chunks`` táblába.

    ``all_versions=False``: minden szakasz ma hatályos verziója; a meglévő chunkot felülírja, az embeddingjét törli.
    ``all_versions=True``: minden feldolgozott verzió (historikus keresés); a már chunkolt szakasz-verzióhoz nem nyúl,
    így a meglévő embeddingek megmaradnak.
    """

    with session() as (conn, cursor):
        print(f"Szakaszok lekérése (limit: {CHUNK_SIZE_LIMIT} karakter, {'minden verzió' if all_versions else 'ma hatályos'})")
        sections = fetch_sections(cursor, all_versions=all_versions)
        print(f"Összesen {len(sections)} {'szakasz-verzió' if all_versions else 'jelenleg hatályos szakasz'}")

        on_conflict = "DO NOTHING" if all_versions else """DO UPDATE
                SET metadata_text = EXCLUDED.metadata_text,
                    chunk_text = EXCLUDED.chunk_text,
                    token_count = EXCLUDED.token_count,
                    embedding = NULL"""

        chunk_counter = inserted = 0
        sample_chunks = []

        for s_id, *section in sections:
            metadata, chunks = section_chunks(*section)

            for i, chunk_with_context in enumerate(chunks):
                if len(sample_chunks) < 5:
                    parts_info = f"({i + 1}/{len(chunks)})" if len(chunks) > 1 else ""
                    sample_chunks.append(f"\n  {section[3]} {parts_info} — {len(chunk_with_context)} karakter\n  {chunk_with_context[:140]}...")

                cursor.execute(f"""
                    INSERT INTO document_chunks
                        (section_id, chunk_index, metadata_text, chunk_text, token_count)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (section_id, chunk_index) {on_conflict};
                """, (s_id, i, metadata, chunk_with_context, len(chunk_with_context)))
                inserted += cursor.rowcount
                chunk_counter += 1

        print(f"\n{'=' * 60}")
        print("Eredmény")
        print(f"{'=' * 60}")
        print(f"Feldolgozott szakaszok: {len(sections)}")
        print(f"Generált chunkok:       {chunk_counter}")
        print(f"Beszúrt/frissített:     {inserted}")
        if sections:
            print(f"Átlag chunk/szakasz:   {chunk_counter / len(sections):.1f}")

        if sample_chunks:
            print(f"\nMinta chunkok (első {len(sample_chunks)}):")
            print("\n".join(sample_chunks))

        cursor.execute("UPDATE law_versions SET processing_status = 'processed' WHERE processing_status = 'extracted';")
        conn.commit()
        print("\nMentés sikeres.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Szakaszok chunkolása a document_chunks táblába")
    ap.add_argument("--all-versions", action="store_true", help="minden verzió chunkolása (historikus keresés); a meglévő chunkokhoz nem nyúl")
    args = ap.parse_args()
    print("Chunker futtatás - változások mentése:")
    process_chunks(all_versions=args.all_versions)
