# A law_sections szövegéből kinyeri a jogszabályi hivatkozásokat a section_references táblába
import re
from collections import Counter

from main import session, VERSION_DATES, CURRENT_FILTER

RANGE_PATTERN = re.compile(r'(\d+)\s*[-–]\s*(\d+)\.\s*§')

SECTION_REF_PATTERN = re.compile(r'(?P<num>\d+(?:/[A-Z]{1,2})?)\.\s*§' r'(?P<tail>(?:\s*\(\d+\)\s*bek\.?)?(?:\s*[a-záéíóöőúüűA-Z0-9]\)\s*pont\w*)?)')

CROSS_LAW_PATTERNS = [
    (re.compile(r'\báfa\s+tv\.?', re.IGNORECASE), "AFA"),
    (re.compile(r'általános\s+forgalmi\s+adó', re.IGNORECASE), "AFA"),
    (re.compile(r'\bszja\s+tv\.?', re.IGNORECASE), "SZJA"),
    (re.compile(r'személyi\s+jövedelemadó', re.IGNORECASE), "SZJA"),
]

EXTERNAL_MARKER = re.compile(
    r'\d{4}\s*:\s*[IVXLCDM]+|'   # módosító törvény évszám-kettősponttal: "2009: LXXVII."
    r'\d{4}\.\s*évi|'            # módosító törvény: "2024. évi LV. törvény"
    r'Vámkódex|'                 # EU Vámkódex
    r'\bcikk\b',                 # EU-jogi "N. cikk"
    re.IGNORECASE
)

FOOTNOTE_AFTER_PAREN = re.compile(r'(\(\d+\))\d+')

FOOTNOTE_BLOCK_START = re.compile(r'\s\d+A\s+(?=.{0,80}(?:\d{4}\.\s*évi|\d{4}\s*:|törvénnyel|törvény\b))')


def extract_references_from_text(text: str, src_section_number: str, src_topic: str):
    """Egy szakasz szövegéből kinyeri a más szakaszokra mutató hivatkozásokat.

    Visszatérés: ``(cél szakasz, cél törvény témája, típus, nyers szöveg)`` négyesek listája; a típus
    ``internal``, ``cross_law`` vagy ``external``. Egy célra az első előfordulás marad.
    """
    refs = {}       # kulcs -> (cél, cél törvénye, típus, nyers szöveg); az első előfordulás marad

    # a szakasz végére ragadt szerkesztői lábjegyzet-blokk levágása
    m = FOOTNOTE_BLOCK_START.search(text)
    if m:
        text = text[:m.start()]

    # Lábjegyzet-szám leválasztása a bekezdésjel mögül: "(1)551" -> "(1)".
    text = FOOTNOTE_AFTER_PAREN.sub(r'\1', text)

    # 1. tartományok szétbontása: "139 - 141. §" -> "139. §", "140. §", "141. §":
    for m in RANGE_PATTERN.finditer(text):
        start, end = int(m.group(1)), int(m.group(2))
        if end - start > 50:
            continue
        for n in range(start, end + 1):
            dst = f"{n}. §"
            if dst != src_section_number:
                refs.setdefault(("range", dst), (dst, None, "internal", m.group(0)))

    # 2. egyedi szakasz hivatkozások
    for m in SECTION_REF_PATTERN.finditer(text):
        dst, raw = f"{m.group('num')}. §", m.group(0).strip()
        window = text[max(0, m.start() - 40): m.start()]

        if EXTERNAL_MARKER.search(window):
            refs.setdefault(("ext", dst, raw), (dst, None, "external", raw))
        elif dst != src_section_number:
            cross_topic = next((topic for pat, topic in CROSS_LAW_PATTERNS if pat.search(window)), None)
            dst_topic = cross_topic if cross_topic != src_topic else None
            ref_type = "cross_law" if dst_topic else "internal"
            refs.setdefault((ref_type, dst, dst_topic), (dst, dst_topic, ref_type, raw))

    return list(refs.values())

def extract_all_references(all_versions=False):
    """Kinyeri a hivatkozásokat, és a ``section_references`` táblába írja.

    ``all_versions=False``: a ma hatályos szakaszok élei (ezeket előbb törli, így idempotens);
    ``all_versions=True``: csak azok a feldolgozott verziók, amelyeknek még nincs éle (historikus keresés, additív).
    """
    where = CURRENT_FILTER if not all_versions else """lv.processing_status IN ('extracted', 'processed')
              AND NOT EXISTS (SELECT 1 FROM section_references sr WHERE sr.src_version_id = lv.id)"""
    with session() as (conn, cursor):
        cursor.execute(f"""
            WITH {VERSION_DATES}
            SELECT lv.law_id, l.topic, ls.section_number, ls.content,
                   vd.valid_from, vd.valid_to, ls.version_id
            FROM law_sections ls
            JOIN version_dates vd ON ls.version_id = vd.version_id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE {where}
            ORDER BY l.topic, vd.valid_from, ls.section_number;
        """)
        sections = cursor.fetchall()
        print(f"Feldolgozandó szakaszok: {len(sections)}")

        no_ref_sections = 0
        sample = []
        rows_to_insert = []

        for law_id, topic, sec_num, content, valid_from, valid_to, version_id in sections:
            refs = extract_references_from_text(content, sec_num, topic)
            no_ref_sections += not refs
            for dst, dst_topic, ref_type, raw in refs:
                rows_to_insert.append((law_id, sec_num, dst_topic, dst, ref_type, raw[:200], valid_from, valid_to, version_id))
                if len(sample) < 30:
                    sample.append(f"  [{ref_type:9}] {f'{topic} {sec_num}':14} -> {f'{dst_topic or topic} {dst}':16} | \"{raw[:60]}\"")
        type_stats = Counter(r[4] for r in rows_to_insert)

        # idempotens mentés; a historikus mód csak új verziók éleit szúrja be
        if not all_versions:
            cursor.execute("DELETE FROM section_references WHERE valid_to IS NULL OR valid_to >= CURRENT_DATE;")
        cursor.executemany("""
            INSERT INTO section_references
                (law_id, src_section_number, dst_law_topic, dst_section_number,
                 ref_type, raw_match, valid_from, valid_to, src_version_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
        """, rows_to_insert)
        conn.commit()

        print(f"\n{'=' * 70}")
        print("Eredmény")
        print(f"{'=' * 70}")
        print(f"Kinyert élek összesen:        {len(rows_to_insert)}")
        print(f"  internal (belső):           {type_stats['internal']}")
        print(f"  cross_law (kereszt-tv.):    {type_stats['cross_law']}")
        print(f"  external (külső jogszab.):  {type_stats['external']}")
        print(f"Szakaszok hivatkozás nélkül:  {no_ref_sections}")
        print(f"Átlag él / szakasz:           {len(rows_to_insert) / max(1, len(sections)):.2f}")     # --all-versions: lehet, hogy nincs új verzió

        if sample:
            print(f"\nMinta élek (első {len(sample)}):")
            print("\n".join(sample))

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Hivatkozások kinyerése a section_references táblába")
    ap.add_argument("--all-versions", action="store_true", help="az éllel még nem rendelkező régebbi/jövőbeli verziók is (additív, historikus keresés)")
    args = ap.parse_args()
    extract_all_references(all_versions=args.all_versions)
