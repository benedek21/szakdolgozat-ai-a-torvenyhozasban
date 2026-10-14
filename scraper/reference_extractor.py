import os
import re
import psycopg2
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

## 
# A law_sections szövegéből kinyeri a jogszabályi hivatkozásokat a section_references (gráf élek) táblába

KNOWN_TOPICS = {"AFA", "SZJA"}

SECTION_TOKEN = r'\d+(?:/[A-Z])?\.\s*§'

RANGE_PATTERN = re.compile(r'(\d+)\s*[-–]\s*(\d+)\.\s*§')

SECTION_REF_PATTERN = re.compile(
    r'(?P<num>\d+(?:/[A-Z])?)\.\s*§'
    r'(?P<tail>(?:\s*\(\d+\)\s*bek\.?)?(?:\s*[a-záéíóöőúüűA-Z0-9]\)\s*pont\w*)?)'
)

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

FOOTNOTE_BLOCK_START = re.compile(
    r'\s\d+A\s+(?=.{0,80}(?:\d{4}\.\s*évi|\d{4}\s*:|törvénnyel|törvény\b))'
)


def strip_footnote_apparatus(text: str) -> str:
    """Levágja a szakasz végére ragadt szerkesztői lábjegyzet-blokkot, ha van."""
    m = FOOTNOTE_BLOCK_START.search(text)
    if m:
        return text[:m.start()]
    return text

def normalize_section_number(num: str) -> str:
    m = re.match(r'\s*(\d+)(?:\s*/\s*([A-Za-z]))?', num)
    if not m:
        return num.strip()
    number = m.group(1)
    suffix = f"/{m.group(2).upper()}" if m.group(2) else ""
    return f"{number}{suffix}. §"

def is_self_reference(src_section_number: str, dst_num: str) -> bool:
    return normalize_section_number(dst_num) == src_section_number

def detect_cross_law(window: str):
    for pat, topic in CROSS_LAW_PATTERNS:
        if pat.search(window):
            return topic
    return None

def extract_references_from_text(text: str, src_section_number: str, src_topic: str):
    refs = []
    seen = set()

    # A szakasz végére ragadt szerkesztői lábjegyzet-apparátus levágása (lásd fent).
    text = strip_footnote_apparatus(text)

    # Lábjegyzet-szám leválasztása a bekezdésjel mögül: "(1)551" -> "(1)".
    text = FOOTNOTE_AFTER_PAREN.sub(r'\1', text)

    # 1. tartományok szétbontása: "139 - 141. §" -> "139. §", "140. §", "141. §":
    for m in RANGE_PATTERN.finditer(text):
        start, end = int(m.group(1)), int(m.group(2))
        if end - start > 50:
            continue
        for n in range(start, end +1):
            dst = normalize_section_number(str(n))
            if is_self_reference(src_section_number, str(n)):
                continue
            key = ("range", dst)
            if key in seen:
                continue
            seen.add(key)
            refs.append((dst, None, "internal", m.group(0)))

    # 2. egyedi szakasz hivatkozások
    for m in SECTION_REF_PATTERN.finditer(text):
        num = m.group("num")
        raw = m.group(0).strip()
        window = text[max(0, m.start() - 40): m.start()]

        if EXTERNAL_MARKER.search(window):
            dst = normalize_section_number(num)
            key = ("ext", dst, raw)
            if key not in seen:
                seen.add(key)
                refs.append((dst, None, "external", raw))
            continue

        if is_self_reference(src_section_number, num):
            continue

        dst = normalize_section_number(num)
        cross_topic = detect_cross_law(window)
        if cross_topic and cross_topic != src_topic:
            ref_type = "cross_law"
            dst_topic = cross_topic
        else:
            ref_type = "internal"
            dst_topic = None

        key = (ref_type, dst, dst_topic)
        if key in seen:
            continue
        seen.add(key)
        refs.append((dst, dst_topic, ref_type, raw))

    return refs

def extract_all_references():
    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        cursor.execute("""
            WITH version_dates AS (
                SELECT id AS version_id, law_id, valid_from,
                    (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
                FROM law_versions
            )
            SELECT ls.id, lv.law_id, l.topic, ls.section_number, ls.content,
                   vd.valid_from, vd.valid_to, ls.version_id
            FROM law_sections ls
            JOIN version_dates vd ON ls.version_id = vd.version_id
            JOIN law_versions lv ON ls.version_id = lv.id
            JOIN laws l ON lv.law_id = l.id
            WHERE lv.processing_status IN ('extracted', 'processed')
              AND lv.valid_from <= CURRENT_DATE
              AND (vd.valid_to IS NULL OR vd.valid_to >= CURRENT_DATE)
            ORDER BY l.topic, ls.section_number;
        """)
        sections = cursor.fetchall()
        print(f"Feldolgozandó szakaszok: {len(sections)}")

        total_edges = 0
        type_stats = {"internal": 0, "cross_law": 0, "external": 0}
        no_ref_sections = 0
        sample = []
        rows_to_insert = []

        for s_id, law_id, topic, sec_num, content, valid_from, valid_to, version_id in sections:
            refs = extract_references_from_text(content, sec_num, topic)
            if not refs:
                no_ref_sections += 1
                continue
            for dst, dst_topic, ref_type, raw in refs:
                type_stats[ref_type] = type_stats.get(ref_type, 0) + 1
                total_edges += 1
                rows_to_insert.append((
                    law_id, sec_num, dst_topic, dst, ref_type, raw[:200], valid_from, valid_to, version_id
                ))
                if len(sample) < 30:
                    sample.append({
                        "src": f"{topic} {sec_num}",
                        "dst": f"{dst_topic or topic} {dst}",
                        "type": ref_type,
                        "raw": raw[:60]
                    })

        # Idempotens mentés
        cursor.execute(
            "DELETE FROM section_references WHERE valid_to IS NULL OR valid_to >= CURRENT_DATE;"
        )
        cursor.executemany("""
            INSERT INTO section_references
                (law_id, src_section_number, dst_law_topic, dst_section_number,
                 ref_type, raw_match, valid_from, valid_to, src_version_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
        """, rows_to_insert)
        conn.commit()
        
        print(f"\n{'=' * 70}")
        print(f"Eredmény")
        print(f"{'=' * 70}")
        print(f"Kinyert élek összesen:        {total_edges}")
        print(f"  internal (belső):           {type_stats.get('internal', 0)}")
        print(f"  cross_law (kereszt-tv.):    {type_stats.get('cross_law', 0)}")
        print(f"  external (külső jogszab.):  {type_stats.get('external', 0)}")
        print(f"Szakaszok hivatkozás nélkül:  {no_ref_sections}")
        if len(sections):
            print(f"Átlag él / szakasz:           {total_edges / len(sections):.2f}")

        if sample:
            print(f"\nMinta élek (első {len(sample)}):")
            for s in sample:
                print(f"  [{s['type']:9}] {s['src']:14} -> {s['dst']:16} | \"{s['raw']}\"")

    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    extract_all_references()
