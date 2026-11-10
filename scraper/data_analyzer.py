import re

from main import session
from parser import generate_hash


def clean_text_pipeline(text: str) -> str:
    # a teljes tisztítási pipeline
    if not text:
        return ""
    text = re.sub(r'(\w)-\n\s*(\w)', r'\1\2', text)                 # "adó-\nalany" -> "adóalany"
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r' {2,}', ' ', text).strip()
    text = re.sub(r'(\d)\s*\.?\s*§', r'\1. §', text)                # "1§", "1 §", "1.§" -> "1. §"
    return re.sub(r'(\(\d+\))([A-ZÁÉÍÓÖŐÚÜŰ])', r'\1 \2', text)     # "(1)Az" -> "(1) Az"


def run_cleaning():
    # lefuttatja a tisztítást az adatbázison
    with session() as (conn, cursor):
        # szakaszonként a saját law_id + section_number azonosítóval, hogy az új hash a parser sémájával egyezzen
        cursor.execute("""
            SELECT ls.id, lv.law_id, ls.section_number, ls.content
            FROM law_sections ls
            JOIN law_versions lv ON ls.version_id = lv.id
            ORDER BY ls.id;
        """)
        rows = cursor.fetchall()
        changed = 0
        for row_id, law_id, section_number, content in rows:
            cleaned = clean_text_pipeline(content)
            if cleaned != content:
                changed += 1
                # soronkénti frissítés id alapján - nem érinti az azonos szövegű szakaszokat
                cursor.execute("UPDATE law_sections SET content = %s, content_hash = %s WHERE id = %s",
                               (cleaned, generate_hash(law_id, section_number, cleaned), row_id))
        conn.commit()
        print(f"Összes szakasz: {len(rows)}, módosult: {changed}, változatlan: {len(rows) - changed}")


if __name__ == "__main__":
    run_cleaning()
