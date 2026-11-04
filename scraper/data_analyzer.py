import re

from main import session
from parser import generate_hash


def clean_text_pipeline(text: str) -> str:
    # a teljes tisztítási pipeline; a sorrend fontos: előbb a sorvégi elválasztás (mielőtt a sortörések
    # eltűnnek), utána a whitespace, végül a kisebb formázási hibák
    if not text:
        return ""
    text = re.sub(r'(\w)-\n\s*(\w)', r'\1\2', text)                 # "adó-\nalany" -> "adóalany"
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r' {2,}', ' ', text).strip()
    text = re.sub(r'(\d)\s*\.?\s*§', r'\1. §', text)                # "1§", "1 §", "1.§" -> "1. §"
    return re.sub(r'(\(\d+\))([A-ZÁÉÍÓÖŐÚÜŰ])', r'\1 \2', text)     # "(1)Az" -> "(1) Az"


def run_cleaning(dry_run: bool = True):
    # lefuttatja a tisztítást az adatbázison; dry_run: csak megmutatja a változásokat, nem menti el
    with session() as (conn, cursor):
        print("Tisztítandó adatok lekérdezése")
        # szakaszonként a saját law_id + section_number azonosítóval, hogy az új hash a parser sémájával egyezzen
        cursor.execute("""
            SELECT ls.id, lv.law_id, ls.section_number, ls.content
            FROM law_sections ls
            JOIN law_versions lv ON ls.version_id = lv.id
            ORDER BY ls.id;
        """)
        rows = cursor.fetchall()
        print(f"{len(rows)} szakasz található")

        changed_count = 0
        sample_changes = []
        for row_id, law_id, section_number, content in rows:
            cleaned = clean_text_pipeline(content)
            if cleaned == content:
                continue
            changed_count += 1
            if len(sample_changes) < 100:
                sample_changes.append((content[:200], cleaned[:200]))
            if not dry_run:
                # soronkénti frissítés id alapján: nem érint azonos szövegű más szakaszokat
                cursor.execute(
                    "UPDATE law_sections SET content = %s, content_hash = %s WHERE id = %s",
                    (cleaned, generate_hash(law_id, section_number, cleaned), row_id)
                )

        print(f"\n{'=' * 60}")
        print(f"EREDMÉNY {'(DRY RUN - nincs mentés)' if dry_run else '(MENTVE)'}")
        print(f"{'=' * 60}")
        print(f"Összes rekord:    {len(rows)}")
        print(f"Módosult volna:   {changed_count}")
        print(f"Változatlan:      {len(rows) - changed_count}")

        if sample_changes:
            print(f"\nMINTA VÁLTOZÁSOK (első {len(sample_changes)}):")
            for i, (original, cleaned) in enumerate(sample_changes, 1):
                print(f"\n--- {i}. változás ---")
                print(f"ELŐTTE: {original}")
                print(f"UTÁNA:  {cleaned}")

        if not dry_run:
            conn.commit()
            print(f"\nMentés sikeres.")
        else:
            print(f"\nDRY RUN módban futtattad. A változások NEM lettek mentve.")
            print(f"Az éles futtatáshoz: run_cleaning(dry_run=False)")


if __name__ == "__main__":
    print("ÉLES futtatás - változások mentése:")
    run_cleaning(dry_run=False)
