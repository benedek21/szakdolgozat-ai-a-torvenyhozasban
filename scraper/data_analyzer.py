import psycopg2
import os
import re
import hashlib
from dotenv import load_dotenv

# környezeti változók betöltése a .env fájlból
load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

def pdf_linebreak_hyphenation(text:str ) -> str:
    # kijavítja a pdf-ekből származó sorvégi elválasztási hibákat pl "adó-alany" -> "adóalany"

    if not text:
        return ""
    
    # a "szó-\nszó" mintázatot javítja
    # A \n utáni whitespace-t is eltávolítja
    text = re.sub(r'(\w)-\n\s*(\w)', r'\1\2', text)

    return text
    

def normalize_whitespace(text: str) -> str:
    # normalizálja a whitespaceket:
    # - több szóköz -> egy szóköz
    # - sörtérések -> szóköz
    # - vezető/záró whitespace eltávolítása

    if not text:
        return ""

    # sörtérések szóközzé alakítása
    text = text.replace('\n', ' ').replace('\r', ' ')

    # több szóköz -> egy szóköz
    text = re.sub(r' {2,}', ' ', text)

    # vezető és záró whitespace eltávolítása
    text = text.strip()

    return text

def fix_paragraph_sign_spacing(text: str) -> str:
    # paragrafus jelek normalizálása
    # PDF-ből kinyert szövegben előfordulhat:
    # "1§" -> "1. §"
    # "1 §" -> "1. §"   ( hiányzó pont)
    # "1.§" -> "1. §"   ( hiányzó szóköz )

    if not text:
        return ""
    
    text = re.sub(r'(\d)\s*\.?\s*§', r'\1. §', text)

    return text

def fix_section_numbering(text: str) -> str:
    # bekezdés számozás normalizálása
    # pdf-ből: "(1)" "(2)" stb sokször összeragad a szöveggel:
    # "(1)Az adóalany" - > "(1) Az adóalany"

    if not text:
        return ""
    
    text = re.sub(r'(\(\d+\))([A-ZÁÉÍÓÖŐÚÜŰ])', r'\1 \2', text)
    
    return text

def normalize_cross_references(text: str) -> str:
    # keresztbeutalások egységesítése
    # a jogi szövegekben sokféle hivatkozás-forma előfordulhat, ezeket egységes alakra hozza:
    # "5. § (7) bekezdésének" -> "5. § (7) bek."
    # "3. § (1) bekezdés l) pontja" -> "3. § (1) bek. l) pont"
    # "3. § 89. pontjától" -> "3. § 89. pont"
    # "8. §-a szerinti" -> "8. § szerinti"  (ragozott § eltávolítása)   
    # a saját bekezdésre utaló formákat ("e § (3) bekezdése", "(2)–(4) bekezdésben") nem érinti
   
    if not text:
        return ""
   
    # 1. "N. § (N) bekezdésének/bekezdése/bekezdésben/bekezdést..." -> "N. § (N) bek."
    text = re.sub(
        r'(\d+(?:/[A-Z])?\.\ §(?:\ \(\w+\))?)\s*bekezdés\w*',
        lambda m: m.group(1) + ' bek.',
        text
    )
   
    # 2. "N § (N) bek. N) pontja/pontján/pontjának..." -> "N § (N) bek. N) pont"
    text = re.sub(
        r'(\d+(?:/[A-Z])?\.\ §[^,;\.]{0,30})\s+([a-záéíóöőúüű\d]\))\s+pont\w*',
        lambda m: m.group(1) + ' ' + m.group(2) + ' pont',
        text
    )
   
    # 3. "N § N. pontjától/pontja/pontjának..." (bekezdés nélkül) -> "N. § N. pont"
    text = re.sub(
        r'(\d+(?:/[A-Z])?\.\ §)\s+(\d+\.)\s+pont\w*',
        lambda m: m.group(1) + ' ' + m.group(2) + ' pont',
        text
    )
   
    # 4. ragozott §: "N. §-a/§-ában/§-ával..." -> "N. §"
    text = re.sub(r'(\d+(?:/[A-Z])?\.\ §)-\w+', r'\1', text)

    # 5. whitespace normalizálása § körül
    text = re.sub(r'(\d+)\s*\.\s*§', r'\1. §', text)
   
    return text

 

def clean_text_pipeline(text: str) -> str:
    # a teljes tisztítási pipeline - sorrendben alkalmazza a javításokat

    # a sorrend fontos:
    # Először a sorvégi elválaszások javítása ( mielőtt a sortörések eltávolításra kerülnek )
    # utána a whitespacek normalizálása
    # végül a kisebb formázási hibák javítása

    if not text:
        return ""
    
    text = pdf_linebreak_hyphenation(text)
    text = normalize_whitespace(text)
    text = fix_paragraph_sign_spacing(text)
    text = fix_section_numbering(text)
    #text = normalize_cross_references(text)
    
    return text

def generate_section_hash(law_id, section_number: str, text: str) -> str:
    # FONTOS: ennek pontosan egyeznie kell a parser.py generate_hash sémájával,
    # különben a gap_analysis.py a régi és új hash-eket keverné és a
    # változáskövetés (modified/unchanged) besorolása elromlana.
    # Séma: "law_id|section_number|text.lower().strip()"
    clean_text = f"{law_id}|{section_number}|{text.lower().strip()}"
    return hashlib.md5(clean_text.encode('utf-8')).hexdigest()


def run_cleaning(dry_run: bool = True):
    # lefuttatja a tisztítást az adatbázison
    # args: 
    # dry_run: ha True, akkor megmutatja a változásokat, de nem menti el.

    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        print("Tisztítandó adatok lekérdezése")
        # Minden szakaszt külön dolgozunk fel, a saját law_id + section_number
        # azonosítójával, hogy az új hash a parser sémájával egyezzen.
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

            if cleaned != content:
                changed_count += 1

                # az első 100 változást tárolja a megjelenítéshez
                if len(sample_changes) < 100:
                    sample_changes.append({
                        'original': content[:200],
                        'cleaned': cleaned[:200]
                    })

                if not dry_run:
                    # új hash a parser sémájával (law_id|section_number|text),
                    # és soronkénti frissítés id alapján – így nem érint
                    # véletlenül azonos szövegű más szakaszokat
                    new_hash = generate_section_hash(law_id, section_number, cleaned)
                    cursor.execute(
                        "UPDATE law_sections SET content = %s, content_hash = %s WHERE id = %s",
                        (cleaned, new_hash, row_id)
                    )
        
        # eredmények megjelenítése
        print(f"\n{'=' * 60}")
        print(f"EREDMÉNY {'(DRY RUN - nincs mentés)' if dry_run else '(MENTVE)'}")

        print(f"{'=' * 60}")
        print(f"Összes rekord:    {len(rows)}")
        print(f"Módosult volna:   {changed_count}")
        print(f"Változatlan:      {len(rows) - changed_count}")

        if sample_changes:
            print(f"\nMINTA VÁLTOZÁSOK (első {len(sample_changes)}):")
            for i, change in enumerate(sample_changes, 1):
                print(f"\n--- {i}. változás ---")
                print(f"ELŐTTE: {change['original']}")
                print(f"UTÁNA:  {change['cleaned']}") 

        if not dry_run:
            conn.commit()
            print(f"\nMentés sikeres.")
        else:
            print(f"\nDRY RUN módban futtattad. A változások NEM lettek mentve.")
            print(f"Az éles futtatáshoz: run_cleaning(dry_run=False)")

    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    # ELŐSZÖR mindig dry_run=True
    #print("DRY RUN futtatás - csak megmutatja a változásokat, nem menti el:")
    #run_cleaning(dry_run=True)
    
    # Ha elégedett vagy az eredménnyel, kommenteld ki a fentit és futtasd ezt:
    print("ÉLES futtatás - változások mentése:")
    run_cleaning(dry_run=False)   