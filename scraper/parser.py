import fitz # PyMuPDF a PDF olvasáshoz
import re # Regex a daraboláshoz
import os # Fájlkezelés
import psycopg2 # Postgres kapcsolat
import hashlib # hash generálás a fájlokhoz
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

# a törvények lábjegyzeteit legkönnyebben ez alapján a mondat alapján lehet felismerni
FOOTNOTE_APPARATUS_ANCHOR = re.compile(
    r'\d*A törvényt az Országgyűlés a[z]?\s.{0,60}?ülésnapján\s.{0,20}?fogadta el',
    re.DOTALL
)

def strip_footnote_apparatus(full_text: str) -> str:
    # levágja a törvény végén a lábjegyzetet
    m = FOOTNOTE_APPARATUS_ANCHOR.search(full_text)
    if not m:
        return full_text
    return full_text[:m.start()].rstrip()

def normalize_section_number(sec_num: str) -> str:
    # A paragrafusszámot kanonikus "N. §" alakra hozza, hogy ugyanaz a
    # paragrafus verziók között MINDIG azonos section_number-t kapjon.
    # A regex változó whitespace-t engedhet ("14.§", "14.  §", "14 . §"),
    # ez pedig eltérő section_number-t és így eltérő content_hash-t okozna,
    # amitől a gap_analysis.py tévesen 'modified'-nak minősítene egy
    # valójában változatlan szakaszt. Kezeli a "/A", "/B" toldatokat is
    # (pl. "85/A. §").
    if not sec_num:
        return ""
    m = re.match(r'\s*(\d+)(?:\s*/\s*([A-Za-z]))?\s*\.?\s*§', sec_num)
    if not m:
        # ismeretlen forma: legalább a whitespace-t normalizáljuk
        return re.sub(r'\s+', ' ', sec_num).strip()
    number = m.group(1)
    suffix = f"/{m.group(2).upper()}" if m.group(2) else ""
    return f"{number}{suffix}. §"


def generate_hash(law_id, section_num, text):
    # hash-t generál a szövegből (md5 hash). Összefűzve a törvény azonosítót, a paragrafusszámot és a szöveget, így a hash egyedi lesz
    # kisbetűssé alakítás és a szöközök eltávolítása, hogy a minimális különbségek ne számítsanak
    clean_text = f"{law_id}|{section_num}|{text.lower().strip()}"
    return hashlib.md5(clean_text.encode('utf-8')).hexdigest()

def clean_content(text):
    # eltávolítja a felesleges zajt pl dupla szóközök, üres sorok, 
    # szekciók végére ragadt fejezetcímek (pl "Alkalmazási hatály")

    if not text:
        return ""
    
    # sortörések és felesleges szóközözök normalizálása
    # felbontás sorokra, minden sor elejét/végét levágja, és csak a nem üres sorokat tartja meg
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if not lines:
        return ""
    
    # fejezetcímek felismerése és eltávolítása
    # ha az utolsó sor rövid és nem mondatzáró írásjellel végződik, akkor valószínűleg egy fejezetcím
    last_line = lines[-1]
    if len(last_line) < 50 and not last_line.endswith(('.', '!', '?', '”', '"',":",";",")","]",",","}")):
        lines = lines[:-1]

    # visszaalakítja egybefüggő szöveggé, sorokat szóközökkel választva el
    return " ".join(lines)

def process_pending_pdfs():
    conn = None
    try:
        # adatbázis kapcsolat létrehozása
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        # megkeresi a feldolgozatlan pdf verziókat
        cursor.execute("SELECT id, source_pdf_path, law_id FROM law_versions WHERE processing_status = 'pending' ORDER BY id;")
        pending_versions = cursor.fetchall()
        total = len(pending_versions)

        # ha nincs mit csinálni, kilép
        if total == 0:
            print("Nincs feldolgozatlan fájl")
            return
        
        # végigmegy a listán és számolja a haladást
        for index, (v_id, rel_path, law_id) in enumerate(pending_versions, 1):
            full_path = os.path.join("/app/data", rel_path)
            print(f"[{index}/{total}] Feldolgozás: {full_path}")
            
            try:
                # megnyitja a PDF fájlokat
                doc = fitz.open(full_path)
                full_text = ""

                # végiglapozza az összes oldalt és kinyeri belőlük a nyers szöveget
                for page in doc:
                    full_text += page.get_text()

                # törvény végi lábjegyzetek eltávolítása
                full_text = strip_footnote_apparatus(full_text)    

                # regex: csak a sor elején kezdődő mintát fogadja el
                # kiszűri a mondat közbeni hivatkozásokat más paragrafusokra - korábban probklémát okozott
                # a (?:/[A-Z])? elfogja a toldatos paragrafusokat is (pl. "85/A. §"),
                # amelyek egyébként beleragadnának az előző szakasz szövegébe
                section_pattern = r'(?m)^(\d+(?:/[A-Z])?\.\s*§)'

                # a re.split megőrzi a zárójelben lévő csoportot
                sections = re.split(section_pattern, full_text)

                # az első elem a törvény címe és bevezetője, ezt átugorja 
                processed_count = 0
                for i in range (1, len(sections), 2):
                    sec_num = normalize_section_number(sections[i])  # kanonikus "N. §" alak
                    raw_content = sections[i+1].strip() if (i+1) < len(sections) else "" # a paragrafus szövege

                    # ha a szöveg "bekezdése", "pontja" szavakkal kezdődik,
                    # valószínűleg egy hivatkozás töredéke, nem új paragrafus
                    if raw_content.lower().startswith(("bekezdése", "pontja","alpontja")):
                        continue

                    sec_content = clean_content(raw_content)
                    if len(sec_content) > 10:
                        sec_hash = generate_hash(law_id, sec_num, sec_content)

                        # ON CONFLICT: megakadályozza a duplikációt, ha kétszer futna le
                        cursor.execute("""
                            INSERT INTO law_sections (version_id, section_number, content, content_hash)
                            VALUES (%s, %s, %s, %s)
                            ON CONFLICT (version_id, section_number) DO NOTHING;
                        """, (v_id, sec_num, sec_content, sec_hash))
                        processed_count += 1

                # ha a fájl minden paragrafusa bekerült, átállítja a státuszt 'extracted'-re
                cursor.execute("UPDATE law_versions SET processing_status = 'extracted' WHERE id = %s;", (v_id,))

                # fájlonként commitol, hogy ne vesszen el semmi egy hiba esetén
                conn.commit()
                print(f"Sikeresen feldolgozva: {processed_count} paragrafus")

            except Exception as e:
                # ha egy konkrét PDF hibás, azt kiírja, visszagörgeti a változásokat és megy tovább a következő fájlra
                print(f"Hiba történt a fájl ({rel_path}) feldolgozás során: {e}")
                conn.rollback()
    except Exception as e:
        # ez az ág akkor fut le, ha az adatbázis kapcsolat létrehozása nem sikerül
        print(f"Adatbázis hiba történt: {e}")
    finally:
        # a végén bezárja a kapcsolatot, ha létre lett hozva
        if conn:
            cursor.close()
            conn.close()
            print("Adatbázis kapcsolat biztonságosan lezárva")

if __name__ == "__main__":
    process_pending_pdfs()
