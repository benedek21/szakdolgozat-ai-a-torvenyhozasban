import os
import time
from contextlib import contextmanager
from datetime import datetime

import psycopg2
from dotenv import load_dotenv

# környezeti változók betöltése
load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

# verziónkénti hatályosság: a valid_to a következő verzió valid_from-ja előtti nap
VERSION_DATES = """version_dates AS (
    SELECT id AS version_id, law_id, valid_from,
        (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
    FROM law_versions
)"""

# a ma hatályos, feldolgozott verziók szűrője
CURRENT_FILTER = """lv.processing_status IN ('extracted', 'processed')
  AND lv.valid_from <= CURRENT_DATE
  AND (vd.valid_to IS NULL OR vd.valid_to >= CURRENT_DATE)"""

@contextmanager
def session():
    """Adatbázis-kapcsolat a scraper-lépéseknek, ``with session() as (conn, cursor)`` alakban.

    Hibánál kiírja a kivételt és visszagörget (a kivételt elnyeli), a végén lezárja a kapcsolatot.
    """
    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()
        yield conn, cursor
    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

LAW_TYPES = {"afa": {"id": "2007_CXXVII_tv", "name": "ÁFA törvény", "topic": "AFA"}, "szja": {"id": "1995_CXVII_tv", "name": "SZJA törvény", "topic": "SZJA"}}

def get_connection():
    """Kapcsolódik az adatbázishoz; legfeljebb 5 próba, 10 másodperc szünettel, utána kivételt dob."""
    for _ in range(5):
        try:
            return psycopg2.connect(DB_URL)
        except psycopg2.OperationalError:
            print("Nem sikerült csatlakozni az adatbázishoz. Újrapróbálkozás...")
            time.sleep(10)
    raise Exception("Nem sikerült csatlakozni az adatbázishoz.")

def init_inventory():
    """Regisztrálja a ``data/`` mappák PDF-jeit a ``laws`` és ``law_versions`` táblákba.

    A verzió hatálykezdete a fájlnév elejéről jön (``YYYY-MM-DD_*.pdf``). A végén összeveti a lemezt és az
    adatbázist, és kiírja az eltéréseket (rossz fájlnév, hiányzó fájl, nem regisztrált fájl).
    """

    conn = get_connection()
    cursor = conn.cursor()
    problems = []

    for folder, info in LAW_TYPES.items():
        path = f"/app/data/{folder}"

        if not os.path.exists(path):
            print(f"A mappa nem található: {path}")
            problems.append(f"{folder}: a mappa nem létezik")
            continue

        # törvény felvétele a 'laws' táblába
        cursor.execute("""
            INSERT INTO laws (law_identifier, short_name, full_title, topic)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (law_identifier) DO NOTHING;
        """, (info["id"], info["name"], info["name"], info["topic"]))

        cursor.execute("SELECT id FROM laws WHERE law_identifier = %s;", (info["id"],))
        law_id = cursor.fetchone()[0]

        files = sorted(f for f in os.listdir(path) if f.endswith(".pdf"))
        inserted = 0
        already = 0

        for filename in files:
            # dátum kinyerése a fájlnévből, pl. "2024-01-01_afa.pdf" -> 2024-01-01
            try:
                date_str = filename.split("_")[0]
                valid_from = datetime.strptime(date_str, "%Y-%m-%d").date()
            except ValueError as e:
                print(f"  ROSSZ FÁJLNÉV (kihagyva): {filename} - {e}")
                problems.append(f"{folder}/{filename}: nem 'YYYY-MM-DD_*.pdf' alakú")
                continue

            cursor.execute("""
                INSERT INTO law_versions (law_id, valid_from, source_pdf_path)
                VALUES (%s, %s, %s)
                ON CONFLICT (law_id, valid_from) DO NOTHING;
            """, (law_id, valid_from, f"{folder}/{filename}"))

            # a rowcount pontosan megmondja beszúrt-e a sor.
            if cursor.rowcount == 1:
                inserted += 1
            else:
                already += 1

        conn.commit()   # mappánként commit

        cursor.execute("SELECT source_pdf_path FROM law_versions WHERE law_id = %s;", (law_id,))
        in_db = {r[0] for r in cursor.fetchall()}
        on_disk = {f"{folder}/{f}" for f in files}

        print(f"\n{info['topic']}: {len(files)} PDF a lemezen | {len(in_db)} verzió a DB-ben (most beszúrva: {inserted}, már létezett: {already})")

        for p in sorted(in_db - on_disk):
            print(f"  Figyelem: a DB-ben szerepel, de a fájl nincs meg: {p}")
            problems.append(f"{p}: a DB-ben van, de a fájl nem létezik")

        for p in sorted(on_disk - in_db):
            print(f"  Figyelem: a fájl megvan, de nem került a DB-be: {p}")
            problems.append(f"{p}: a fájl megvan, de nincs regisztrálva")

    cursor.close()
    conn.close()
    return problems

if __name__ == "__main__":
    print("Fájlok feldolgozása és adatbázis feltöltése...")
    init_inventory()
    print("Feldolgozás befejezve.")
