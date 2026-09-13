import os
import time  
import psycopg2
from datetime import datetime
from dotenv import load_dotenv

# környezeti változók betöltése
load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

def get_connection():
    retries = 5
    while retries > 0:
        try:
            return psycopg2.connect(DB_URL)
        except psycopg2.OperationalError:
            retries -= 1
            print("Nem sikerült csatlakozni az adatbázishoz. Újrapróbálkozás...")
            time.sleep(10)
    raise Exception("Nem sikerült csatlakozni az adatbázishoz.")

def init_inventory():
    law_types = {
        "afa": {"id": "2007_CXXVII_tv", "name": "ÁFA törvény", "topic": "AFA"},
        "szja": {"id": "1995_CXVII_tv", "name": "SZJA törvény", "topic": "SZJA"}
    }

    conn = get_connection()
    cursor = conn.cursor()

    for folder, info in law_types.items():
        path = f"/app/data/{folder}"

        if not os.path.exists(path):
            print(f"A mappa nem található: {path}")
            continue

        # törvény felvétele a 'laws' táblába
        cursor.execute("""
            INSERT INTO laws (law_identifier, short_name, full_title, topic)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (law_identifier) DO NOTHING;
        """, (info["id"], info["name"], info["name"], info["topic"]))

        cursor.execute("SELECT id FROM laws WHERE law_identifier = %s;", (info["id"],))
        law_id = cursor.fetchone()[0]

        # verziók regisztrálása a 'law_versions' táblába
        files = [f for f in os.listdir(path) if f.endswith('.pdf')]
        for filename in files:
            try:
                # dátum kinyerése a fájlnévből
                date_str = filename.split("_")[0]   # pl. "2024-01-01_afa.pdf" -> "2024-01-01"
                valid_from = datetime.strptime(date_str, "%Y-%m-%d").date()

                cursor.execute("""
                    INSERT INTO law_versions (law_id, valid_from, source_pdf_path)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING;
                """, (law_id, valid_from, f"{folder}/{filename}"))

                print(f"Hozzáadva: {info['topic']} - {valid_from}")
            except Exception as e:
                print(f"Hiba a fájl felvételekor: {filename} - {e}")

    conn.commit()
    cursor.close()
    conn.close()

if __name__ == "__main__":
    print("Fájlok feldolgozása és adatbázis feltöltése...")
    init_inventory()
    print("Feldolgozás befejezve.")
        