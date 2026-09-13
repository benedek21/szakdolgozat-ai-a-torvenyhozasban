import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

def run_gap_analysis(dry_run: bool = True):
    #összehasonlítja az egymást követő verziókat törvényenként és feltölti a section_changes táblát
    # args:
    # dry_run: ha True, csak megmutatja az eredményeket, de nem menti el

    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        # összes törvény lekérése
        cursor.execute("SELECT id, short_name FROM laws ORDER BY id;")
        laws = cursor.fetchall()

        total_stats = { 'unchanged': 0, 'modified': 0, 'added': 0, 'removed': 0}

        for law_id, law_name in laws:
            print(f"\n{'=' * 60}")
            print(f"    Törvény: {law_name}")
            print(f"{'=' * 60}")

            # csak a már feldolgozott verziókat veszi figyelembe
            cursor.execute("""
                SELECT id, valid_from
                FROM law_versions
                WHERE law_id = %s AND processing_status IN ('extracted', 'processed')
                ORDER BY valid_from;
            """, (law_id,))
            versions = cursor.fetchall()

            if len(versions) < 2:
                print(f"  Kevesebb mint 2 feldolgozott verzió, kihagyva.")
                continue

            law_stats = { 'unchanged': 0, 'modified': 0, 'added': 0, 'removed': 0}
            law_changes = []   # a törvény összes változásának gyűjtése

            for i in range(len(versions) - 1):
                prev_id, prev_date = versions[i]
                curr_id, curr_date = versions[i + 1]

                print(f"\n  {prev_date} -> {curr_date}")

                # előző verzió szakaszai: {section_number: content_hash}
                cursor.execute("""
                    SELECT section_number, content_hash
                    FROM law_sections
                    WHERE version_id = %s;
                """, (prev_id,))
                prev_sections = dict(cursor.fetchall())

                # jelenlegi verzió szakaszai: {section_number: content_hash}
                cursor.execute("""
                    SELECT section_number, content_hash
                    FROM law_sections
                    WHERE version_id = %s;
                """, (curr_id,))
                curr_sections = dict(cursor.fetchall())

                prev_set = set(prev_sections.keys())
                curr_set = set(curr_sections.keys())

                pair_changes = []

                # közös szakaszok: unchanged vagy modified
                for sec_num in prev_set & curr_set:
                    status = "unchanged" if prev_sections[sec_num] == curr_sections[sec_num] else "modified"
                    pair_changes.append((law_id, sec_num, prev_id, curr_id, status,
                                         prev_sections[sec_num], curr_sections[sec_num]))
 
                for sec_num in prev_set - curr_set:
                    pair_changes.append((law_id, sec_num, prev_id, curr_id, "removed",
                                         prev_sections[sec_num], None))
 
                for sec_num in curr_set - prev_set:
                    pair_changes.append((law_id, sec_num, prev_id, curr_id, "added",
                                         None, curr_sections[sec_num]))
                    
                # statisztikák
                pair_stats = {}
                for change in pair_changes:
                    s = change[4]
                    pair_stats[s] = pair_stats.get(s, 0) + 1
                    law_stats[s] = law_stats.get(s, 0) + 1
                    total_stats[s] = total_stats.get(s, 0) + 1

                print(f"    Változatlan: {pair_stats.get('unchanged', 0)}")
                print(f"    Módosított:  {pair_stats.get('modified', 0)}")
                print(f"    Hozzáadott:  {pair_stats.get('added', 0)}")
                print(f"    Törölt:      {pair_stats.get('removed', 0)}")

                law_changes.extend(pair_changes)

            if not dry_run and law_changes:
                cursor.execute("DELETE FROM section_changes WHERE law_id = %s;", (law_id,))
                cursor.executemany("""
                    INSERT INTO section_changes
                        (law_id, section_number, prev_version_id, curr_version_id,
                         change_status, prev_hash, curr_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                """, law_changes)
                conn.commit()

            print(f"\n  {law_name} összesítő:")
            print(f"    Változatlan: {law_stats.get('unchanged', 0)}")
            print(f"    Módosított:  {law_stats.get('modified', 0)}")
            print(f"    Hozzáadott:  {law_stats.get('added', 0)}")
            print(f"    Törölt:      {law_stats.get('removed', 0)}")
 

        print(f"\n{'=' * 60}")
        print(f"    Végeredmény {'(DRY RUN - nincs mentés)' if dry_run else '(MENTVE)'}")
        print(f"{'=' * 60}")
        total = sum(total_stats.values())
        print(f"Összes összehasonlított sor: {total}")
        print(f"  Változatlan: {total_stats['unchanged']} ({100*total_stats['unchanged']/total if total else 0:.2f}%)")
        print(f"  Módosult:    {total_stats['modified']} ({100*total_stats['modified']/total if total else 0:.2f}%)")
        print(f"  Hozzáadott:  {total_stats['added']} ({100*total_stats['added']/total if total else 0:.2f}%)")
        print(f"  Törölt:      {total_stats['removed']} ({100*total_stats['removed']/total if total else 0:.2f}%)")
        if dry_run:
            print(f"\nDRY RUN módban futott, az eredmények nem kerültek mentésre.")

    except Exception as e:
        print(f"Hiba: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    # először mindig dry_run=True
    #print("DRY RUN futtatás - csak megmutatja az eredményeket, nem menti el:")
    #run_gap_analysis(dry_run=True)

    # ez futtatható élesben, menti az eredményeket:
    print("ÉLES futtatás - változások mentése:")
    run_gap_analysis(dry_run=False)