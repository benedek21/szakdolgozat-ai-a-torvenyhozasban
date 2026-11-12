from main import session

STATUS_LABELS = [("unchanged", "Változatlan: "), ("modified", "Módosított: "), ("added", "Hozzáadott: "), ("removed", "Törölt: ")]


def print_counts(stats, indent):
    """Kiírja az állapotonkénti (új, törölt, módosult, változatlan) szakaszszámokat."""
    for status, label in STATUS_LABELS:
        print(f"{indent}{label}{stats.get(status, 0)}")


def section_hashes(cursor, version_id):
    """Egy verzió szakaszainak tartalom-ujjlenyomata: ``{szakaszszám: hash}``."""
    cursor.execute("SELECT section_number, content_hash FROM law_sections WHERE version_id = %s;", (version_id,))
    return dict(cursor.fetchall())


def run_gap_analysis():
    """Törvényenként összeveti az egymást követő verziókat, és feltölti a ``section_changes`` táblát."""
    with session() as (conn, cursor):
        cursor.execute("SELECT id, short_name FROM laws ORDER BY id;")
        laws = cursor.fetchall()
        total_stats = {status: 0 for status, _ in STATUS_LABELS}

        for law_id, law_name in laws:
            print(f"\n{'=' * 60}")
            print(f"    Törvény: {law_name}")
            print(f"{'=' * 60}")

            # csak a már feldolgozott verziók
            cursor.execute("""
                SELECT id, valid_from
                FROM law_versions
                WHERE law_id = %s AND processing_status IN ('extracted', 'processed')
                ORDER BY valid_from;
            """, (law_id,))
            versions = cursor.fetchall()

            law_stats = {status: 0 for status, _ in STATUS_LABELS}
            law_changes = []
            for (prev_id, prev_date), (curr_id, curr_date) in zip(versions, versions[1:]):
                print(f"\n  {prev_date} -> {curr_date}")
                prev, curr = section_hashes(cursor, prev_id), section_hashes(cursor, curr_id)

                pair_changes = []
                for sec_num in prev.keys() | curr.keys():
                    p, c = prev.get(sec_num), curr.get(sec_num)
                    status = ("added" if sec_num not in prev else "removed" if sec_num not in curr else "unchanged" if p == c else "modified")
                    pair_changes.append((law_id, sec_num, prev_id, curr_id, status, p, c))

                pair_stats = {}
                for change in pair_changes:
                    for stats in (pair_stats, law_stats, total_stats):
                        stats[change[4]] = stats.get(change[4], 0) + 1
                print_counts(pair_stats, "    ")
                law_changes.extend(pair_changes)

            if law_changes:
                cursor.execute("DELETE FROM section_changes WHERE law_id = %s;", (law_id,))
                cursor.executemany("""
                    INSERT INTO section_changes
                        (law_id, section_number, prev_version_id, curr_version_id,
                         change_status, prev_hash, curr_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                """, law_changes)
                conn.commit()

            print(f"\n  {law_name} összesítő:")
            print_counts(law_stats, "    ")

        total = sum(total_stats.values())
        print(f"\nÖsszes összehasonlított sor: {total}")
        for status, label in STATUS_LABELS:
            print(f"  {label}{total_stats[status]} ({100 * total_stats[status] / total if total else 0:.2f}%)")


if __name__ == "__main__":
    run_gap_analysis()
