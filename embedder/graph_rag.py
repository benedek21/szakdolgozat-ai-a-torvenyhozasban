import datetime

def _law_maps(cursor):
    cursor.execute("SELECT id, topic, short_name FROM laws;")
    rows = cursor.fetchall()
    return {
        "topic_to_id": {t: i for i, t, _ in rows},
        "id_to_topic": {i: t for i, t, _ in rows},
        "name_to_id": {n: i for i, _, n in rows},
    }

def section_key(node, maps):
    return f"section:{maps['id_to_topic'].get(node[0])}:{node[1]}"

def subgraph(seed_nodes, rows, edges, maps):
    nodes, seen = [], set()
    for role, items in (("seed", seed_nodes), ("graph", [(maps["name_to_id"].get(r[0]), r[3]) for r in rows])):
        for node in items:
            key = section_key(node, maps)
            if node[0] is not None and key not in seen:
                seen.add(key)
                nodes.append({"key": key, "label": f"{maps['id_to_topic'].get(node[0])} {node[1]}", "role": role})
    return nodes, [e for e in edges if e["src"] in seen and e["dst"] in seen]

def resolve_seed_nodes(cursor, seed_rows, maps=None):
    if maps is None:
        maps = _law_maps(cursor)
    seeds, seen = [], set()
    for row in seed_rows:
        law_id = maps["name_to_id"].get(row[0])
        if law_id is None:
            continue
        key = (law_id, row[3])
        if key not in seen:
            seen.add(key)
            seeds.append(key)
    return seeds

def _validity(alias="sr"):
    return (f"{alias}.valid_from <= %(d)s::date AND ({alias}.valid_to IS NULL OR {alias}.valid_to >= %(d)s::date)")

def _in_degree_map(cursor, target_date):
    cursor.execute(f"""
        SELECT CASE WHEN sr.dst_law_topic IS NULL THEN sr.law_id ELSE lt.id END AS cel_law, sr.dst_section_number, count(*)
        FROM section_references sr
        LEFT JOIN laws lt ON lt.topic = sr.dst_law_topic
        WHERE sr.ref_type IN ('internal', 'cross_law') AND {_validity()}
        GROUP BY 1, 2;
    """, {"d": target_date})
    return {(lid, sec): n for lid, sec, n in cursor.fetchall() if lid is not None}

def _one_hop(cursor, frontier_by_law, target_date, maps):
    found, links = {}, set()
    edges = 0
    for law_id, sections in sorted(frontier_by_law.items()):
        secs = tuple(sorted(sections))
        topic = maps["id_to_topic"].get(law_id)

        cursor.execute(f"""
            SELECT sr.src_section_number, sr.dst_law_topic, sr.dst_section_number
            FROM section_references sr
            WHERE sr.law_id = %(law)s
              AND sr.ref_type IN ('internal', 'cross_law')
              AND sr.src_section_number IN %(secs)s
              AND {_validity()}
        """, {"law": law_id, "secs": secs, "d": target_date})

        for src, dst_topic, dst in cursor.fetchall():
            edges += 1
            dst_law = maps["topic_to_id"].get(dst_topic, law_id) if dst_topic else law_id
            node = (dst_law, dst)
            found[node] = found.get(node, 0) + 1
            links.add(((law_id, src), node))

        cursor.execute(f"""
            SELECT sr.law_id, sr.src_section_number, sr.dst_section_number
            FROM section_references sr
            WHERE sr.ref_type IN ('internal', 'cross_law')
              AND sr.dst_section_number IN %(secs)s
              AND ((sr.dst_law_topic IS NULL AND sr.law_id = %(law)s)
                   OR sr.dst_law_topic = %(topic)s)
              AND {_validity()}
        """, {"law": law_id, "topic": topic, "secs": secs, "d": target_date})

        for src_law, src, dst in cursor.fetchall():
            edges += 1
            node = (src_law, src)
            found[node] = found.get(node, 0) + 1
            links.add((node, (law_id, dst)))

    return found, edges, links

def expand_neighbours(cursor, seeds, target_date=None, hops=1, max_neighbours=8, maps=None):
    if target_date is None:
        target_date = datetime.date.today()
    if maps is None:
        maps = _law_maps(cursor)

    empty = {"seed_count": len(seeds), "edges_scanned": 0, "neighbours_found": 0, "neighbours_kept": 0, "ranking": "nincs", "hops": hops}

    if not seeds:
        return [], dict(empty, seed_count=0)

    seed_set = set(seeds)
    candidates = {}
    frontier = set(seeds)
    edges_all = 0
    links = set()

    for hop in range(1, max(1, hops) + 1):
        frontier_by_law = {}
        for law_id, sec in frontier:
            frontier_by_law.setdefault(law_id, set()).add(sec)

        found, edges, hop_links = _one_hop(cursor, frontier_by_law, target_date, maps)
        edges_all += edges
        links |= hop_links

        new = set()
        for node, relation in found.items():
            if node in seed_set:
                continue
            if node in candidates:
                candidates[node][1] += relation
                continue
            candidates[node] = [hop, relation]
            new.add(node)

        frontier = new
        if not frontier:
            break

    if not candidates:
        return [], dict(empty, edges_scanned=edges_all)

    ranking, pagerank = _pagerank_if_matching_snapshot(cursor, target_date)
    in_degree = {} if ranking == "pagerank" else _in_degree_map(cursor, target_date)

    def sort_key(node):
        hop, relation = candidates[node]
        fo = pagerank.get(node, 0.0) if ranking == "pagerank" else in_degree.get(node, 0)
        return (hop, -fo, -relation, node[0], node[1])

    order = sorted(candidates.keys(), key=sort_key)[:max_neighbours]

    neighbours = []
    for node in order:
        hop = candidates[node][0]
        score = pagerank.get(node, 0.0) if ranking == "pagerank" else in_degree.get(node, 0)
        neighbours.append((node[0], node[1], hop, score, ranking))

    keep = seed_set | set(order)
    stats = {
        "edges": [{"src": section_key(a, maps), "dst": section_key(b, maps), "type": "CITES"}
                  for a, b in sorted(links) if a != b and a in keep and b in keep],
        "seed_count": len(seeds),
        "edges_scanned": edges_all,
        "neighbours_found": len(candidates),
        "neighbours_kept": len(neighbours),
        "ranking": ranking,
        "hops": hops,
    }

    return neighbours, stats

def _pagerank_if_matching_snapshot(cursor, target_date):
    cursor.execute("SELECT max(snapshot_date) FROM graph_metrics;")
    row = cursor.fetchone()
    if not row or row[0] is None or row[0] != target_date:
        return "runtime_in_degree", {}
    cursor.execute("""
        SELECT law_id, section_number, pagerank
        FROM graph_metrics WHERE snapshot_date = %s;
    """, (target_date,))
    return "pagerank", {(l, s): (p or 0.0) for l, s, p in cursor.fetchall()}

def fetch_neighbour_texts(cursor, neighbours, target_date=None, char_budget=0):
    if target_date is None:
        target_date = datetime.date.today()
    rows, used, dropped, dangling, cut = [], 0, 0, 0, 0

    for law_id, section_number, _hop, _score, _ranking in neighbours:
        if used >= char_budget:
            dropped += 1
            continue
        cursor.execute("""
            WITH version_dates AS (
                SELECT id AS version_id, law_id, valid_from,
                    (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
                FROM law_versions
            ),
            hatalyos AS (
                SELECT ls.id AS section_id, l.short_name, vd.valid_from, vd.valid_to,
                       ls.section_number
                FROM law_sections ls
                JOIN version_dates vd ON ls.version_id = vd.version_id
                JOIN law_versions lv ON ls.version_id = lv.id
                JOIN laws l ON lv.law_id = l.id
                WHERE lv.law_id = %(law)s
                  AND ls.section_number = %(sec)s
                  AND lv.valid_from <= %(d)s::date
                  AND (vd.valid_to IS NULL OR vd.valid_to >= %(d)s::date)
                ORDER BY vd.valid_from DESC
                LIMIT 1
            )
            SELECT h.short_name, h.valid_from, h.valid_to, h.section_number, dc.chunk_text
            FROM hatalyos h
            JOIN document_chunks dc ON dc.section_id = h.section_id
            WHERE dc.embedding IS NOT NULL
            ORDER BY dc.chunk_index;
        """, {"law": law_id, "sec": section_number, "d": target_date})
        chunks = cursor.fetchall()
        if not chunks:
            dangling += 1
            continue

        parts = []
        for short_name, vf, vt, sec, txt in chunks:
            extra = len(txt) + (1 if parts else 0)
            if used + extra > char_budget:
                cut += 1
                break
            parts.append(txt)
            used += extra

        if not parts:
            dropped += 1
            continue
        rows.append((chunks[0][0], chunks[0][1], chunks[0][2], chunks[0][3], "\n".join(parts), None))

    return rows, {"chars_used": used, "char_budget": char_budget, "dropped_budget": dropped, "truncated": cut, "dangling": dangling}

