import networkx as nx

from main import session, VERSION_DATES, CURRENT_FILTER

# a section_references internal / cross_law éleiből és a hatályos law_sections csomópontjaiból épít irányított gráfot, és metrikákat számol
# csomópont: egy ma hatályos jogszabályi szakasz
# él: section_references sor
#     - internal: azonos law_id belül, src -> dst
#     - cross_law: ÁFA <-> SZJA között irányított él

def build_graph(cursor):
    cursor.execute("SELECT id, topic FROM laws;")
    topic_to_law_id = {topic: law_id for law_id, topic in cursor.fetchall()}

    # csomópont lekérdezése
    cursor.execute(f"""
        WITH {VERSION_DATES}
        SELECT lv.law_id, ls.section_number
        FROM law_sections ls
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        WHERE {CURRENT_FILTER}
        ORDER BY lv.law_id, ls.section_number;
    """)
    G = nx.DiGraph()
    G.add_nodes_from(cursor.fetchall())

    # élek lekérdezése
    cursor.execute("""
        SELECT law_id, src_section_number, dst_section_number, ref_type, dst_law_topic
        FROM section_references
        WHERE ref_type IN ('internal', 'cross_law')
          AND (valid_to IS NULL OR valid_to >= CURRENT_DATE);
    """)
    edges_added = edges_skipped = 0

    for law_id, src_sec, dst_sec, ref_type, dst_topic in cursor.fetchall():
        dst_law_id = topic_to_law_id.get(dst_topic) if ref_type == "cross_law" else law_id
        src_node, dst_node = (law_id, src_sec), (dst_law_id, dst_sec)
        # csak akkor él, ha a céltörvény ismert és mindkét csomópont a gráfban van
        if dst_law_id is None or src_node not in G or dst_node not in G:
            edges_skipped += 1
            continue
        G.add_edge(src_node, dst_node, ref_type=ref_type)
        edges_added += 1

    # a DiGraph összevonja az ismétlődő (src, dst) párokat, ezért a tényleges élszám kevesebb lehet, mint a beolvasott él-sorok száma
    print(f"Csomópontok: {G.number_of_nodes()}")
    print(f"Élek: {G.number_of_edges()}")
    print(f"Beolvasott él-sorok: {edges_added} (ebből duplikált, összevont pár: {edges_added - G.number_of_edges()})")
    print(f"Kihagyott élek: {edges_skipped}")
    return G

def compute_metrics(G):
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    # PageRank: él nélküli gráfnál egyenletes eloszlás
    if G.number_of_edges() == 0:
        n = G.number_of_nodes()
        pagerank = {node: (1.0 / n if n else 0.0) for node in G}
    else:
        try:
            pagerank = nx.pagerank(G)
        except nx.PowerIterationFailedConvergence:
            pagerank = nx.pagerank(G, max_iter=1000)

    betweenness = nx.betweenness_centrality(G)

    # determinisztikus sorrend: méret szerint csökkenő, azonos méretnél a csomópontok rendezett listája szerint
    components = sorted(nx.weakly_connected_components(G), key=lambda comp: (-len(comp), sorted(comp)))
    component_id = {node: cid for cid, comp in enumerate(components) for node in comp}

    metrics = {node: {"in_degree": in_deg.get(node, 0), "out_degree": out_deg.get(node, 0),
                      "pagerank": pagerank.get(node, 0.0), "betweenness": betweenness.get(node, 0.0),
                      "component_id": component_id.get(node, 0)}
               for node in G.nodes()}
    return metrics, components

TOP_LISTS = [
    ("pagerank", "Top-10 szakasz PageRank szerint",
     "PR={pagerank:.5f} | be={in_degree:3} | ki={out_degree:3}"),
    ("betweenness", "Top-10 szakasz betweenness szerint (a legtöbb útvonalon átvezető 'hidak')",
     "BW={betweenness:.5f} | be={in_degree:3} | ki={out_degree:3}"),
    ("in_degree", "Top-10 szakasz in-degree szerint (a legtöbb hivatkozást gyűjtő szakaszok)",
     "be={in_degree:3} | ki={out_degree:3} | PR={pagerank:.5f}"),
]

def report(cursor, G, metrics, components):
    cursor.execute("SELECT id, topic FROM laws;")
    law_id_to_topic = {law_id: topic for law_id, topic in cursor.fetchall()}

    def label(node):
        return f"{law_id_to_topic.get(node[0], node[0])} {node[1]}"

    nodes = list(metrics.keys())
    for key, title, line in TOP_LISTS:
        print(f"\n{'=' * 70}")
        print(title)
        print(f"{'=' * 70}")
        for node in sorted(nodes, key=lambda n: metrics[n][key], reverse=True)[:10]:
            print(f"  {label(node):16} | " + line.format(**metrics[node]))

    print(f"\n{'=' * 70}")
    print("Komponensek")
    print(f"{'=' * 70}")
    print(f"Komponensek száma: {len(components)}")
    for cid, comp in enumerate(components[:10]):
        topics = sorted({str(law_id_to_topic.get(n[0], n[0])) for n in comp})
        print(f"  komponens #{cid}: {len(comp):4} csomópont | törvény(ek): {', '.join(topics)}")
    if len(components) > 10:
        print(f"  ... és további {len(components) - 10} komponens")

    isolated = [n for n in nodes if metrics[n]["in_degree"] == 0 and metrics[n]["out_degree"] == 0]
    print(f"\nIzolált csomópontok: {len(isolated)} / {len(nodes)}")

def save_metrics(cursor, conn, metrics):
    rows = [(law_id, section_number, m["in_degree"], m["out_degree"], m["pagerank"], m["betweenness"],
             m["component_id"]) for (law_id, section_number), m in metrics.items()]
    cursor.executemany("""
        INSERT INTO graph_metrics
            (law_id, section_number, snapshot_date,
             in_degree, out_degree, pagerank, betweenness, component_id)
        VALUES (%s, %s, CURRENT_DATE, %s, %s, %s, %s, %s)
        ON CONFLICT (law_id, section_number, snapshot_date) DO UPDATE
            SET in_degree    = EXCLUDED.in_degree,
                out_degree   = EXCLUDED.out_degree,
                pagerank     = EXCLUDED.pagerank,
                betweenness  = EXCLUDED.betweenness,
                component_id = EXCLUDED.component_id;
    """, rows)
    conn.commit()
    print(f"\nMentve a graph_metrics táblába: {len(rows)}")

def run_graph_analysis():
    with session() as (conn, cursor):
        G = build_graph(cursor)
        metrics, components = compute_metrics(G)
        report(cursor, G, metrics, components)
        save_metrics(cursor, conn, metrics)

if __name__ == "__main__":
    run_graph_analysis()
