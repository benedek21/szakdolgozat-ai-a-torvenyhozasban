import os
import psycopg2
import networkx as nx
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv("DATABASE_URL")

# a section_references internal éleiből + a hatályos law_sections csomópontjaiból épít irányitott gráfot
# metrikákat számol

# definiciók
# csomópont: egy ma hatályos jogszabályi szakasz
# él: section_references sor
#     - internal: azonos law_id belül, src -> dst
#     - cross_law: ÁFA <-> SZJA között irányitott él

def build_graph(cursor):

    cursor.execute("SELECT id, topic FROM laws;")
    topic_to_law_id = {topic: law_id for law_id, topic in cursor.fetchall()}

    # csomópontok lekérdezése 
    cursor.execute("""
        WITH version_dates AS (
            SELECT id AS version_id, law_id, valid_from,
                (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        )
        SELECT lv.law_id, ls.section_number
        FROM law_sections ls
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        WHERE lv.processing_status IN ('extracted', 'processed')
          AND lv.valid_from <= CURRENT_DATE
          AND (vd.valid_to IS NULL OR vd.valid_to >= CURRENT_DATE)
        ORDER BY lv.law_id, ls.section_number;
    """)
    node_rows = cursor.fetchall()

    G = nx.DiGraph()
    for law_id, section_number in node_rows:
        G.add_node((law_id, section_number))

    # élek lekérdezése
    cursor.execute("""
        SELECT law_id, src_section_number, dst_section_number, ref_type, dst_law_topic
        FROM section_references
        WHERE ref_type IN ('internal', 'cross_law')
          AND (valid_to IS NULL OR valid_to >= CURRENT_DATE);
    """)
    edge_rows = cursor.fetchall()

    edges_added = 0
    edges_skipped = 0
    for law_id, src_sec, dst_sec, ref_type, dst_topic in edge_rows:
        src_node = (law_id, src_sec)

        if ref_type == "cross_law":
            dst_law_id = topic_to_law_id.get(dst_topic)
            if dst_law_id is None:
                edges_skipped += 1
                continue
            dst_node = (dst_law_id, dst_sec)
        else:
            dst_node = (law_id, dst_sec)

        # csak akkor adja hozzá az élt, ha mindkét csomópont létezik a gráfban
        if src_node not in G or dst_node not in G:
            edges_skipped += 1
            continue

        G.add_edge(src_node, dst_node, ref_type=ref_type)
        edges_added += 1

    # a DiGraph összevonja az ismétlődő (src, dst) párokat, ezért a tényleges élszám
    # kevesebb lehet, mint a beolvasott él-sorok száma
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

    components = list(nx.weakly_connected_components(G))

    # determinisztikus sorrend: méret szerint csökkenő, azonos méretnél a benne levő csomópontok rendezett listája szerint
    components.sort(key=lambda comp: (-len(comp), sorted(comp)))

    component_id = {}
    for cid, comp in enumerate(components):
        for node in comp:
            component_id[node] = cid

    metrics = {}
    for node in G.nodes():
        metrics[node] = {
            "in_degree": in_deg.get(node, 0),
            "out_degree": out_deg.get(node, 0),
            "pagerank": pagerank.get(node, 0.0),
            "betweenness": betweenness.get(node, 0.0),
            "component_id": component_id.get(node, 0),
        }
    return metrics, components

def report(cursor, G, metrics, components):

    cursor.execute("SELECT id, topic FROM laws;")
    law_id_to_topic = {law_id: topic for law_id, topic in cursor.fetchall()}

    def label(node):
        law_id, sec = node
        return f"{law_id_to_topic.get(law_id, law_id)} {sec}"

    nodes = list(metrics.keys())

    print(f"\n{'=' * 70}")
    print("Top-10 szakasz PageRank szerint")
    print(f"{'=' * 70}")
    for node in sorted(nodes, key=lambda n: metrics[n]["pagerank"], reverse=True)[:10]:
        m = metrics[node]
        print(f"  {label(node):16} | PR={m['pagerank']:.5f} | be={m['in_degree']:3} | ki={m['out_degree']:3}")

    print(f"\n{'=' * 70}")
    print("Top-10 szakasz betweenness szerint (a legtöbb útvonalon átvezető 'hidak')")
    print(f"{'=' * 70}")
    for node in sorted(nodes, key=lambda n: metrics[n]["betweenness"], reverse=True)[:10]:
        m = metrics[node]
        print(f"  {label(node):16} | BW={m['betweenness']:.5f} | be={m['in_degree']:3} | ki={m['out_degree']:3}")

    print(f"\n{'=' * 70}")
    print("Top-10 szakasz in-degree szerint (a legtöbb hivatkozást gyűjtő szakaszok)")
    print(f"{'=' * 70}")
    for node in sorted(nodes, key=lambda n: metrics[n]["in_degree"], reverse=True)[:10]:
        m = metrics[node]
        print(f"  {label(node):16} | be={m['in_degree']:3} | ki={m['out_degree']:3} | PR={m['pagerank']:.5f}")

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

    rows = []
    for(law_id, section_number), m in metrics.items():
        rows.append((
            law_id, section_number,
            m["in_degree"], m["out_degree"],
            m["pagerank"], m["betweenness"], m["component_id"]
        ))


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
    conn = None
    try:
        conn = psycopg2.connect(DB_URL)
        cursor = conn.cursor()

        G = build_graph(cursor)
        metrics, components = compute_metrics(G)
        report(cursor, G, metrics, components)
        save_metrics(cursor, conn, metrics)

    except Exception as e:
        print(f"Hiba történt: {e}")
        if conn:
            conn.rollback()

    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == "__main__":
    run_graph_analysis()