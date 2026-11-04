# A tudásgráf hálózatelemzése (NetworkX): fok, PageRank, betweenness, komponensek,
# és összevetés a tisztán hivatkozási gráffal (hány komponensre esik a szakaszhalmaz).
# A csak fogalmakból álló gráf külön riportot kap hubokkal és hubok nélkül (a Microsoft
# prune_graph remove_ego_nodes megfelelője; hub = lx.is_hub: df / szakaszszám > lx.HUB_MAX_DF_RATIO).
# Futtatás:
#   docker compose run --rm embedder python /app/kg/analysis.py            # legutóbbi kész futás, kg_node_metrics-be ír
#   docker compose run --rm embedder python /app/kg/analysis.py --dry-run  # csak riport

import os
import sys
import json
import argparse
import statistics
from collections import Counter

import networkx as nx

sys.path.insert(0, "/app")

from kg import lexicon as lx
from kg import search as kg_search

DB_URL = os.getenv("DATABASE_URL")
ANALYSIS_EDGE_TYPES = {"MENTIONS", "ABOUT", "DEFINES", "DEFINED_USING", "SAME_TERM", "CITES", "REFERS_TO"}
ANALYSIS_NODE_TYPES = {"section", "concept", "external_act"}   # a többinek nincs éle a fenti típusok között
# a fogalom–fogalom gráf élei: a determinisztikus lexikai élek és a kg.search közös típuskészlete
CONCEPT_GRAPH_EDGE_TYPES = {"DEFINED_USING", "SAME_TERM"} | kg_search.CONCEPT_EDGE_TYPES
TOP_N = 15


def to_digraph(idx, edge_types=None):
    g = nx.DiGraph()
    for k, n in idx.nodes.items():
        if n["type"] in ANALYSIS_NODE_TYPES:
            g.add_node(k, type=n["type"], label=n["label"])
    def add(a, b, etype):
        if g.has_edge(a, b):
            g[a][b]["weight"] += 1.0
        else:
            g.add_edge(a, b, weight=1.0, type=etype)

    for src, edges in idx.out.items():
        for e in edges:
            if edge_types and e["type"] not in edge_types and not kg_search.is_concept_edge(e, idx.nodes):
                continue
            add(src, e["dst"], e["type"])
            if e["type"] == "RELATED":          # irány nélküli él (src < dst csak tárolási sorrend)
                add(e["dst"], src, e["type"])
    return g

def concept_graph(idx, drop_hubs=False):
    g = nx.Graph()
    hubs = sorted(k for k, n in idx.nodes.items() if n["type"] == "concept" and idx._too_generic(k))
    skip = set(hubs) if drop_hubs else set()
    g.add_nodes_from(sorted(k for k, n in idx.nodes.items() if n["type"] == "concept" and k not in skip))
    types = Counter()
    for src in sorted(idx.out):
        for e in idx.out[src]:
            # a g-ben csak fogalom van, így a szerkezeti PART_OF nem kerülhet be
            if e["type"] not in CONCEPT_GRAPH_EDGE_TYPES or src not in g or e["dst"] not in g:
                continue
            types[e["type"]] += 1
            if not g.has_edge(src, e["dst"]):
                g.add_edge(src, e["dst"])
    return g, types, hubs if drop_hubs else []

def concept_report(idx, drop_hubs=False):
    g, types, hubs = concept_graph(idx, drop_hubs)
    label = lambda n: idx.nodes[n]["label"]
    deg = sorted(d for _n, d in g.degree() if d)
    comps = sorted((c for c in nx.connected_components(g) if len(c) > 1), key=lambda c: (-len(c), min(c)))
    pr = nx.pagerank(g, alpha=0.85)
    bt = nx.betweenness_centrality(g, normalized=True)
    nodes = sorted(g.nodes)
    return {
        "hubs_removed": [label(h) for h in hubs],
        "nodes": g.number_of_nodes(), "nodes_with_edge": len(deg), "isolated": g.number_of_nodes() - len(deg),
        "edges": g.number_of_edges(), "edge_types": dict(sorted(types.items())),
        "components": len(comps), "component_sizes": [len(c) for c in comps[:10]],
        "degree": {"min": deg[0], "median": statistics.median(deg), "mean": round(statistics.mean(deg), 2),
                   "max": deg[-1]} if deg else None,
        "top_pagerank": [(label(n), round(pr[n], 5)) for n in sorted(nodes, key=lambda n: (-pr[n], n))[:TOP_N]],
        "top_betweenness": [(label(n), round(bt[n], 5)) for n in sorted(nodes, key=lambda n: (-bt[n], n))[:TOP_N]],
    }

def section_components(idx, via):
    # a szakaszok összefüggősége: csak hivatkozással, ill. hivatkozás + közös fogalom révén
    g = nx.Graph()
    sections = [k for k, n in idx.nodes.items() if n["type"] == "section"]
    g.add_nodes_from(sections)
    for src, edges in idx.out.items():
        for e in edges:
            if e["type"] == "CITES":
                g.add_edge(src, e["dst"])
            elif via == "kg" and (e["type"] == "SAME_TERM" or (
                    e["type"] in ("MENTIONS", "ABOUT", "DEFINES") and
                    idx.nodes[e["dst"]]["type"] == "concept" and not idx._too_generic(e["dst"]))):
                g.add_edge(src, e["dst"])
    comps = [c & set(sections) for c in nx.connected_components(g)]
    comps = [c for c in comps if c]
    isolated = sum(1 for c in comps if len(c) == 1)
    cross = sum(1 for c in comps if len({lx.key_topic(s) for s in c}) > 1)
    return {"components": len(comps), "isolated_sections": isolated,
            "largest": max(len(c) for c in comps), "components_spanning_both_laws": cross}

def analyse(idx):
    g = to_digraph(idx, ANALYSIS_EDGE_TYPES)
    pr = nx.pagerank(g, alpha=0.85, weight="weight")
    ug = g.to_undirected()
    bt = nx.betweenness_centrality(ug, normalized=True)
    comp_id = {}
    for i, comp in enumerate(sorted(nx.weakly_connected_components(g), key=lambda c: (-len(c), min(c)))):
        for n in comp:
            comp_id[n] = i
    metrics = {n: {"degree": ug.degree(n), "in_degree": g.in_degree(n), "out_degree": g.out_degree(n),
                   "pagerank": pr.get(n, 0.0), "betweenness": bt.get(n, 0.0), "component_id": comp_id[n]}
               for n in g.nodes}

    concepts = [n for n in g.nodes if idx.nodes[n]["type"] == "concept"]
    report = {
        "nodes": dict(Counter(idx.nodes[n]["type"] for n in g.nodes)),
        "edges": g.number_of_edges(),
        "weak_components": len(set(comp_id.values())),
        "top_concepts_pagerank": [(idx.nodes[n]["label"], round(pr[n], 5))
                                  for n in sorted(concepts, key=lambda n: (-pr[n], n))[:TOP_N]],
        "top_concepts_betweenness": [(idx.nodes[n]["label"], round(bt[n], 5))
                                     for n in sorted(concepts, key=lambda n: (-bt[n], n))[:TOP_N]],
        "section_connectivity_citation_only": section_components(idx, "citation"),
        "section_connectivity_kg": section_components(idx, "kg"),
        "concept_graph": concept_report(idx),
        "concept_graph_without_hubs": concept_report(idx, drop_hubs=True),
    }
    return metrics, report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import psycopg2
    from psycopg2.extras import execute_values
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    run_id, snapshot = kg_search.resolve_run(cur, args.run_id)
    idx = kg_search.load_index(cur, run_id, snapshot)
    metrics, report = analyse(idx)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    cur.execute("SELECT node_key, id FROM kg_nodes WHERE run_id = %s;", (run_id,))
    id_of = dict(cur.fetchall())
    cur.execute("DELETE FROM kg_node_metrics WHERE run_id = %s;", (run_id,))
    execute_values(cur, """
        INSERT INTO kg_node_metrics (run_id, node_id, degree, in_degree, out_degree, pagerank, betweenness, component_id)
        VALUES %s;""", [(run_id, id_of[k], m["degree"], m["in_degree"], m["out_degree"], m["pagerank"],
                         m["betweenness"], m["component_id"]) for k, m in sorted(metrics.items())])
    conn.commit()
    cur.close()
    conn.close()
    print(f"kg_node_metrics: {len(metrics)} sor (run {run_id})")

if __name__ == "__main__":
    main()
