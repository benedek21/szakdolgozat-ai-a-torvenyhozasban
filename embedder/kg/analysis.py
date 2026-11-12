# A tudásgráf hálózatelemzése - fok, PageRank, betweenness, komponensek, és összevetés a tisztán hivatkozási gráffal

import os
import sys
import json
import argparse
import statistics
from collections import Counter

import networkx as nx
import igraph as ig
import leidenalg

sys.path.insert(0, "/app")

from kg import lexicon as lx
from kg import search as kg_search

DB_URL = os.getenv("DATABASE_URL")
ANALYSIS_EDGE_TYPES = {"MENTIONS", "ABOUT", "DEFINES", "DEFINED_USING", "SAME_TERM", "CITES", "REFERS_TO"}
ANALYSIS_NODE_TYPES = {"section", "concept", "external_act"}
CONCEPT_GRAPH_EDGE_TYPES = {"DEFINED_USING", "SAME_TERM"} | kg_search.CONCEPT_EDGE_TYPES
TOP_N = 15
LEIDEN_SEED = 42


def to_digraph(idx, edge_types=None):
    """Irányított, súlyozott NetworkX-gráf a tudásgráf elemzett csomópontjaiból és a megadott éltípusokból."""
    g = nx.DiGraph()
    for k, n in idx.nodes.items():
        if n["type"] in ANALYSIS_NODE_TYPES:
            g.add_node(k, type=n["type"], label=n["label"])
    def add(a, b, etype):
        """Élt ad a gráfhoz; ismételt élnél a súly nő."""
        if g.has_edge(a, b):
            g[a][b]["weight"] += 1.0
        else:
            g.add_edge(a, b, weight=1.0, type=etype)

    for src, edges in idx.out.items():
        for e in edges:
            if edge_types and e["type"] not in edge_types and not kg_search.is_concept_edge(e, idx.nodes):
                continue
            add(src, e["dst"], e["type"])
            if e["type"] == "RELATED":          # irány nélküli él
                add(e["dst"], src, e["type"])
    return g

def concept_graph(idx, drop_hubs=False):
    """Irány nélküli fogalomgráf a fogalom–fogalom élekből.

    ``drop_hubs``: a túl általános (hub) fogalmak kimaradnak. Visszatérés: ``(gráf, éltípusok száma, hubok)``.
    """
    g = nx.Graph()
    hubs = sorted(k for k, n in idx.nodes.items() if n["type"] == "concept" and idx._too_generic(k))
    skip = set(hubs) if drop_hubs else set()
    g.add_nodes_from(sorted(k for k, n in idx.nodes.items() if n["type"] == "concept" and k not in skip))
    types = Counter()
    for src in sorted(idx.out):
        for e in idx.out[src]:
            if e["type"] not in CONCEPT_GRAPH_EDGE_TYPES or src not in g or e["dst"] not in g:
                continue
            types[e["type"]] += 1
            if not g.has_edge(src, e["dst"]):
                g.add_edge(src, e["dst"])
    return g, types, hubs if drop_hubs else []

def concept_report(idx, drop_hubs=False):
    """A fogalomgráf riportja: fokszám-eloszlás, komponensek, PageRank és betweenness szerinti top-fogalmak."""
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
    """A szakaszok összefüggősége csak hivatkozással (``via='cites'``), vagy hivatkozással és közös fogalommal."""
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
    return {"components": len(comps), "isolated_sections": isolated, "largest": max(len(c) for c in comps), "components_spanning_both_laws": cross}

def community_graph(idx):
    """A Leiden-közösségkereséshez használt irány nélküli, súlyozott gráf (szerkezeti élek és hubok nélkül)."""
    keep = lambda k: idx.nodes[k]["type"] in ANALYSIS_NODE_TYPES and not (idx.nodes[k]["type"] == "concept" and idx._too_generic(k))
    g = nx.Graph()
    g.add_nodes_from(sorted(k for k in idx.nodes if keep(k)))
    for src in sorted(idx.out):
        for e in idx.out[src]:
            a, b = src, e["dst"]
            if e["method"] == "structure" or a == b or a not in g or b not in g:
                continue
            if e["type"] not in ANALYSIS_EDGE_TYPES and not kg_search.is_concept_edge(e, idx.nodes):
                continue
            g.add_edge(a, b, weight=g[a][b]["weight"] + 1.0 if g.has_edge(a, b) else 1.0)
    return g

def leiden(g, initial=None):
    """Leiden-közösségek (modularitás), determinisztikus csomópont- és élsorrenddel.

    ``initial``: kezdő tagság (warm start). Visszatérés: ``({csomópontkulcs: közösség}, modularitás)``.
    """
    nodes = sorted(g.nodes)
    pos = {n: i for i, n in enumerate(nodes)}
    edges = sorted((min(pos[a], pos[b]), max(pos[a], pos[b]), d["weight"]) for a, b, d in g.edges(data=True))
    h = ig.Graph(n=len(nodes), edges=[(a, b) for a, b, _w in edges])
    h.es["weight"] = [w for _a, _b, w in edges]
    init = None
    if initial:
        initial, nxt = dict(initial), max(initial.values(), default=-1) + 1
        for n in nodes:
            if n not in initial:
                initial[n], nxt = nxt, nxt + 1
        init = [initial[n] for n in nodes]
    part = leidenalg.find_partition(h, leidenalg.ModularityVertexPartition, weights="weight", initial_membership=init, n_iterations=-1, seed=LEIDEN_SEED)
    return {n: part.membership[i] for i, n in enumerate(nodes)}, part.modularity

def _compare(m1, m2, keys):
    """Két közösségfelosztás összevetése a közös csúcsokon: NMI és korrigált Rand-index; két csúcs alatt ``None``."""
    keys = sorted(keys)
    if len(keys) < 2:
        return None
    ids = lambda m: [{v: i for i, v in enumerate(sorted({m[k] for k in keys}, key=str))}[m[k]] for k in keys]
    a, b = ids(m1), ids(m2)
    return {"n": len(keys), "nmi": round(ig.compare_communities(a, b, method="nmi"), 4), "ari": round(ig.compare_communities(a, b, method="adjusted_rand"), 4)}

def chapter_of(idx):
    """Szakasz -> közvetlen szülő (fejezet vagy törvény) a ``PART_OF`` él szerint."""
    return {k: next((e["dst"] for e in idx.out[k] if e["type"] == "PART_OF"), lx.key_topic(k)) for k, n in idx.nodes.items() if n["type"] == "section"}

def community_report(idx, g, membership, modularity):
    """A közösségek riportja: méretek, a legerősebb tagok, összevetés a fejezetbeosztással."""
    linked = {n for n in g.nodes if g.degree(n)}
    comms = {}
    for n in sorted(linked):
        comms.setdefault(membership[n], []).append(n)
    big = sorted(comms.values(), key=lambda c: (-len(c), c[0]))
    wdeg = dict(g.degree(weight="weight"))
    label = lambda n: idx.nodes[n]["label"]
    top = [{"size": len(c), "sections": sum(idx.nodes[n]["type"] == "section" for n in c),
            "laws": sorted({lx.key_topic(n) for n in c if idx.nodes[n]["type"] != "external_act"}),
            "top_concepts": [label(n) for n in sorted((n for n in c if idx.nodes[n]["type"] == "concept"),
                                                      key=lambda n: (-wdeg[n], n))[:5]]}
           for c in big[:10]]
    chap = chapter_of(idx)
    return {"graph_nodes": g.number_of_nodes(), "graph_edges": g.number_of_edges(), "linked_nodes": len(linked),
            "communities": len(big), "communities_gt1": sum(len(c) > 1 for c in big),
            "modularity": round(modularity, 4), "largest": [len(c) for c in big[:10]],
            "vs_chapters": _compare(membership, chap, linked & set(chap)), "top": top}

def run_leiden(idx):
    """Leiden a futás közösségi gráfján; ellenőrzi, hogy kétszer futtatva azonos-e."""
    g = community_graph(idx)
    membership, q = leiden(g)
    assert leiden(g)[0] == membership, "a Leiden nem determinisztikus"
    return membership, community_report(idx, g, membership, q)

def history(cur):
    """Leiden minden kész futáson az előző tagsággal indítva (warm start), és a szomszédos futások összevetése."""
    cur.execute("SELECT id, snapshot_date FROM kg_runs WHERE status = 'ready' ORDER BY snapshot_date, id;")
    runs = cur.fetchall()
    graphs, union = [], nx.Graph()
    for run_id, snap in runs:
        idx = kg_search.load_index(cur, run_id)
        g = community_graph(idx)
        graphs.append((run_id, snap, g, chapter_of(idx)))
        union.add_nodes_from(g.nodes)
        for a, b, d in g.edges(data=True):
            union.add_edge(a, b, weight=max(d["weight"], union[a][b]["weight"]) if union.has_edge(a, b) else d["weight"])
    union_m, _q = leiden(union)
    rows, prev_warm, prev_cold, prev_linked = [], None, None, set()
    for run_id, snap, g, chap in graphs:
        warm, q = leiden(g, prev_warm)
        cold, _qc = leiden(g)
        linked = {n for n in g.nodes if g.degree(n)}
        common = linked & prev_linked
        rows.append({"run_id": run_id, "snapshot": str(snap), "nodes": len(linked), "edges": g.number_of_edges(),
                     "communities_gt1": sum(c > 1 for c in Counter(warm[n] for n in linked).values()),
                     "modularity_warm": round(q, 4),
                     "warm_vs_prev": _compare(warm, prev_warm, common) if prev_warm else None,
                     "cold_vs_prev": _compare(cold, prev_cold, common) if prev_cold else None,
                     "warm_vs_union": _compare(warm, union_m, linked),
                     "warm_vs_chapters": _compare(warm, chap, linked & set(chap))})
        prev_warm, prev_cold, prev_linked = warm, cold, linked
    return {"runs": len(runs), "union_nodes": union.number_of_nodes(), "union_edges": union.number_of_edges(), "snapshots": rows}

def analyse(idx):
    """Egy futás hálózati metrikái: PageRank, betweenness, komponensek és Leiden-közösségek.

    Visszatérés: ``(csomópontonkénti metrikák, riport)``.
    """
    g = to_digraph(idx, ANALYSIS_EDGE_TYPES)
    pr = nx.pagerank(g, alpha=0.85, weight="weight")
    ug = g.to_undirected()
    bt = nx.betweenness_centrality(ug, normalized=True)
    comp_id = {}
    for i, comp in enumerate(sorted(nx.weakly_connected_components(g), key=lambda c: (-len(c), min(c)))):
        for n in comp:
            comp_id[n] = i
    community, communities = run_leiden(idx)
    metrics = {n: {"degree": ug.degree(n), "in_degree": g.in_degree(n), "out_degree": g.out_degree(n),
                   "pagerank": pr.get(n, 0.0), "betweenness": bt.get(n, 0.0), "component_id": comp_id[n],
                   "community_id": community.get(n)}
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
        "leiden": communities,
    }
    return metrics, report

def main():
    """Parancssor: egy futás (alapból a legutóbbi kész) metrikái a ``kg_node_metrics`` táblába, vagy ``--history``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, default=None)
    ap.add_argument("--history", action="store_true", help="Leiden minden kész futáson (warm start), csak olvas")
    args = ap.parse_args()

    import psycopg2
    from psycopg2.extras import execute_values
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    if args.history:
        print(json.dumps(history(cur), ensure_ascii=False, indent=2))
        return
    run_id = kg_search.resolve_run(cur, args.run_id)[0]
    idx = kg_search.load_index(cur, run_id)
    metrics, report = analyse(idx)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    cur.execute("SELECT node_key, id FROM kg_nodes WHERE run_id = %s;", (run_id,))
    id_of = dict(cur.fetchall())
    cur.execute("DELETE FROM kg_node_metrics WHERE run_id = %s;", (run_id,))
    execute_values(cur, """
        INSERT INTO kg_node_metrics (run_id, node_id, degree, in_degree, out_degree, pagerank, betweenness, component_id,
                                     community_id)
        VALUES %s;""", [(run_id, id_of[k], m["degree"], m["in_degree"], m["out_degree"], m["pagerank"],
                         m["betweenness"], m["component_id"], m["community_id"]) for k, m in sorted(metrics.items())])
    conn.commit()
    cur.close()
    conn.close()
    print(f"kg_node_metrics: {len(metrics)} sor (run {run_id})")

if __name__ == "__main__":
    main()
