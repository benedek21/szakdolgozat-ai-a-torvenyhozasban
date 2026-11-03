# Csak olvas: vak minta az együttes előfordulási RELATED élekből (kg_cooccur), a kg_build dry-run gráfjából.
# 40 él rögzített seeddel, kevert sorrend; a PMI, a count és a rang csak a kulcsban van, hogy a pontozást
# ne befolyásolja. DB-be nem ír, LLM-et nem hív.
#   docker compose run --rm embedder python /app/kg_out/cooc_blind_sample.py
import os, sys, random, datetime
sys.path.insert(0, "/app")
import psycopg2
import kg_build, kg_cooccur as kc

SEED = 20261102
N = 40
OUT = "/app/kg_out"
TAG = kc.COOC_VERSION

conn = psycopg2.connect(os.environ["DATABASE_URL"])
conn.set_session(readonly=True)
cur = conn.cursor()
snapshot = datetime.date.today()
builder = kg_build.KGBuilder().build(kg_build.load_sections_db(cur, snapshot), kg_build.load_citations_db(cur, snapshot))
conn.close()

edges = [e for _k, e in sorted(builder.edges.items())
         if e["method"] == "cooccurrence" and e["props"].get("cooc_version") == TAG]
rank = {id(e): r for r, e in enumerate(sorted(edges, key=lambda e: (-e["props"]["pmi"], e["src"], e["dst"])), 1)}
rng = random.Random(SEED)
sample = rng.sample(edges, min(N, len(edges)))
rng.shuffle(sample)

topic_of = {n["law_id"]: k.split(":")[1] for k, n in builder.nodes.items() if n["type"] == "law"}
label = lambda k: builder.nodes[k]["label"]
with open(f"{OUT}/cooc_{TAG}_sample.txt", "w", encoding="utf-8") as fh, \
        open(f"{OUT}/cooc_{TAG}_key.tsv", "w", encoding="utf-8") as key, \
        open(f"{OUT}/cooc_{TAG}_scores.txt", "w", encoding="utf-8") as sc:
    fh.write(f"# Vak minta: {len(sample)} RELATED él a {len(edges)}-ből, {TAG}, hatályállapot {snapshot}, seed {SEED}.\n"
             "# Pontozás a cooc_*_scores.txt-be, a kulcs megnyitása ELŐTT. Soronként: R / H / X\n"
             "#   R = az idézett egység a két fogalom között tartalmi összefüggést mond ki: nem csak egy\n"
             "#       felsorolásban állnak egymás mellett, és egyik sem egy harmadik fogalom kifejezésének része\n"
             "#   H = határeset (nem számít helyesnek)    X = hibás\n"
             "# Az él irány és típus nélküli. Küszöb: >= 70% R.\n\n")
    key.write("i\tsrc\tdst\ttopic\tsection\tpath\tcount\tpmi\tpmi_rank\tn_sections\n")
    for i, e in enumerate(sample, 1):
        topic = topic_of[e["source_law_id"]]
        p = e["props"]
        fh.write(f"{i}. [{topic} {e['source_section_number']} {p.get('path', '')}] "
                 f"{label(e['src'])} — {label(e['dst'])}\n     «{e['evidence']}»\n")
        key.write(f"{i}\t{e['src']}\t{e['dst']}\t{topic}\t{e['source_section_number']}\t{p.get('path', '')}\t"
                  f"{p['count']}\t{p['pmi']:.6e}\t{rank[id(e)]}\t{len(p['sections'])}\n")
        sc.write(f"{i}\t\n")
print(f"{len(sample)} él a mintában ({len(edges)} RELATED élből); törvényenként:",
      {t: sum(topic_of[e['source_law_id']] == t for e in sample) for t in sorted(set(topic_of.values()))})
