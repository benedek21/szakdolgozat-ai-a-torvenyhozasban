# Csak olvas: vak minta a mintaalapú kapcsolatokból (kg_patterns), a kg_build dry-run gráfjából.
# Típusonként legfeljebb 30 egyedi él, rögzített seeddel; kevert sorrend, a minta neve nélkül,
# a kulcs külön fájlban. DB-be nem ír, LLM-et nem hív.
#   docker compose run --rm embedder python /app/kg_out/patterns_blind_sample.py
import os, sys, random, datetime
sys.path.insert(0, "/app")
import psycopg2
import kg_build, kg_patterns as kp

SEED = 20261102
PER_TYPE = 30
OUT = "/app/kg_out"
TAG = kp.PATTERN_VERSION

conn = psycopg2.connect(os.environ["DATABASE_URL"])
conn.set_session(readonly=True)
cur = conn.cursor()
snapshot = datetime.date.today()
builder = kg_build.KGBuilder().build(kg_build.load_sections_db(cur, snapshot), kg_build.load_citations_db(cur, snapshot))
conn.close()

edges = [e for _k, e in sorted(builder.edges.items())
         if e["method"] == "regex" and e["props"].get("pattern_version") == TAG]
rng = random.Random(SEED)
sample = []
for t in sorted({e["type"] for e in edges}):
    pool = [e for e in edges if e["type"] == t]
    sample += rng.sample(pool, min(PER_TYPE, len(pool)))
rng.shuffle(sample)

topic_of = {n["law_id"]: k.split(":")[1] for k, n in builder.nodes.items() if n["type"] == "law"}
label = lambda k: builder.nodes[k]["label"]
with open(f"{OUT}/patterns_{TAG}_sample.txt", "w", encoding="utf-8") as fh, \
        open(f"{OUT}/patterns_{TAG}_key.tsv", "w", encoding="utf-8") as key, \
        open(f"{OUT}/patterns_{TAG}_scores.txt", "w", encoding="utf-8") as sc:
    fh.write(f"# Vak minta: {len(sample)} él, {TAG}, hatályállapot {snapshot}, seed {SEED}.\n"
             "# Pontozás a patterns_*_scores.txt-be, a kulcs megnyitása ELŐTT. Soronként: R / H / X\n"
             "#   R = egyértelműen helyes: típus, irány és mindkét fogalom jó, az idézet alátámasztja\n"
             "#   H = határeset (nem számít helyesnek)    X = hibás\n"
             "# Irányok: X —EXEMPTS→ Y: X mentes Y alól | X —DETERMINED_BY→ Y: X-et Y határozza meg |\n"
             "#   Y —OBLIGATION_OF→ X: Y az X kötelezettsége | X —SUBTYPE_OF→ Y: X az Y fajtája/esete |\n"
             "#   Y —EXCLUDES→ X: X nem tartozik Y alá\n\n")
    key.write("i\ttype\tpattern\tsrc\tdst\ttopic\tsection\tpath\n")
    for i, e in enumerate(sample, 1):
        topic = topic_of[e["source_law_id"]]
        fh.write(f"{i}. [{topic} {e['source_section_number']} {e['props'].get('path', '')}] "
                 f"{label(e['src'])} —{e['type']}→ {label(e['dst'])}\n     «{e['evidence']}»\n")
        key.write(f"{i}\t{e['type']}\t{e['props']['pattern']}\t{e['src']}\t{e['dst']}\t{topic}\t"
                  f"{e['source_section_number']}\t{e['props'].get('path', '')}\n")
        sc.write(f"{i}\t\n")
print(f"{len(sample)} él a mintában; típusonként:",
      {t: sum(e["type"] == t for e in sample) for t in sorted({e['type'] for e in sample})})
