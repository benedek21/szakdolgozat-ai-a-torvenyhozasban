# Csak olvas: független (held-out) vak minta a kgpat-v2 mintaalapú kapcsolataiból.
# A kgpat-v2 szabályai a kgpat-v1 vak mintájának hibái után készültek, ezért azon a 47 élen újra mérni
# torzított volna. Helyette a törvények korábbi hatályállapotain fut, és csak olyan él kerülhet a mintába,
# amelynek idézett mondata a mai szövegben sehol nem szerepel (sem a pontozó, sem a szabály nem látta).
# Rögzítve a minta megnézése előtt: 16 állapot (2010–2025, január 15.), típusonként legfeljebb 30 él,
# seed 20261102, deduplikálás (típus, a két címke, az idézet) szerint, a legkorábbi előfordulás marad.
# DB-be nem ír, LLM-et nem hív.
#   docker compose run --rm embedder python /app/kg_out/patterns_v2_heldout_sample.py
import os, re, sys, random, datetime
sys.path.insert(0, "/app")
import psycopg2
import kg_build, kg_patterns as kp

SEED = 20261102
PER_TYPE = 30
OUT = "/app/kg_out"
TAG = f"{kp.PATTERN_VERSION}-heldout"
SNAPSHOTS = [datetime.date(y, 1, 15) for y in range(2010, 2026)]

_ws = lambda t: re.sub(r"\s+", " ", t or "").strip()

conn = psycopg2.connect(os.environ["DATABASE_URL"])
conn.set_session(readonly=True)
cur = conn.cursor()
today = datetime.date.today()
# az idézet elemzési egységből készül (felsorolásnál lead + pont, a betűjel nélkül), ezért a mai szöveget
# is egységekre bontva kell összevetni, nem a nyers szakaszszöveggel
current_text = "\n".join(_ws(u["text"]) for s in kg_build.load_sections_db(cur, today)
                         for u in kp.split_units(s["content"] or ""))

pool, seen_key = [], set()
stats = {}
for snap in SNAPSHOTS:
    b = kg_build.KGBuilder().build(kg_build.load_sections_db(cur, snap), kg_build.load_citations_db(cur, snap))
    label = lambda k: b.nodes[k]["label"]
    oks = [e for e in b.pattern_events if e["status"] == "ok"]
    unseen = 0
    for e in oks:
        quote = _ws(e["evidence"]).strip("…").strip()
        if quote in current_text:
            continue
        unseen += 1
        k = (e["type"], label(e["src"]).casefold(), label(e["dst"]).casefold(), quote)
        if k in seen_key:
            continue
        seen_key.add(k)
        pool.append(dict(e, snapshot=str(snap), src_label=label(e["src"]), dst_label=label(e["dst"])))
    stats[str(snap)] = (len(oks), unseen)
conn.close()

rng = random.Random(SEED)
sample = []
for t in sorted({e["type"] for e in pool}):
    sub = [e for e in pool if e["type"] == t]
    sample += rng.sample(sub, min(PER_TYPE, len(sub)))
rng.shuffle(sample)

with open(f"{OUT}/patterns_{TAG}_sample.txt", "w", encoding="utf-8") as fh, \
        open(f"{OUT}/patterns_{TAG}_key.tsv", "w", encoding="utf-8") as key, \
        open(f"{OUT}/patterns_{TAG}_scores.txt", "w", encoding="utf-8") as sc:
    fh.write(f"# Független vak minta: {len(sample)} él, {kp.PATTERN_VERSION}, korábbi hatályállapotok "
             f"({SNAPSHOTS[0]}–{SNAPSHOTS[-1]}), csak a mai szövegben nem szereplő mondatok, seed {SEED}.\n"
             "# Pontozás a patterns_*_scores.txt-be, a kulcs megnyitása ELŐTT. Soronként: R / H / X\n"
             "#   R = egyértelműen helyes: típus, irány és mindkét fogalom jó, az idézet alátámasztja\n"
             "#   H = határeset (nem számít helyesnek)    X = hibás\n"
             "# Irányok: X —EXEMPTS→ Y: X mentes Y alól | X —SUBTYPE_OF→ Y: X az Y fajtája/esete |\n"
             "#   Y —EXCLUDES→ X: X nem tartozik Y alá\n\n")
    key.write("i\ttype\tpattern\tsrc\tdst\ttopic\tsection\tpath\tsnapshot\n")
    for i, e in enumerate(sample, 1):
        fh.write(f"{i}. [{e['topic']} {e['section_number']} {e['path']}] "
                 f"{e['src_label']} —{e['type']}→ {e['dst_label']}\n     «{e['evidence']}»\n")
        key.write(f"{i}\t{e['type']}\t{e['pattern']}\t{e['src']}\t{e['dst']}\t{e['topic']}\t"
                  f"{e['section_number']}\t{e['path']}\t{e['snapshot']}\n")
        sc.write(f"{i}\t\n")

print("állapotonként (ok-él, ebből a mai szövegben nem szereplő):", stats)
print(f"pool: {len(pool)} egyedi él; típusonként:",
      {t: sum(e["type"] == t for e in pool) for t in sorted({e['type'] for e in pool})})
print(f"minta: {len(sample)} él; típusonként:",
      {t: sum(e["type"] == t for e in sample) for t in sorted({e['type'] for e in sample})})
