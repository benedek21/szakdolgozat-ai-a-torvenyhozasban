# A vak mintákon R-t kapott mintaalapú élek listája (patterns_verified.tsv): a kg_build csak ezeket a
# típusos éleket veszi fel (kézzel ellenőrzött élkészlet; döntés: 2026-11-03, munkanapló).
# Kulcs: (típus, forrás, cél, idézet); a kulcsok és az idézet a mintafájlokból jönnek, szó szerint.
# Csak fájlokat olvas, DB-t és LLM-et nem használ.
#   docker compose run --rm embedder python /app/kg_out/patterns_verified.py
import os, re, csv

OUT = "/app/kg_out"
SAMPLES = ("kgpat-v1", "kgpat-v2-heldout")      # a kulcs-, minta- és pontszámfájl ezekkel a címkékkel


def quotes(path):
    text = open(path, encoding="utf-8").read()
    return {int(m.group(1)): m.group(2) for m in re.finditer(r"^(\d+)\. \[.*?\n\s+«(.*?)»", text, re.M | re.S)}


def scores(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        p = re.split(r"\t| {2,}", line.rstrip("\n"), maxsplit=2)
        if p and p[0].strip():
            out[int(p[0])] = p[1].strip().upper() if len(p) > 1 else ""
    return out


rows = []
for tag in SAMPLES:
    base = f"{OUT}/patterns_{tag}"
    if not os.path.exists(f"{base}_scores.txt"):
        continue
    sc = scores(f"{base}_scores.txt")
    if not any(sc.values()):
        print(f"{tag}: pontozatlan, kimarad")
        continue
    q = quotes(f"{base}_sample.txt")
    for r in csv.DictReader(open(f"{base}_key.tsv", encoding="utf-8"), delimiter="\t"):
        i = int(r["i"])
        if sc.get(i) == "R":
            rows.append((r["type"], r["src"], r["dst"], q[i], f"{tag}#{i}"))
    print(f"{tag}: {sum(1 for x in rows if x[4].startswith(tag + '#'))} R él")

rows.sort()
with open(f"{OUT}/patterns_verified.tsv", "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    w.writerow(["type", "src", "dst", "evidence", "verified_by"])
    w.writerows(rows)
print(f"patterns_verified.tsv: {len(rows)} él")
