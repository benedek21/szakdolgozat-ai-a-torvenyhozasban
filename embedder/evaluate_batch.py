# -*- coding: utf-8 -*-

# futtatás
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase generate
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase score

import os
import sys
import json
import time
import csv
import argparse

sys.path.insert(0, "/app")  # embedder mount /app alatt van a konténerben

import rag       
import validator

GENERATOR_MODELS = ["gemma3:4b"]
JUDGE_MODEL = validator.LLM_MODEL

KERDESEK = [
    "Mennyi az alanyi adómentesség választására jogosító felső értékhatár az áfában?",
    "Milyen adómérték vonatkozik az általános forgalmi adó alapesetére?",
    "Mekkora a családi kedvezmény mértéke egy eltartott esetén az szja-ban?",
    "Ki minősül belföldi illetőségű magánszemélynek a személyi jövedelemadó szempontjából?",
]

SEARCH_MODE = "rerank"  
OUT_DIR = "/app/eval_out"
GEN_FILE = os.path.join(OUT_DIR, "generations.json")
SCORE_JSON = os.path.join(OUT_DIR, "scores.json")
SCORE_CSV = os.path.join(OUT_DIR, "scores.csv")


def sanity_check():
    import psycopg2
    conn = psycopg2.connect(rag.DB_URL)
    cur = conn.cursor()
    cur.execute("SELECT count(*) FROM law_sections;")
    sections = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM document_chunks WHERE embedding IS NOT NULL;")
    chunks = cur.fetchone()[0]
    cur.close()
    conn.close()
    print(f"Korpusz: {sections} szakasz, {chunks} beágyazott chunk.")
    if sections == 0 or chunks == 0:
        print("Hiba: üres korpusz")
        sys.exit(1)
    return {"sections": sections, "chunks_embedded": chunks}


def epits_kontextust(sources):
    reszek = []
    for s in sources:
        reszek.append(
            f"[{s['law_name']} | {s['paragraph']} | "
            f"Hatályos: {s['valid_from']} - {s['valid_to']}]\n{s['chunk_text']}"
        )
    return "\n\n".join(reszek)


def run_generation():
    print("=" * 72)
    print("1. kör — Generálás (a bíró modell nincs betöltve)")
    print("=" * 72)
    korpusz = sanity_check()

    rekordok = []
    for modell in GENERATOR_MODELS:
        rag.LLM_MODEL = modell
        print(f"\n--- Generáló modell: {modell} ---")

        for i, kerdes in enumerate(KERDESEK, start=1):
            print(f"  [{i}/{len(KERDESEK)}] {kerdes}")
            t0 = time.time()
            # run_validation=False: a pontozás a 2. körben, külön fut
            eredmeny = rag.ask_structured(
                kerdes,
                run_validation=False,
                search_mode=SEARCH_MODE,
            )
            ido = time.time() - t0

            kontextus = epits_kontextust(eredmeny.get("sources", []))
            rekordok.append({
                "generator_model": modell,
                "kerdes": kerdes,
                "valasz": eredmeny.get("answer", ""),
                "kontextus": kontextus,
                "forrasok": [
                    {"torveny": s["law_name"], "szakasz": s["paragraph"],
                     "hasonlosag": s.get("similarity")}
                    for s in eredmeny.get("sources", [])
                ],
                "stats": eredmeny.get("stats"),
                "generalas_ido_s": round(ido, 2),
            })
            print(f"      kész ({ido:.1f}s, {len(eredmeny.get('sources', []))} forrás)")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(GEN_FILE, "w", encoding="utf-8") as f:
        json.dump({"korpusz": korpusz, "search_mode": SEARCH_MODE,
                   "rekordok": rekordok}, f, ensure_ascii=False, indent=2)
    print(f"\nMentve: {GEN_FILE} ({len(rekordok)} rekord)")


def run_scoring():
    print("=" * 72)
    print(f"2. kör — Pontozás")
    print("=" * 72)

    if not os.path.exists(GEN_FILE):
        print(f"Hiba: nincs {GEN_FILE} — futtasd előbb a --phase generate kört.")
        sys.exit(1)

    with open(GEN_FILE, encoding="utf-8") as f:
        adat = json.load(f)
    rekordok = adat["rekordok"]

    validator.LLM_MODEL = JUDGE_MODEL

    pontozott = []
    for i, r in enumerate(rekordok, start=1):
        print(f"\n  [{i}/{len(rekordok)}] {r['generator_model']} | {r['kerdes'][:60]}...")
        t0 = time.time()
        pontok = validator.validate(r["kerdes"], r["kontextus"], r["valasz"])
        ido = time.time() - t0

        # a None HIBÁT jelent, nem 0,5-ös mérést
        hibas_mezok = [k for k, v in pontok.items() if v is None]
        for kulcs in ("context_relevance", "groundedness", "answer_relevance"):
            ertek = pontok.get(kulcs)
            megjelenit = "Hiba" if ertek is None else f"{ertek:.2f}"
            print(f"      {kulcs:<20}: {megjelenit}")
        print(f"      pontozas_ido      : {ido:.1f}s")

        pontozott.append({
            "generator_model": r["generator_model"],
            "judge_model": JUDGE_MODEL,
            "kerdes": r["kerdes"],
            "context_relevance": pontok.get("context_relevance"),
            "groundedness": pontok.get("groundedness"),
            "answer_relevance": pontok.get("answer_relevance"),
            "hibas_merok": hibas_mezok,
            "pontozas_ido_s": round(ido, 2),
            "valasz": r["valasz"],
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SCORE_JSON, "w", encoding="utf-8") as f:
        json.dump({"judge_model": JUDGE_MODEL, "korpusz": adat.get("korpusz"),
                   "eredmenyek": pontozott}, f, ensure_ascii=False, indent=2)

    with open(SCORE_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["generator_model", "judge_model", "kerdes",
                    "context_relevance", "groundedness", "answer_relevance",
                    "hibas_merok"])
        for p in pontozott:
            w.writerow([
                p["generator_model"], p["judge_model"], p["kerdes"],
                "Hiba" if p["context_relevance"] is None else p["context_relevance"],
                "Hiba" if p["groundedness"] is None else p["groundedness"],
                "Hiba" if p["answer_relevance"] is None else p["answer_relevance"],
                ",".join(p["hibas_merok"]),
            ])

    riport(pontozott)
    print(f"\nMentve: {SCORE_JSON}")
    print(f"Mentve: {SCORE_CSV}")


def riport(pontozott):
    print("\n\n" + "=" * 72)
    print("Eredménytábla (kérdés x három pontszám)")
    print("=" * 72)
    fejlec = f"{'kérdés':<46}{'ctx':<8}{'grnd':<8}{'ans':<8}"
    print(fejlec)
    print("-" * len(fejlec))
    for p in pontozott:
        def cella(v):
            return "Hiba" if v is None else f"{v:.2f}"
        print(f"{p['kerdes'][:44]:<46}{cella(p['context_relevance']):<8}"
              f"{cella(p['groundedness']):<8}{cella(p['answer_relevance']):<8}")

    print("\nÁtlagok:")
    for kulcs, cimke in (("context_relevance", "Context Relevance"),
                         ("groundedness", "Groundedness"),
                         ("answer_relevance", "Answer Relevance")):
        ertekek = [p[kulcs] for p in pontozott if p[kulcs] is not None]
        kihagyva = len(pontozott) - len(ertekek)
        if ertekek:
            atlag = sum(ertekek) / len(ertekek)
            print(f"  {cimke:<20}: {atlag:.3f}  (n={len(ertekek)}, kihagyva hiba miatt: {kihagyva})")
        else:
            print(f"  {cimke:<20}: nincs érvényes mérés")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch RAG-triád kiértékelés két külön körben."
    )
    parser.add_argument("--phase", choices=["generate", "score", "all"],
                        default="all"
                        )
    args = parser.parse_args()

    if args.phase in ("generate", "all"):
        run_generation()
    if args.phase in ("score", "all"):
        run_scoring()
