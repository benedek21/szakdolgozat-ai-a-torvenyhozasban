# futtatás
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase generate
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase score
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase grounding     (NLI a GPU-n, kiüríti az Ollamát)
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase report

# teszt (külön kimenettel, hogy ne keveredjen a végleges méréssel)
# --phase generate --modes kg --repeats 1 --out-dir /app/eval_out_kg_smoke

# csak retrieval, LLM nélkül (percek alatt), a kg mód ablációs változataival:
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase retrieve --kg-variant full no_related no_typed no_concept_edges
# a --kg-variant csak a kg módra hat; a rekord "variant" mezője a többi módnál null

import os
import sys
import json
import time
import csv
import argparse

sys.path.insert(0, "/app")  # embedder mount /app alatt van a konténerben

import rag       
import validator
import retrieval_metrics as rm
import kg_rag

GENERATOR_MODEL = "gemma3:4b"
JUDGE_MODEL = validator.LLM_MODEL
SEARCH_MODES = ("rerank", "graphrag", "kg")
GRAPH_MODES = ("graphrag", "kg")       # ezekben a gráfból jövő sor similarity-je None
REPEATS = 2
KG_VARIANTS = tuple(kg_rag.KG_VARIANT_TYPES)

OUT_DIR = "/app/eval_out"
GEN_FILE = os.path.join(OUT_DIR, "generations.json")
SCORE_JSON = os.path.join(OUT_DIR, "scores.json")
SCORE_CSV = os.path.join(OUT_DIR, "scores.csv")
REPORT_JSON = os.path.join(OUT_DIR, "report.json")
RETRIEVE_FILE = os.path.join(OUT_DIR, "retrieval.json")
RETRIEVE_REPORT_JSON = os.path.join(OUT_DIR, "retrieval_report.json")

TRIAD_KEYS = ["context_relevance", "groundedness", "answer_relevance"]

def set_out_dir(path):
    global OUT_DIR, GEN_FILE, SCORE_JSON, SCORE_CSV, REPORT_JSON, RETRIEVE_FILE, RETRIEVE_REPORT_JSON
    OUT_DIR = path
    GEN_FILE = os.path.join(OUT_DIR, "generations.json")
    SCORE_JSON = os.path.join(OUT_DIR, "scores.json")
    SCORE_CSV = os.path.join(OUT_DIR, "scores.csv")
    REPORT_JSON = os.path.join(OUT_DIR, "report.json")
    RETRIEVE_FILE = os.path.join(OUT_DIR, "retrieval.json")
    RETRIEVE_REPORT_JSON = os.path.join(OUT_DIR, "retrieval_report.json")

def runs(modes, variants):
    # (mód, változat) párok: a kg mód minden változattal, a többi egyszer, változat nélkül
    return [(m, v) for m in modes for v in (variants if m == "kg" else (None,))]

def marker(r):
    # a változat bevezetése előtti rekordokban nincs variant -> None
    return (r["mode"], r.get("variant"), r["repeat"], r["question_id"])

def label(mode, variant):
    return mode if variant is None else f"{mode}/{variant}"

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

def build_context(sources):
    parts = []
    for s in sources:
        parts.append(
            f"[{s['law_name']} | {s['paragraph']} | "
            f"Hatályos: {s['valid_from']} - {s['valid_to']}]\n{s['chunk_text']}"
        )
    return "\n\n".join(parts)

def load_records(path, phase):
    # alapja: ami megvan, nem kell újra futtatni
    if not os.path.exists(path):
        return set(), []
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    records = data.get("records", [])
    done = {marker(r) for r in records}
    print(f"Foltytatás: {len(records)} kész rekord a {phase} fázisból.")
    return done, records

def save_records(path, meta, records):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "records": records}, fh, ensure_ascii=False, indent=2)

def run_generation(modes, repeats, variants=("full",)):
    print("=" * 72)
    print("1. kör — Generálás és retrieval-metrikák")
    print("=" * 72)
    corpus = sanity_check()
    questions_meta, questions = rm.load_questions()
    print(f"Kérdéssor: {len(questions)} kérdés, módok: {', '.join(modes)}, ismétlés: {repeats}")

    done, records = load_records(GEN_FILE, "generate")
    rag.LLM_MODEL = GENERATOR_MODEL

    meta = {
        "generator_model": GENERATOR_MODEL,
        "corpus": corpus,
        "questions_corpus": questions_meta.get("corpus"),
        "modes": sorted(set(modes) | {r["mode"] for r in records}),
        "kg_variants": variant_list(runs(modes, variants), records),
        "repeats": repeats,
        "question_count": len(questions),
    }

    pairs = runs(modes, variants)
    total = len(pairs) * repeats * len(questions)
    step = 0

    for mode, variant in pairs:
        kg_rag.KG_VARIANT = variant or "full"
        for repeat in range(1, repeats + 1):
            print(f"\n--- mód: {label(mode, variant)} | ismétlés: {repeat} ---")
            for q in questions:
                step += 1
                if (mode, variant, repeat, q["id"]) in done:
                    print(f"  [{step}/{total}] {q['id']} -- kihagyva")
                    continue

                print(f"  [{step}/{total}] {q['id']} ({q['type']}) {q['question'][:50]}...")
                t0 = time.time()
                result = rag.ask_structured(q["question"], run_validation=False, search_mode=mode)
                elapsed = time.time() - t0

                sources = result.get("sources", [])
                stats = result.get("stats") or {}
                retrieval = rm.question_metrics(sources, q["relevant_sections"], graph_stats=stats.get("graph"))

                records.append({
                    "mode": mode,
                    "variant": variant,
                    "repeat": repeat,
                    "question_id": q["id"],
                    "question": q["question"],
                    "type": q["type"],
                    "relevant_sections": q["relevant_sections"],
                    "answer": result.get("answer", ""),
                    "context": build_context(sources),
                    "sources": [
                        {"law": s["law_name"], "section": s["paragraph"],
                         "similarity": s.get("similarity")}
                        for s in sources
                    ],
                    "stats": stats,
                    "retrieval": retrieval,
                    "generation_time_s": round(elapsed, 2),
                })
                save_records(GEN_FILE, meta, records)

                print(f"      kész ({elapsed:.1f}s, {len(sources)} forrás, recall@5={retrieval['recall@5']:.2f}, gráf hozott relevánst: {retrieval['graph']['graph_helped']})")

    print(f"\nMentve: {GEN_FILE} ({len(records)} rekord)")

def variant_list(pairs, records):
    return sorted({v for _m, v in pairs if v} | {r.get("variant") for r in records if r.get("variant")})

def run_retrieval(modes, repeats, variants=("full",)):
    print("=" * 72)
    print("Csak retrieval (LLM nélkül)")
    print("=" * 72)
    corpus = sanity_check()
    questions_meta, questions = rm.load_questions()
    pairs = runs(modes, variants)
    print(f"Kérdéssor: {len(questions)} kérdés, futások: {', '.join(label(m, v) for m, v in pairs)}, ismétlés: {repeats}")

    done, records = load_records(RETRIEVE_FILE, "retrieve")
    meta = {
        "phase": "retrieve",
        "corpus": corpus,
        "questions_corpus": questions_meta.get("corpus"),
        "modes": sorted(set(modes) | {r["mode"] for r in records}),
        "kg_variants": variant_list(pairs, records),
        "repeats": repeats,
        "question_count": len(questions),
    }

    total = len(pairs) * repeats * len(questions)
    step = 0
    for mode, variant in pairs:
        kg_rag.KG_VARIANT = variant or "full"
        for repeat in range(1, repeats + 1):
            for q in questions:
                step += 1
                if (mode, variant, repeat, q["id"]) in done:
                    continue
                t0 = time.time()
                r = rag.retrieve_sources(q["question"], search_mode=mode)
                elapsed = time.time() - t0
                sources = r["sources"]
                retrieval = rm.question_metrics(sources, q["relevant_sections"], graph_stats=r["graph_stats"])
                records.append({
                    "mode": mode,
                    "variant": variant,
                    "repeat": repeat,
                    "question_id": q["id"],
                    "question": q["question"],
                    "type": q["type"],
                    "relevant_sections": q["relevant_sections"],
                    "sources": [
                        {"law": s["law_name"], "section": s["paragraph"],
                         "similarity": s.get("similarity")}
                        for s in sources
                    ],
                    "stats": {"search_mode": mode, "guard": r["guard"], "graph": r["graph_stats"]},
                    "retrieval": retrieval,
                    "retrieval_time_s": round(elapsed, 2),
                })
                print(f"  [{step}/{total}] {label(mode, variant)} ism. {repeat} {q['id']}: {len(sources)} forrás, "
                      f"recall@5={fmt(retrieval['recall@5'], 2)}, gráf hozott relevánst: {retrieval['graph']['graph_helped']}")
        save_records(RETRIEVE_FILE, meta, records)

    save_records(RETRIEVE_FILE, meta, records)
    print(f"\nMentve: {RETRIEVE_FILE} ({len(records)} rekord)")

def run_scoring():
    print("=" * 72)
    print(f"2. kör — Pontozás ({JUDGE_MODEL})")
    print("=" * 72)

    if not os.path.exists(GEN_FILE):
        print(f"Hiba: nincs {GEN_FILE}")
        sys.exit(1)

    with open(GEN_FILE, encoding="utf-8") as fh:
        gen_data = json.load(fh)
    gen_records = gen_data["records"]

    done, scored = load_records(SCORE_JSON, "score")
    validator.LLM_MODEL = JUDGE_MODEL

    meta = dict(gen_data.get("meta") or {})
    meta["judge_model"] = JUDGE_MODEL

    for i, r in enumerate(gen_records, start=1):
        if marker(r) in done:
            print(f"  [{i}/{len(gen_records)}] {r['question_id']} -- kihagyva")
            continue

        print(f"\n  [{i}/{len(gen_records)}] {label(r['mode'], r.get('variant'))}/{r['repeat']} | {r['question_id']} | {r['question'][:50]}...")
        t0 = time.time()
        # a groundedness külön kör (run_grounding): az NLI a GPU-n üres Ollamát kér, itt a bíró van betöltve
        scores = {
            "context_relevance": validator.score_context_relevance(r["question"], r["context"]),
            "answer_relevance": validator.score_answer_relevance(r["question"], r["answer"]),
        }
        elapsed = time.time() - t0

        failed = [k for k, v in scores.items() if v is None]
        for key, value in scores.items():
            print(f"      {key:<20}: {'Hiba' if value is None else f'{value:.2f}'}")

        scored.append({
            "mode": r["mode"],
            "variant": r.get("variant"),
            "repeat": r["repeat"],
            "question_id": r["question_id"],
            "question": r["question"],
            "type": r["type"],
            "context_relevance": scores.get("context_relevance"),
            "groundedness": None,
            "answer_relevance": scores.get("answer_relevance"),
            "failed_metrics": failed,
            "scoring_time_s": round(elapsed, 2),
        })
        save_records(SCORE_JSON, meta, scored)

    write_scores_csv(scored)
    print(f"\nMentve: {SCORE_JSON}")
    print(f"Mentve: {SCORE_CSV}")

def write_scores_csv(scored):
    with open(SCORE_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["mode", "variant", "repeat", "question_id", "type", "question", "context_relevance", "groundedness", "answer_relevance", "failed_metrics"])
        for p in scored:
            w.writerow([
                p["mode"], p.get("variant") or "", p["repeat"], p["question_id"], p["type"], p["question"],
                *["Hiba" if p[k] is None else p[k] for k in TRIAD_KEYS],
                ",".join(p["failed_metrics"]),
            ])

def run_grounding():
    # 3. kör: a groundedness (NLI) a scores.json minden rekordjára, újrafuttatva felülír; az LLM-bíró pontjai
    # maradnak (a bíró ugyanarra a bemenetre kérdésszinten ingadozik, a score kört ezért nem ismételjük)
    device = validator.nli_device()
    print("=" * 72)
    print(f"3. kör — Groundedness ({validator.GROUNDEDNESS_METHOD}, {device})")
    print("=" * 72)
    if device != "cuda" and validator.NLI_DEVICE != "cpu":
        print("Hiba: nincs GPU. CPU-n egy gráfos rekord percekig tart; NLI_DEVICE=cpu-val kényszeríthető.")
        sys.exit(1)
    for path in (GEN_FILE, SCORE_JSON):
        if not os.path.exists(path):
            print(f"Hiba: nincs {path}")
            sys.exit(1)
    with open(GEN_FILE, encoding="utf-8") as fh:
        gen = {marker(r): r for r in json.load(fh)["records"]}
    with open(SCORE_JSON, encoding="utf-8") as fh:
        data = json.load(fh)
    meta = dict(data.get("meta") or {})
    meta["groundedness_method"] = validator.GROUNDEDNESS_METHOD
    meta["groundedness_device"] = device
    scored = data["records"]
    with validator.nli_session():
        for i, p in enumerate(scored, start=1):
            r = gen[marker(p)]
            t0 = time.time()
            p["groundedness"] = validator.score_groundedness_nli(r["context"], r["answer"])
            p["failed_metrics"] = [k for k in TRIAD_KEYS if p.get(k) is None]
            g = p["groundedness"]
            print(f"  [{i}/{len(scored)}] {label(p['mode'], p.get('variant'))} | {p['question_id']} | "
                  f"{'Hiba' if g is None else f'{g:.2f}'} ({time.time() - t0:.1f} s)")
    save_records(SCORE_JSON, meta, scored)
    write_scores_csv(scored)
    print(f"\nMentve: {SCORE_JSON}")
    print(f"Mentve: {SCORE_CSV}")

def mean(values):
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None

def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"

def check_determinism(gen_records):
    by_marker = {}
    for r in gen_records:
        by_marker.setdefault((label(r["mode"], r.get("variant")), r["question_id"]), {})[r["repeat"]] = r

    mismatches = []
    compared = 0
    for (mode, qid), per_repeat in sorted(by_marker.items()):
        if len(per_repeat) < 2:
            continue
        repeats = sorted(per_repeat)
        first = per_repeat[repeats[0]]
        for other in repeats[1:]:
            compared += 1
            second = per_repeat[other]
            if first["sources"] != second["sources"]:
                mismatches.append(f"{mode}/{qid}: a találati sor eltér")
            elif first["retrieval"] != second["retrieval"]:
                mismatches.append(f"{mode}/{qid}: a retrieval-metrika eltér")
    return compared, mismatches

def run_report(source=None, report_path=None, with_triad=True):
    # source: a generate (alapértelmezés) vagy a retrieve fázis kimenete; utóbbinál nincs triád
    source = source or GEN_FILE
    report_path = report_path or REPORT_JSON
    if not os.path.exists(source):
        print(f"Hiba: nincs {source}")
        sys.exit(1)

    with open(source, encoding="utf-8") as fh:
        gen_data = json.load(fh)
    gen_records = gen_data["records"]

    scored = []
    if with_triad and os.path.exists(SCORE_JSON):
        with open(SCORE_JSON, encoding="utf-8") as fh:
            scored = json.load(fh).get("records", [])
    triad_lookup = {marker(s): s for s in scored}

    print("\n" + "=" * 72)
    print("Determinizmus-ellenőrzés")
    print("=" * 72)
    compared, mismatches = check_determinism(gen_records)
    if not compared:
        print(" Nincs két ismétlés ugyanarra a párra.")
    elif mismatches:
        print(f" Hiba: {len(mismatches)} eltérés a {compared} összehasonlított párból:")
        for m in mismatches:
            print(f"  - {m}")
    else:
        print(f" Ok: {compared} összehasonlított pár, nincs eltérés.")

    graph_records = [r for r in gen_records if r["mode"] in GRAPH_MODES]
    if graph_records:
        pulled = sum(r["retrieval"]["graph"]["graph_pulled_count"] for r in graph_records)
        if pulled == 0:
            print(" Gráf: a gráf nem hozott releváns forrást.")

    modes = sorted({label(r["mode"], r.get("variant")) for r in gen_records})
    types = sorted({r["type"] for r in gen_records})
    summary = {}

    print("\n" + "=" * 72)
    print("A/B eredménytábla típus szerint bontva")
    print("=" * 72)
    for qtype in types + ["ÖSSZES"]:
        print(f"\n--- {qtype} ---")
        header = (f"{'mód':<22}{'n':<5}{'R@3':<8}{'R@5':<8}{'R@10':<8}"
                  f"{'P@5':<8}{'MRR':<8}{'nDCG@5':<9}{'GraphUtil':<11}"
                  f"{'ctx':<8}{'grnd':<8}{'ans':<8}")
        print(header)
        print("-" * len(header))

        for mode in modes:
            subset = [r for r in gen_records if label(r["mode"], r.get("variant")) == mode
                      and (qtype == "ÖSSZES" or r["type"] == qtype)]
            if not subset:
                continue
            retrieval = rm.summarize([r["retrieval"] for r in subset])
            triads = [triad_lookup.get(marker(r)) for r in subset]
            triads = [t for t in triads if t]
            triad_means = {k: mean(t[k] for t in triads) for k in TRIAD_KEYS}

            summary[f"{qtype}|{mode}"] = {"retrieval": retrieval, "triad": triad_means, "n": len(subset), "scored_n": len(triads)}

            print(f"{mode:<22}{len(subset):<5}"
                  f"{fmt(retrieval['recall@3']):<8}{fmt(retrieval['recall@5']):<8}"
                  f"{fmt(retrieval['recall@10']):<8}{fmt(retrieval['precision@5']):<8}"
                  f"{fmt(retrieval['mrr']):<8}{fmt(retrieval['ndcg@5']):<9}"
                  f"{retrieval['graph_helped_count']}/{len(subset):<8}"
                  f"{fmt(triad_means['context_relevance'], 2):<8}"
                  f"{fmt(triad_means['groundedness'], 2):<8}"
                  f"{fmt(triad_means['answer_relevance'], 2):<8}")

    print("\nGraph Utilization részletei:")
    for r in gen_records:
        graph = r["retrieval"]["graph"]
        if r["mode"] in GRAPH_MODES and graph["graph_helped"]:
            print(f"  [{label(r['mode'], r.get('variant'))}] {r['question_id']} ({r['type']}, ism. {r['repeat']}): "
                  f"{', '.join(graph['graph_pulled_relevant'])} "
                  f"(zaj: {graph['graph_pulled_noise_count']})")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump({"meta": gen_data.get("meta"), "determinism":
                   {"compared": compared, "mismatches": mismatches},
                   "summary": summary}, fh, ensure_ascii=False, indent=2)
    print(f"\nMentve: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relevancia-alapú A/B kiértékelés: retrieval-metrikák + RAG-triád")
    parser.add_argument("--phase", choices=["retrieve", "generate", "score", "grounding", "report", "all"], default="all")
    parser.add_argument("--modes", nargs="+", choices=list(SEARCH_MODES), default=list(SEARCH_MODES))
    parser.add_argument("--kg-variant", nargs="+", choices=list(KG_VARIANTS), default=["full"],
                        help="a kg mód ablációs változatai (melyik fogalom–fogalom réteg él)")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out-dir", default=None, help="külön kimeneti könyvtár (füstteszthez)")
    args = parser.parse_args()
    if args.out_dir:
        set_out_dir(args.out_dir)

    if args.phase == "retrieve":
        run_retrieval(tuple(args.modes), args.repeats, tuple(args.kg_variant))
        run_report(RETRIEVE_FILE, RETRIEVE_REPORT_JSON, with_triad=False)
    if args.phase in ("generate", "all"):
        run_generation(tuple(args.modes), args.repeats, tuple(args.kg_variant))
    if args.phase in ("score", "all"):
        run_scoring()
    if args.phase in ("grounding", "all"):
        run_grounding()
    if args.phase in ("report", "all"):
        run_report()