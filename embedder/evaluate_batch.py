# futtatás
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase generate
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase score
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase report

# teszt
# --phase generate --modes graphrag --repeats 1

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

GENERATOR_MODEL = "gemma3:4b"
JUDGE_MODEL = validator.LLM_MODEL
SEARCH_MODES = ("rerank", "graphrag")
REPEATS = 2

OUT_DIR = "/app/eval_out"
GEN_FILE = os.path.join(OUT_DIR, "generations.json")
SCORE_JSON = os.path.join(OUT_DIR, "scores.json")
SCORE_CSV = os.path.join(OUT_DIR, "scores.csv")
REPORT_JSON = os.path.join(OUT_DIR, "report.json")

TRIAD_KEYS = ["context_relevance", "groundedness", "answer_relevance"]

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
    done = {(r["mode"], r["repeat"], r["question_id"]) for r in records}
    print(f"Foltytatás: {len(records)} kész rekord a {phase} fázisból.")
    return done, records

def save_records(path, meta, records):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "records": records}, fh, ensure_ascii=False, indent=2)

def run_generation(modes, repeats):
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
        "modes": list(modes),
        "repeats": repeats,
        "question_count": len(questions),
    }

    total = len(modes) * repeats * len(questions)
    step = 0

    for mode in modes:
        for repeat in range(1, repeats + 1):
            print(f"\n--- mód: {mode} | ismétlés: {repeat} ---")
            for q in questions:
                step += 1
                marker = (mode, repeat, q["id"])
                if marker in done:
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
        marker = (r["mode"], r["repeat"], r["question_id"])
        if marker in done:
            print(f"  [{i}/{len(gen_records)}] {r['question_id']} -- kihagyva")
            continue

        print(f"\n  [{i}/{len(gen_records)}] {r['mode']}/{r['repeat']} | {r['question_id']} | {r['question'][:50]}...")
        t0 = time.time()
        scores = validator.validate(r["question"], r["context"], r["answer"])
        elapsed = time.time() - t0

        failed = [k for k, v in scores.items() if v is None]
        for key in TRIAD_KEYS:
            value = scores.get(key)
            print(f"      {key:<20}: {'Hiba' if value is None else f'{value:.2f}'}")

        scored.append({
            "mode": r["mode"],
            "repeat": r["repeat"],
            "question_id": r["question_id"],
            "question": r["question"],
            "type": r["type"],
            "context_relevance": scores.get("context_relevance"),
            "groundedness": scores.get("groundedness"),
            "answer_relevance": scores.get("answer_relevance"),
            "failed_metrics": failed,
            "scoring_time_s": round(elapsed, 2),
        })
        save_records(SCORE_JSON, meta, scored)

    with open(SCORE_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["mode", "repeat", "question_id", "type", "question", "context_relevance", "groundedness", "answer_relevance", "failed_metrics"])
        for p in scored:
            w.writerow([
                p["mode"], p["repeat"], p["question_id"], p["type"], p["question"],
                *["Hiba" if p[k] is None else p[k] for k in TRIAD_KEYS],
                ",".join(p["failed_metrics"]),
            ])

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
        by_marker.setdefault((r["mode"], r["question_id"]), {})[r["repeat"]] = r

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

def run_report():
    if not os.path.exists(GEN_FILE):
        print(f"Hiba: nincs {GEN_FILE}")
        sys.exit(1)

    with open(GEN_FILE, encoding="utf-8") as fh:
        gen_data = json.load(fh)
    gen_records = gen_data["records"]

    scored = []
    if os.path.exists(SCORE_JSON):
        with open(SCORE_JSON, encoding="utf-8") as fh:
            scored = json.load(fh).get("records", [])
    triad_lookup = {(s["mode"], s["repeat"], s["question_id"]): s for s in scored}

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

    graph_records = [r for r in gen_records if r["mode"] == "graphrag"]
    if graph_records:
        pulled = sum(r["retrieval"]["graph"]["graph_pulled_count"] for r in graph_records)
        if pulled == 0:
            print(" Gráf: a gráf nem hozott releváns forrást.")

    modes = sorted({r["mode"] for r in gen_records})
    types = sorted({r["type"] for r in gen_records})
    summary = {}

    print("\n" + "=" * 72)
    print("A/B eredménytábla típus szerint bontva")
    print("=" * 72)
    for qtype in types + ["ÖSSZES"]:
        print(f"\n--- {qtype} ---")
        header = (f"{'mód':<10}{'n':<5}{'R@3':<8}{'R@5':<8}{'R@10':<8}"
                  f"{'P@5':<8}{'MRR':<8}{'nDCG@5':<9}{'GraphUtil':<11}"
                  f"{'ctx':<8}{'grnd':<8}{'ans':<8}")
        print(header)
        print("-" * len(header))

        for mode in modes:
            subset = [r for r in gen_records if r["mode"] == mode and (qtype == "ÖSSZES" or r["type"] == qtype)]
            if not subset:
                continue
            retrieval = rm.summarize([r["retrieval"] for r in subset])
            triads = [triad_lookup.get((r["mode"], r["repeat"], r["question_id"])) for r in subset]
            triads = [t for t in triads if t]
            triad_means = {k: mean(t[k] for t in triads) for k in TRIAD_KEYS}

            summary[f"{qtype}|{mode}"] = {"retrieval": retrieval, "triad": triad_means, "n": len(subset), "scored_n": len(triads)}

            print(f"{mode:<10}{len(subset):<5}"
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
        if r["mode"] == "graphrag" and graph["graph_helped"]:
            print(f"  {r['question_id']} ({r['type']}, ism. {r['repeat']}): "
                  f"{', '.join(graph['graph_pulled_relevant'])} "
                  f"(zaj: {graph['graph_pulled_noise_count']})")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as fh:
        json.dump({"meta": gen_data.get("meta"), "determinism":
                   {"compared": compared, "mismatches": mismatches},
                   "summary": summary}, fh, ensure_ascii=False, indent=2)
    print(f"\nMentve: {REPORT_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relevancia-alapú A/B kiértékelés: retrieval-metrikák + RAG-triád")
    parser.add_argument("--phase", choices=["generate", "score", "report", "all"], default="all")
    parser.add_argument("--modes", nargs="+", choices=list(SEARCH_MODES), default=list(SEARCH_MODES))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()

    if args.phase in ("generate", "all"):
        run_generation(tuple(args.modes), args.repeats)
    if args.phase in ("score", "all"):
        run_scoring()
    if args.phase in ("report", "all"):
        run_report()