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

# P0 méretkontroll (SEED_P0_MERETKONTROLL.md): a rerank_budget fix kerettel, a rerank_matched kérdésenként a
# referencia-mód (--match-to: kg = kg/full, graphrag) generátor-oldali kontextushosszára illesztve:
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase retrieve --modes rerank graphrag kg rerank_budget rerank_matched --repeats 1 --out-dir /app/eval_out_p0_retrieve
# a referencia ugyanabban a futásban előbb fut; a generate fázisban a --budget-from retrieval.json adja

import os
import sys
import json
import time
import csv
import hashlib
import argparse

sys.path.insert(0, "/app")  # embedder mount /app alatt van a konténerben

import rag       
import validator
import retrieval_metrics as rm
import kg_rag
import paired_stats as ps

GENERATOR_MODEL = "gemma3:4b"
JUDGE_MODEL = validator.LLM_MODEL
SEARCH_MODES = ("rerank", "graphrag", "kg")
CONTROL_MODES = ("rerank_budget", "rerank_matched")   # P0 méretkontroll, csak --modes-szal kérve fut
GRAPH_MODES = ("graphrag", "kg")       # ezekben a gráfból jövő sor similarity-je None
REPEATS = 2
KG_VARIANTS = tuple(kg_rag.KG_VARIANT_TYPES)
# a rerank_matched változata a referencia neve; a keret a referencia-rekord context_chars-a
MATCH_REFS = {"kg": ("kg", "full"), "graphrag": ("graphrag", None)}

TRIAD_KEYS = ["context_relevance", "groundedness", "answer_relevance"]
# a rekord "context" mezője: a generátornak átadott rag.build_context(results), minden sorral. Az ez előtti
# generations.json-okban (pl. eval_out_t7) a deduplikált forráslistából épült, a triádjuk ezért nem vethető össze.
CONTEXT_SOURCE = "generator-v1"

def set_out_dir(path):
    global OUT_DIR, GEN_FILE, SCORE_JSON, SCORE_CSV, REPORT_JSON, RETRIEVE_FILE, RETRIEVE_REPORT_JSON
    OUT_DIR = path
    GEN_FILE = os.path.join(OUT_DIR, "generations.json")
    SCORE_JSON = os.path.join(OUT_DIR, "scores.json")
    SCORE_CSV = os.path.join(OUT_DIR, "scores.csv")
    REPORT_JSON = os.path.join(OUT_DIR, "report.json")
    RETRIEVE_FILE = os.path.join(OUT_DIR, "retrieval.json")
    RETRIEVE_REPORT_JSON = os.path.join(OUT_DIR, "retrieval_report.json")

set_out_dir("/app/eval_out")

def runs(modes, variants, match_to=("kg",)):
    # (mód, változat) párok: a kg mód minden változattal, a rerank_matched minden referenciával, a többi egyszer,
    # változat nélkül. A rerank_matched a végére kerül, hogy a referenciája előtte lefusson.
    def vs(m):
        return variants if m == "kg" else match_to if m == "rerank_matched" else (None,)
    order = [m for m in modes if m != "rerank_matched"] + [m for m in modes if m == "rerank_matched"]
    return [(m, v) for m in order for v in vs(m)]

def search_mode_of(mode):
    # a rerank_matched ugyanaz a keresés, mint a rerank_budget, csak kérdésenként illesztett kerettel
    return "rerank_budget" if mode == "rerank_matched" else mode

def context_digest(ctx):
    return len(ctx), hashlib.sha1(ctx.encode("utf-8")).hexdigest()

def context_fields(results, guard):
    # a generátornak átadott kontextus (rag.build_context, minden sorral); gárda esetén nem generálunk -> üres
    return context_digest("" if guard else rag.build_context(results))

def budget_lookup(records):
    # (referencia-címke, ismétlés, kérdés) -> context_chars
    return {(record_label(r), r["repeat"], r["question_id"]): r["context_chars"]
            for r in records if r.get("context_chars") is not None}

def char_budget(mode, variant, repeat, qid, lookup):
    if mode == "rerank_budget":
        return rag.CONTEXT_CHAR_BUDGET
    if mode != "rerank_matched":
        return None
    ref = label(*MATCH_REFS[variant])
    budget = lookup.get((ref, repeat, qid), lookup.get((ref, 1, qid)))
    if budget is None:
        print(f"Hiba: a {label(mode, variant)} kerete hiányzik ({ref}, {qid}); a referencia-mód fusson előbb, "
              f"vagy add meg a --budget-from fájlt.")
        sys.exit(1)
    return budget

def marker(r):
    # a változat bevezetése előtti rekordokban nincs variant -> None
    return (r["mode"], r.get("variant"), r["repeat"], r["question_id"])

def label(mode, variant):
    return mode if variant is None else f"{mode}/{variant}"

def record_label(r):
    return label(r["mode"], r.get("variant"))

def base_meta(corpus, questions_meta, modes, pairs, records, repeats, questions):
    return {
        "corpus": corpus,
        "questions_corpus": questions_meta.get("corpus"),
        "modes": sorted(set(modes) | {r["mode"] for r in records}),
        "kg_variants": variant_list(pairs, records),
        "match_to": sorted({v for m, v in pairs if m == "rerank_matched"}
                           | {r.get("variant") for r in records if r["mode"] == "rerank_matched"}),
        "rerank_budget_candidates": rag.RERANK_BUDGET_CANDIDATES,
        "context_char_budget": rag.CONTEXT_CHAR_BUDGET,
        "repeats": repeats,
        "question_count": len(questions),
    }

def base_record(mode, variant, repeat, q):
    return {
        "mode": mode,
        "variant": variant,
        "repeat": repeat,
        "question_id": q["id"],
        "question": q["question"],
        "type": q["type"],
        "relevant_sections": q["relevant_sections"],
    }

def source_list(sources):
    return [{"law": s["law_name"], "section": s["paragraph"], "similarity": s.get("similarity")} for s in sources]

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

def run_generation(modes, repeats, variants=("full",), match_to=("kg",), budget_from=None):
    print("=" * 72)
    print("1. kör — Generálás és retrieval-metrikák")
    print("=" * 72)
    corpus = sanity_check()
    questions_meta, questions = rm.load_questions()
    print(f"Kérdéssor: {len(questions)} kérdés, módok: {', '.join(modes)}, ismétlés: {repeats}")

    done, records = load_records(GEN_FILE, "generate")
    if any("context_sha1" not in r for r in records):
        # a régi rekordok context-je a deduplikált forráslista, nem a generátor kontextusa: nem keverhető
        print(f"Hiba: a {GEN_FILE} {CONTEXT_SOURCE} előtti rekordokat tartalmaz; új --out-dir kell.")
        sys.exit(1)
    rag.LLM_MODEL = GENERATOR_MODEL
    # a rerank_matched kerete a retrieve fázis referencia-rekordjaiból (generátor-oldali hossz)
    budgets = budget_lookup(load_records(budget_from or RETRIEVE_FILE, "budget-from")[1]) \
        if "rerank_matched" in modes else {}

    pairs = runs(modes, variants, match_to)
    meta = {"generator_model": GENERATOR_MODEL, "context_source": CONTEXT_SOURCE,
            **base_meta(corpus, questions_meta, modes, pairs, records, repeats, questions)}
    total = len(pairs) * repeats * len(questions)
    step = 0

    for mode, variant in pairs:
        for repeat in range(1, repeats + 1):
            print(f"\n--- mód: {label(mode, variant)} | ismétlés: {repeat} ---")
            for q in questions:
                step += 1
                if (mode, variant, repeat, q["id"]) in done:
                    print(f"  [{step}/{total}] {q['id']} -- kihagyva")
                    continue

                print(f"  [{step}/{total}] {q['id']} ({q['type']}) {q['question'][:50]}...")
                budget = char_budget(mode, variant, repeat, q["id"], budgets)
                t0 = time.time()
                result = rag.ask_structured(q["question"], run_validation=False, search_mode=search_mode_of(mode),
                                            kg_variant=variant if mode == "kg" else None, char_budget=budget)
                elapsed = time.time() - t0

                sources = result.get("sources", [])
                stats = result.get("stats") or {}
                context = result["context"]
                ctx_chars, ctx_sha1 = context_digest(context)
                retrieval = rm.question_metrics(sources, q["relevant_sections"], graph_stats=stats.get("graph"),
                                                context_chars=ctx_chars)

                records.append({
                    **base_record(mode, variant, repeat, q),
                    "answer": result.get("answer", ""),
                    "context": context,
                    "sources": source_list(sources),
                    "stats": stats,
                    "char_budget": budget,
                    "context_chars": ctx_chars,
                    "context_sha1": ctx_sha1,
                    "retrieval": retrieval,
                    "generation_time_s": round(elapsed, 2),
                })
                save_records(GEN_FILE, meta, records)

                print(f"      kész ({elapsed:.1f}s, {len(sources)} forrás, recall@5={retrieval['recall@5']:.2f}, gráf hozott relevánst: {retrieval['graph']['graph_helped']})")

    print(f"\nMentve: {GEN_FILE} ({len(records)} rekord)")

def variant_list(pairs, records):
    return sorted({v for m, v in pairs if m == "kg" and v}
                  | {r.get("variant") for r in records if r["mode"] == "kg" and r.get("variant")})

def run_retrieval(modes, repeats, variants=("full",), match_to=("kg",), budget_from=None):
    print("=" * 72)
    print("Csak retrieval (LLM nélkül)")
    print("=" * 72)
    corpus = sanity_check()
    questions_meta, questions = rm.load_questions()
    pairs = runs(modes, variants, match_to)
    print(f"Kérdéssor: {len(questions)} kérdés, futások: {', '.join(label(m, v) for m, v in pairs)}, ismétlés: {repeats}")

    done, records = load_records(RETRIEVE_FILE, "retrieve")
    meta = {"phase": "retrieve", **base_meta(corpus, questions_meta, modes, pairs, records, repeats, questions)}
    external = budget_lookup(load_records(budget_from, "budget-from")[1]) if budget_from else None
    if budget_from:
        meta["budget_from"] = budget_from

    total = len(pairs) * repeats * len(questions)
    step = 0
    for mode, variant in pairs:
        for repeat in range(1, repeats + 1):
            for q in questions:
                step += 1
                if (mode, variant, repeat, q["id"]) in done:
                    continue
                budget = char_budget(mode, variant, repeat, q["id"],
                                     external if external is not None else budget_lookup(records))
                kg_variant = variant if mode == "kg" else None
                t0 = time.time()
                r = rag.retrieve_sources(q["question"], search_mode=search_mode_of(mode), kg_variant=kg_variant,
                                         char_budget=budget)
                elapsed = time.time() - t0
                sources = r["sources"]
                ctx_chars, ctx_sha1 = context_fields(r["results"], r["guard"])
                retrieval = rm.question_metrics(sources, q["relevant_sections"], graph_stats=r["graph_stats"],
                                                context_chars=ctx_chars)
                records.append({
                    **base_record(mode, variant, repeat, q),
                    "sources": source_list(sources),
                    "stats": {"search_mode": mode, "guard": r["guard"], "graph": r["graph_stats"]},
                    "char_budget": budget,
                    "context_chars": ctx_chars,
                    "context_sha1": ctx_sha1,
                    "retrieval": retrieval,
                    "retrieval_time_s": round(elapsed, 2),
                })
                print(f"  [{step}/{total}] {label(mode, variant)} ism. {repeat} {q['id']}: {len(sources)} forrás, "
                      f"{ctx_chars} kar." + (f" / {budget} keret" if budget is not None else "") +
                      f", recall@5={fmt(retrieval['recall@5'], 2)}, recall@ctx={fmt(retrieval['recall@ctx'], 2)}")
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

    meta = dict(gen_data.get("meta") or {})
    meta["judge_model"] = JUDGE_MODEL

    for i, r in enumerate(gen_records, start=1):
        if marker(r) in done:
            print(f"  [{i}/{len(gen_records)}] {r['question_id']} -- kihagyva")
            continue

        print(f"\n  [{i}/{len(gen_records)}] {record_label(r)}/{r['repeat']} | {r['question_id']} | {r['question'][:50]}...")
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
            print(f"  [{i}/{len(scored)}] {record_label(p)} | {p['question_id']} | "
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
        by_marker.setdefault((record_label(r), r["question_id"]), {})[r["repeat"]] = r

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
            elif first.get("context_sha1") != second.get("context_sha1"):
                mismatches.append(f"{mode}/{qid}: a kontextus szövege eltér")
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
    if scored:
        print(f"Triád-context: {(gen_data.get('meta') or {}).get('context_source') or 'deduplikált forráslista (generator-v1 előtti, a triád torz)'}")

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

    modes = sorted({record_label(r) for r in gen_records})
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
            subset = [r for r in gen_records if record_label(r) == mode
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

    if any(r.get("context_chars") is not None for r in gen_records):
        print("\n" + "=" * 72)
        print("Kontextus: a generátornak átadott teljes szöveg (rag.build_context)")
        print("=" * 72)
        for qtype in types + ["ÖSSZES"]:
            print(f"\n--- {qtype} ---")
            header = (f"{'mód':<24}{'n':<5}{'R@5':<8}{'R@10':<8}{'nDCG@10':<9}{'P@10':<8}{'R@ctx':<8}"
                      f"{'kar.':<8}{'szak.':<7}{'rel/1k':<8}")
            print(header)
            print("-" * len(header))
            for mode in modes:
                s = summary.get(f"{qtype}|{mode}")
                if not s:
                    continue
                m = s["retrieval"]
                print(f"{mode:<24}{s['n']:<5}{fmt(m['recall@5']):<8}{fmt(m['recall@10']):<8}{fmt(m['ndcg@10']):<9}"
                      f"{fmt(m['precision@10']):<8}{fmt(m['recall@ctx']):<8}{fmt(m['context_chars'], 0):<8}"
                      f"{fmt(m['n_sections'], 1):<7}{fmt(m['relevant_per_1k']):<8}")

        budgeted = [r for r in gen_records if r.get("char_budget") is not None and r.get("context_chars") is not None]
        if budgeted:
            print("\nKeret-diagnosztika (rerank_budget / rerank_matched):")
            budget_summary = {}
            for mode in sorted({record_label(r) for r in budgeted}):
                sub = [r for r in budgeted if record_label(r) == mode]
                st = [r["stats"]["graph"] or {} for r in sub]
                over = [r["question_id"] for r in sub if r["context_chars"] > r["char_budget"]]
                exhausted = sorted({r["question_id"] for r, g in zip(sub, st) if g.get("exhausted")})
                seed_over = sorted({r["question_id"] for r, g in zip(sub, st) if g.get("seed_over_budget")})
                fill = mean(r["context_chars"] / r["char_budget"] for r in sub if r["char_budget"])
                budget_summary[mode] = {"n": len(sub), "over_budget": over, "exhausted": exhausted,
                                        "seed_over_budget": seed_over, "mean_fill": fill,
                                        "mismatch_chars_used": sum(1 for r, g in zip(sub, st)
                                                                   if not r["stats"].get("guard")
                                                                   and g.get("chars_used") != r["context_chars"])}
                print(f"  {mode}: n={len(sub)}, átlagos kitöltés {fmt(fill)}, keret felett: {len(over)}, "
                      f"jelöltek elfogytak (a keret nem telt meg): {len(exhausted)} {exhausted}, "
                      f"a seedek egyedül is a keret felett: {len(seed_over)} {seed_over}, "
                      f"chars_used ≠ context_chars: {budget_summary[mode]['mismatch_chars_used']}")
            summary["budget_diagnostics"] = budget_summary

    # páros statisztika kérdésenként: csak a bemenetben meglévő párokra (paired_stats.py)
    paired = {}
    rows = ps.pair_table(gen_records, ps.RETRIEVAL_PAIRS, ps.RETRIEVAL_METRICS, ps.retrieval_value)
    if rows:
        paired["retrieval"] = {"rows": rows, "decision": ps.decide(rows)}
        ps.print_table(rows, "Páros statisztika, retrieval; * = fő pár")
        if paired["retrieval"]["decision"]:
            ps.print_decision(paired["retrieval"]["decision"])
    rows = ps.pair_table(scored, ps.TRIAD_PAIRS, ps.TRIAD_METRICS, ps.triad_value) if scored else []
    if rows:
        paired["triad"] = {"rows": rows}
        ps.print_table(rows, "Páros statisztika, triád")

    print("\nGraph Utilization részletei:")
    for r in gen_records:
        graph = r["retrieval"]["graph"]
        if r["mode"] in GRAPH_MODES and graph["graph_helped"]:
            print(f"  [{record_label(r)}] {r['question_id']} ({r['type']}, ism. {r['repeat']}): "
                  f"{', '.join(graph['graph_pulled_relevant'])} "
                  f"(zaj: {graph['graph_pulled_noise_count']})")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump({"meta": gen_data.get("meta"), "determinism":
                   {"compared": compared, "mismatches": mismatches},
                   "summary": summary, "paired": paired}, fh, ensure_ascii=False, indent=2)
    print(f"\nMentve: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relevancia-alapú A/B kiértékelés: retrieval-metrikák + RAG-triád")
    parser.add_argument("--phase", choices=["retrieve", "generate", "score", "grounding", "report", "all"], default="all")
    parser.add_argument("--modes", nargs="+", choices=list(SEARCH_MODES + CONTROL_MODES), default=list(SEARCH_MODES))
    parser.add_argument("--kg-variant", nargs="+", choices=list(KG_VARIANTS), default=["full"],
                        help="a kg mód ablációs változatai (melyik fogalom–fogalom réteg él)")
    parser.add_argument("--match-to", nargs="+", choices=list(MATCH_REFS), default=["kg", "graphrag"],
                        help="a rerank_matched referenciái: kérdésenként ezek kontextushosszára illeszt")
    parser.add_argument("--budget-from", default=None,
                        help="retrieval.json, amelyből a rerank_matched a referencia hosszát veszi")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out-dir", default=None, help="külön kimeneti könyvtár (füstteszthez)")
    args = parser.parse_args()
    if args.out_dir:
        set_out_dir(args.out_dir)

    if args.phase == "retrieve":
        run_retrieval(tuple(args.modes), args.repeats, tuple(args.kg_variant), tuple(args.match_to), args.budget_from)
        run_report(RETRIEVE_FILE, RETRIEVE_REPORT_JSON, with_triad=False)
    if args.phase in ("generate", "all"):
        run_generation(tuple(args.modes), args.repeats, tuple(args.kg_variant), tuple(args.match_to), args.budget_from)
    if args.phase in ("score", "all"):
        run_scoring()
    if args.phase in ("grounding", "all"):
        run_grounding()
    if args.phase in ("report", "all"):
        run_report()