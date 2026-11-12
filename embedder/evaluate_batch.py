# futtatás
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase generate
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase score
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase grounding
#  docker compose run --rm embedder python /app/evaluate_batch.py --phase report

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
from retrieval_metrics import mean
from kg import search as kg_search
import paired_stats as ps
from paired_stats import fmt, record_label

GENERATOR_MODEL = rag.LLM_MODEL
JUDGE_MODEL = validator.LLM_MODEL
SEARCH_MODES = ("rerank", "graphrag", "kg")
CONTROL_MODES = ("rerank_budget", "rerank_matched")
GRAPH_MODES = ("graphrag", "kg")
REPEATS = 2
KG_VARIANTS = tuple(kg_search.KG_VARIANT_TYPES)
MATCH_REFS = {"kg": ("kg", "full"), "graphrag": ("graphrag", None)}

TRIAD_KEYS = ["context_relevance", "groundedness", "answer_relevance"]
QUESTION_SET = "vegleges"   # --question-set: vegleges / felsorolo / fuggetlen / all
QUESTION_IDS = None         # --questions: részmérés, csak ezek a kérdésazonosítók

def set_out_dir(path):
    """Beállítja a kimeneti könyvtárat és benne a mérési fájlok (generálás, pontok, riport, retrieval) útvonalát."""
    global OUT_DIR, GEN_FILE, SCORE_JSON, SCORE_CSV, REPORT_JSON, RETRIEVE_FILE, RETRIEVE_REPORT_JSON
    OUT_DIR = path
    GEN_FILE, SCORE_JSON, SCORE_CSV, REPORT_JSON, RETRIEVE_FILE, RETRIEVE_REPORT_JSON = (
        os.path.join(OUT_DIR, f) for f in ("generations.json", "scores.json", "scores.csv", "report.json",
                                           "retrieval.json", "retrieval_report.json"))

set_out_dir("/app/eval_out")

def runs(modes, variants, match_to=("kg",)):
    """A futtatandó ``(mód, változat)`` párok.

    A ``kg`` mód minden változattal, a ``rerank_matched`` minden referenciával, a többi egyszer, változat nélkül
    fut; a ``rerank_matched`` a végére kerül, mert a referenciák kontextushosszát használja.
    """
    per_mode = {"kg": variants, "rerank_matched": match_to}
    order = [m for m in modes if m != "rerank_matched"] + [m for m in modes if m == "rerank_matched"]
    return [(m, v) for m in order for v in per_mode.get(m, (None,))]

def search_mode_of(mode):
    """A ``rag.retrieve`` keresési módja: a ``rerank_matched`` ugyanaz, mint a ``rerank_budget``, csak kérdésenként illesztett kerettel."""
    return "rerank_budget" if mode == "rerank_matched" else mode

def context_digest(ctx):
    """A kontextus hossza és SHA-1 ujjlenyomata (a determinizmus-ellenőrzéshez)."""
    return len(ctx), hashlib.sha1(ctx.encode("utf-8")).hexdigest()

def budget_lookup(records):
    """A rekordok kontextushossza ``(címke, ismétlés, kérdés)`` kulccsal (a ``rerank_matched`` keretéhez)."""
    return {(record_label(r), r["repeat"], r["question_id"]): r["context_chars"] for r in records if r.get("context_chars") is not None}

def char_budget(mode, variant, repeat, qid, lookup):
    """A futás karakterkerete: ``rerank_budget``-nél a teljes keret, ``rerank_matched``-nél a referencia kontextushossza.

    Más módnál ``None``. Ha a referencia hiányzik, hibával kilép.
    """
    if mode == "rerank_budget":
        return rag.CONTEXT_CHAR_BUDGET
    if mode != "rerank_matched":
        return None
    ref = label(*MATCH_REFS[variant])
    budget = lookup.get((ref, repeat, qid), lookup.get((ref, 1, qid)))
    if budget is None:
        print(f"Hiba: a {label(mode, variant)} kerete hiányzik ({ref}, {qid}); a referencia-mód fusson előbb, vagy add meg a --budget-from fájlt.")
        sys.exit(1)
    return budget

def marker(r):
    """A rekord egyedi kulcsa: ``(mód, változat, ismétlés, kérdés)``."""
    return (r["mode"], r.get("variant"), r["repeat"], r["question_id"])

def label(mode, variant):
    """A futás címkéje: ``mód`` vagy ``mód/változat``."""
    return mode if variant is None else f"{mode}/{variant}"

def banner(title):
    """Kiír egy kiemelt címsort."""
    print("=" * 72)
    print(title)
    print("=" * 72)

def read_json(path):
    """Beolvas egy JSON-fájlt; ha nincs meg, hibával kilép."""
    if not os.path.exists(path):
        print(f"Hiba: nincs {path}")
        sys.exit(1)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

def base_meta(corpus, questions_meta, modes, pairs, records, repeats, questions):
    """A mérés metája: korpusz, kérdéskészlet, módok és változatok, reranker- és seed-beállítás, keretek."""
    def used(mode):
        """Egy mód változatai a mostani futásban és a már meglévő rekordokban együtt."""
        return ({v for m, v in pairs if m == mode} | {r.get("variant") for r in records if r["mode"] == mode})
    return {
        "corpus": corpus,
        "questions_corpus": questions_meta.get("corpus"),
        "modes": sorted(set(modes) | {r["mode"] for r in records}),
        "kg_variants": sorted(used("kg") - {None}),
        "match_to": sorted(used("rerank_matched")),
        "question_set": QUESTION_SET,
        "rerank_model": rag.RERANK_MODEL,
        "rerank_max_length": rag.RERANK_MAX_LENGTH,
        "rerank_budget_candidates": rag.RERANK_BUDGET_CANDIDATES,
        "seed_per_section": rag.SEED_PER_SECTION,
        "context_char_budget": rag.CONTEXT_CHAR_BUDGET,
        "repeats": repeats,
        "question_count": len(questions),
    }

def sanity_check():
    """Ellenőrzi, hogy van-e szakasz és vektorizált chunk; visszatérés: a darabszámok, üres korpusznál kilép."""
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
    """A korábbi futás rekordjai a folytatáshoz: ``(kész kulcsok, rekordok)``; ha nincs fájl, üres."""
    if not os.path.exists(path):
        return set(), []
    records = read_json(path).get("records", [])
    print(f"Folytatás: {len(records)} kész rekord a {phase} fázisból.")
    return {marker(r) for r in records}, records

def save_records(path, meta, records):
    """Kiírja a metát és a rekordokat a megadott JSON-fájlba."""
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "records": records}, fh, ensure_ascii=False, indent=2)

def run_questions(generate, modes, repeats, variants=("full",), match_to=("kg",), budget_from=None):
    """Az 1. kör: a kérdések lefuttatása minden kért módban és ismétlésben.

    ``generate=True``: visszakeresés és generálás (``generations.json``); ``False``: csak visszakeresés, LLM nélkül
    (``retrieval.json``). A már kész rekordokat kihagyja; ha a meglévő rekordok más rerankerrel, seed-lépéssel vagy
    kérdéskészlettel készültek, kilép.
    """
    banner("1. kör — Generálás és retrieval-metrikák" if generate else "Csak retrieval (LLM nélkül)")
    corpus = sanity_check()
    questions_meta, questions = rm.load_questions(question_set=QUESTION_SET)
    if QUESTION_IDS:
        questions = [q for q in questions if q["id"] in QUESTION_IDS]
    pairs = runs(modes, variants, match_to)
    print(f"Kérdéssor: {len(questions)} kérdés, futások: {', '.join(label(m, v) for m, v in pairs)}, ismétlés: {repeats}")

    path = GEN_FILE if generate else RETRIEVE_FILE
    done, records = load_records(path, "generate" if generate else "retrieve")
    # más rerankerrel, seed-lépéssel vagy kérdéskészlettel készült rekordok mellé nem folytatunk
    if records:
        old = read_json(path).get("meta", {})
        for key, now in (("rerank_model", rag.RERANK_MODEL), ("rerank_max_length", rag.RERANK_MAX_LENGTH),
                         ("seed_per_section", rag.SEED_PER_SECTION), ("question_set", QUESTION_SET)):
            if old.get(key) != now:
                print(f"Hiba: a {path} rekordjai más beállítással készültek ({key}: {old.get(key)}, most: {now}); a {OUT_DIR} mappát nevezd át, vagy adj meg másik --out-dir-t.")
                sys.exit(1)
    if generate:
        budget_from = (budget_from or RETRIEVE_FILE) if "rerank_matched" in modes else None
        meta = {"generator_model": GENERATOR_MODEL}
    else:
        meta = {"phase": "retrieve"}
    meta.update(base_meta(corpus, questions_meta, modes, pairs, records, repeats, questions))
    external = budget_lookup(load_records(budget_from, "budget-from")[1]) if budget_from else None
    if budget_from and not generate:
        meta["budget_from"] = budget_from

    total = len(pairs) * repeats * len(questions)
    step = 0
    for mode, variant in pairs:
        for repeat in range(1, repeats + 1):
            if generate:
                print(f"\n--- mód: {label(mode, variant)} | ismétlés: {repeat} ---")
            for q in questions:
                step += 1
                if (mode, variant, repeat, q["id"]) in done:
                    if generate:
                        print(f"  [{step}/{total}] {q['id']} -- kihagyva")
                    continue
                if generate:
                    print(f"  [{step}/{total}] {q['id']} ({q['type']}) {q['question'][:50]}...")
                budget = char_budget(mode, variant, repeat, q["id"], external if external is not None else budget_lookup(records))
                kw = {"search_mode": search_mode_of(mode), "kg_variant": variant if mode == "kg" else None, "char_budget": budget}
                t0 = time.time()
                if generate:
                    result = rag.ask_structured(q["question"], run_validation=False, **kw)
                    sources, stats, context = result.get("sources", []), result.get("stats") or {}, result["context"]
                    graph_stats = stats.get("graph")
                else:
                    r = rag.retrieve_sources(q["question"], **kw)
                    sources, graph_stats = r["sources"], r["graph_stats"]
                    stats = {"search_mode": mode, "guard": r["guard"], "graph": graph_stats}
                    # a generátornak átadott kontextus; gárda esetén nem generálunk -> üres
                    context = "" if r["guard"] else rag.build_context(r["results"])
                elapsed = time.time() - t0
                ctx_chars, ctx_sha1 = context_digest(context)
                retrieval = rm.question_metrics(sources, q["relevant_sections"], graph_stats=graph_stats, context_chars=ctx_chars)
                record = {"mode": mode, "variant": variant, "repeat": repeat, "question_id": q["id"],
                          "question": q["question"], "type": q["type"], "relevant_sections": q["relevant_sections"]}
                record.update({k: q[k] for k in ("category", "expected_patterns") if k in q})
                if generate:
                    record.update(answer=result.get("answer", ""), context=context)
                record.update(sources=[{"law": s["law_name"], "section": s["paragraph"],
                                        "similarity": s.get("similarity")} for s in sources],
                              stats=stats, char_budget=budget, context_chars=ctx_chars, context_sha1=ctx_sha1,
                              retrieval=retrieval)
                record["generation_time_s" if generate else "retrieval_time_s"] = round(elapsed, 2)
                records.append(record)
                if generate:
                    save_records(path, meta, records)
                    print(f"      kész ({elapsed:.1f}s, {len(sources)} forrás, recall@5={retrieval['recall@5']:.2f}, gráf hozott relevánst: {retrieval['graph']['graph_helped']})")
                else:
                    print(f"  [{step}/{total}] {label(mode, variant)} ism. {repeat} {q['id']}: {len(sources)} forrás, "
                          f"{ctx_chars} kar." + (f" / {budget} keret" if budget is not None else "") +
                          f", recall@5={fmt(retrieval['recall@5'], 2)}, recall@ctx={fmt(retrieval['recall@ctx'], 2)}")
            save_records(path, meta, records)

    save_records(path, meta, records)
    print(f"\nMentve: {path} ({len(records)} rekord)")

def run_scoring():
    """A 2. kör: a két LLM-bírós pont (context és answer relevance) a generált válaszokra, folytatható."""
    banner(f"2. kör — Pontozás ({JUDGE_MODEL})")
    gen_data = read_json(GEN_FILE)
    gen_records = gen_data["records"]
    done, scored = load_records(SCORE_JSON, "score")
    meta = {**(gen_data.get("meta") or {}), "judge_model": JUDGE_MODEL}

    for i, r in enumerate(gen_records, start=1):
        if marker(r) in done:
            print(f"  [{i}/{len(gen_records)}] {r['question_id']} -- kihagyva")
            continue

        print(f"\n  [{i}/{len(gen_records)}] {record_label(r)}/{r['repeat']} | {r['question_id']} | {r['question'][:50]}...")
        t0 = time.time()
        scores = {
            "context_relevance": validator.score_context_relevance(r["question"], r["context"]),
            "answer_relevance": validator.score_answer_relevance(r["question"], r["answer"]),
        }
        elapsed = time.time() - t0
        for key, value in scores.items():
            print(f"      {key:<20}: {'Hiba' if value is None else f'{value:.2f}'}")

        scored.append({
            **{k: r.get(k) for k in ("mode", "variant", "repeat", "question_id", "question", "type")},
            "context_relevance": scores["context_relevance"],
            "groundedness": None,
            "answer_relevance": scores["answer_relevance"],
            "failed_metrics": [k for k, v in scores.items() if v is None],
            "scoring_time_s": round(elapsed, 2),
        })
        save_records(SCORE_JSON, meta, scored)

    write_scores_csv(scored)
    print(f"\nMentve: {SCORE_JSON}")
    print(f"Mentve: {SCORE_CSV}")

def write_scores_csv(scored):
    """A pontokat pontosvesszős CSV-be írja (a sikertelen metrikák ``Hiba`` értékkel)."""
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
    """A 3. kör: groundedness NLI-vel, a GPU-n (előtte kiüríti az Ollamát)."""
    device = validator.nli_device()
    banner(f"3. kör — Groundedness ({validator.GROUNDEDNESS_METHOD}, {device})")
    gen = {marker(r): r for r in read_json(GEN_FILE)["records"]}
    data = read_json(SCORE_JSON)
    meta = {**(data.get("meta") or {}), "groundedness_method": validator.GROUNDEDNESS_METHOD, "groundedness_device": device}
    scored = data["records"]
    with validator.nli_session():
        for i, p in enumerate(scored, start=1):
            r = gen[marker(p)]
            t0 = time.time()
            p["groundedness"] = g = validator.score_groundedness_nli(r["context"], r["answer"])
            p["failed_metrics"] = [k for k in TRIAD_KEYS if p.get(k) is None]
            print(f"  [{i}/{len(scored)}] {record_label(p)} | {p['question_id']} | {'Hiba' if g is None else f'{g:.2f}'} ({time.time() - t0:.1f} s)")
    save_records(SCORE_JSON, meta, scored)
    write_scores_csv(scored)
    print(f"\nMentve: {SCORE_JSON}")
    print(f"Mentve: {SCORE_CSV}")

def check_determinism(gen_records):
    """Összeveti az ismétléseket (találati sor, kontextus, metrikák); visszatérés: ``(összevetések, eltérések)``."""
    by_marker = {}
    for r in gen_records:
        by_marker.setdefault((record_label(r), r["question_id"]), {})[r["repeat"]] = r

    mismatches = []
    compared = 0
    for (mode, qid), per_repeat in sorted(by_marker.items()):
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

def print_table(title, header, rows):
    """Kiír egy egyszerű szöveges táblázatot."""
    print(f"\n--- {title} ---")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(row)

def run_report(source=None, report_path=None, with_triad=True):
    """Összesítő riport: retrieval-metrikák, helyesség, triád, determinizmus és páros statisztika.

    ``source``: a generálási vagy a retrieval-rekordok fájlja; ``with_triad=False`` a csak visszakereséses körhöz.
    """
    gen_data = read_json(source or GEN_FILE)
    report_path = report_path or REPORT_JSON
    gen_records = gen_data["records"]

    scored = read_json(SCORE_JSON).get("records", []) if with_triad and os.path.exists(SCORE_JSON) else []
    triad_lookup = {marker(s): s for s in scored}

    print()
    banner("Determinizmus-ellenőrzés")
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
    if graph_records and sum(r["retrieval"]["graph"]["graph_pulled_count"] for r in graph_records) == 0:
        print(" Gráf: a gráf nem hozott releváns forrást.")

    # helyesség: csak a várt mintával bíró kérdéseken
    for r in gen_records:
        if r.get("expected_patterns") and "answer" in r:
            r["correct"] = rm.answer_correct(r["answer"], r["expected_patterns"])

    modes = sorted({record_label(r) for r in gen_records})
    types = sorted({r["type"] for r in gen_records})
    # kategóriánkénti bontás
    groups = [(t, lambda r, t=t: t == "ÖSSZES" or r["type"] == t) for t in types + ["ÖSSZES"]]
    groups += [(f"cat:{c}", lambda r, c=c: r.get("category") == c) for c in sorted({r["category"] for r in gen_records if r.get("category")})]
    summary = {}
    for qtype, member in groups:
        for mode in modes:
            subset = [r for r in gen_records if record_label(r) == mode and member(r)]
            if subset:
                triads = [t for t in (triad_lookup.get(marker(r)) for r in subset) if t]
                corr = [r["correct"] for r in subset if "correct" in r]
                summary[f"{qtype}|{mode}"] = {"retrieval": rm.summarize([r["retrieval"] for r in subset]),
                                              "triad": {k: mean(t[k] for t in triads) for k in TRIAD_KEYS},
                                              "correct": mean(corr) if corr else None, "correct_n": len(corr),
                                              "n": len(subset), "scored_n": len(triads)}
    if any("correct" in r for r in gen_records):
        print()
        banner("Helyesség (számszerű várt válasz)")
        for qtype, _ in groups:
            cells = [f"{mode} {fmt(summary[f'{qtype}|{mode}']['correct'])} (n={summary[f'{qtype}|{mode}']['correct_n']})"
                     for mode in modes if summary.get(f"{qtype}|{mode}", {}).get("correct") is not None]
            if cells:
                print(f"  {qtype:<16} " + " | ".join(cells))

    print()
    banner("A/B eredménytábla típus szerint bontva")
    header = (f"{'mód':<22}{'n':<5}{'R@3':<8}{'R@5':<8}{'R@10':<8}{'P@5':<8}{'MRR':<8}{'nDCG@5':<9}{'GraphUtil':<11}{'ctx':<8}{'grnd':<8}{'ans':<8}")
    for qtype in types + ["ÖSSZES"]:
        rows = []
        for mode in modes:
            s = summary.get(f"{qtype}|{mode}")
            if not s:
                continue
            m, t = s["retrieval"], s["triad"]
            rows.append(f"{mode:<22}{s['n']:<5}"
                        f"{fmt(m['recall@3']):<8}{fmt(m['recall@5']):<8}"
                        f"{fmt(m['recall@10']):<8}{fmt(m['precision@5']):<8}"
                        f"{fmt(m['mrr']):<8}{fmt(m['ndcg@5']):<9}"
                        f"{m['graph_helped_count']}/{s['n']:<8}"
                        f"{fmt(t['context_relevance'], 2):<8}"
                        f"{fmt(t['groundedness'], 2):<8}"
                        f"{fmt(t['answer_relevance'], 2):<8}")
        print_table(qtype, header, rows)

    print()
    banner("Kontextus: a generátornak átadott teljes szöveg (rag.build_context)")
    header = (f"{'mód':<24}{'n':<5}{'R@5':<8}{'R@10':<8}{'nDCG@10':<9}{'P@10':<8}{'R@ctx':<8}{'kar.':<8}{'szak.':<7}{'rel/1k':<8}")
    for qtype in types + ["ÖSSZES"]:
        rows = []
        for mode in modes:
            s = summary.get(f"{qtype}|{mode}")
            if not s:
                continue
            m = s["retrieval"]
            rows.append(f"{mode:<24}{s['n']:<5}{fmt(m['recall@5']):<8}{fmt(m['recall@10']):<8}{fmt(m['ndcg@10']):<9}"
                        f"{fmt(m['precision@10']):<8}{fmt(m['recall@ctx']):<8}{fmt(m['context_chars'], 0):<8}"
                        f"{fmt(m['n_sections'], 1):<7}{fmt(m['relevant_per_1k']):<8}")
        print_table(qtype, header, rows)

    budgeted = [r for r in gen_records if r.get("char_budget") is not None]
    if budgeted:
        print("\nKeret-diagnosztika (rerank_budget / rerank_matched):")
        budget_summary = {}
        for mode in sorted({record_label(r) for r in budgeted}):
            sub = [(r, r["stats"]["graph"] or {}) for r in budgeted if record_label(r) == mode]
            b = {"n": len(sub),
                 "over_budget": [r["question_id"] for r, _ in sub if r["context_chars"] > r["char_budget"]],
                 "exhausted": sorted({r["question_id"] for r, g in sub if g.get("exhausted")}),
                 "seed_over_budget": sorted({r["question_id"] for r, g in sub if g.get("seed_over_budget")}),
                 "mean_fill": mean(r["context_chars"] / r["char_budget"] for r, _ in sub if r["char_budget"]),
                 "mismatch_chars_used": sum(1 for r, g in sub if not r["stats"].get("guard")
                                            and g.get("chars_used") != r["context_chars"])}
            budget_summary[mode] = b
            print(f"  {mode}: n={b['n']}, átlagos kitöltés {fmt(b['mean_fill'])}, keret felett: {len(b['over_budget'])}, "
                  f"jelöltek elfogytak (a keret nem telt meg): {len(b['exhausted'])} {b['exhausted']}, "
                  f"a seedek egyedül is a keret felett: {len(b['seed_over_budget'])} {b['seed_over_budget']}, "
                  f"chars_used ≠ context_chars: {b['mismatch_chars_used']}")
        summary["budget_diagnostics"] = budget_summary

    paired = {}
    rows = ps.pair_table(gen_records, ps.RETRIEVAL_PAIRS, ps.RETRIEVAL_METRICS, ps.retrieval_value)
    if any("correct" in r for r in gen_records):
        rows += ps.pair_table(gen_records, ps.RETRIEVAL_PAIRS, ("correct",), ps.correct_value)
    if rows:
        primary = ps.primary_for((gen_data.get("meta") or {}).get("question_set", "alap"))
        paired["retrieval"] = {"rows": rows, "decision": ps.decide(rows, primary)}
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
                        help="a kg mód ablációs változatai (fogalom–fogalom rétegek, vektoros illesztés, CITES; kg/search.py)")
    parser.add_argument("--match-to", nargs="+", choices=list(MATCH_REFS), default=["kg", "graphrag"],
                        help="a rerank_matched referenciái: kérdésenként ezek kontextushosszára illeszt")
    parser.add_argument("--budget-from", default=None, help="retrieval.json, amelyből a rerank_matched a referencia hosszát veszi")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out-dir", default=None, help="külön kimeneti könyvtár (füstteszthez)")
    parser.add_argument("--question-set", choices=list(rm.QUESTION_SETS), default="vegleges", help="vegleges, felsorolo, fuggetlen, all")
    parser.add_argument("--questions", nargs="+", default=None, help="részmérés: csak ezek a kérdésazonosítók (pl. V14 V15)")
    args = parser.parse_args()
    if args.out_dir:
        set_out_dir(args.out_dir)
    QUESTION_SET = args.question_set
    QUESTION_IDS = set(args.questions) if args.questions else None
    phase_args = (tuple(args.modes), args.repeats, tuple(args.kg_variant), tuple(args.match_to), args.budget_from)

    if args.phase == "retrieve":
        run_questions(False, *phase_args)
        run_report(RETRIEVE_FILE, RETRIEVE_REPORT_JSON, with_triad=False)
    if args.phase in ("generate", "all"):
        run_questions(True, *phase_args)
    if args.phase in ("score", "all"):
        run_scoring()
    if args.phase in ("grounding", "all"):
        run_grounding()
    if args.phase in ("report", "all"):
        run_report()
