# A tudásgráf LLM-es rétege: fogalmak közti kapcsolatok tipizálása ZÁRT szókinccsel.
# Az entitásokat NEM az LLM találja ki: a kg_build.py determinisztikus fogalmai közül
# kap listát szakaszonként, és csak ezek közti, a szövegből igazolható kapcsolatot adhat
# vissza (Ollama JSON-séma, enum a fogalomnevekre és a kapcsolattípusokra).
#
# Futtatás (egyszerre csak ez fusson az Ollamán):
#   docker compose run --rm embedder python /app/kg_relations.py --gold --limit 20   # mintapróba
#   docker compose run --rm embedder python /app/kg_relations.py                     # teljes futás (resume-olható)
#   docker compose run --rm embedder python /app/kg_relations.py --load              # igazolt élek → kg_edges

import os
import re
import sys
import json
import time
import hashlib
import argparse
import datetime

import requests
import psycopg2

sys.path.insert(0, "/app")

import kg_build
import kg_rag

DB_URL = os.getenv("DATABASE_URL")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")

MODEL = "gemma3:4b"
PROMPT_VERSION = "kgrel-v1"
SEED = 42
NUM_CTX = 8192
NUM_PREDICT = 900
WINDOW_CHARS = 6000
MAX_CONCEPTS_PER_WINDOW = 10
MIN_CONCEPTS_PER_WINDOW = 2
MAX_RELATIONS = 8
MAX_EVIDENCE_CHARS = 200

OUT_DIR = "/app/kg_out"
RAW_FILE = os.path.join(OUT_DIR, "relations_raw.jsonl")
FAIL_FILE = os.path.join(OUT_DIR, "relations_failures.jsonl")
META_FILE = os.path.join(OUT_DIR, "relations_meta.json")

RELATION_TYPES = {
    "applies_to": "az első (szabály, adónem, kedvezmény) a másodikra vonatkozik",
    "exempts": "az első mentesíti a másodikat, vagy a második mentes az első alól",
    "excludes": "az első kizárja a másodikat / a második nem tartozik az első alá",
    "requires": "az első feltétele vagy előfeltétele a második",
    "obligation_of": "az első a második kötelezettsége",
    "subtype_of": "az első a második egy fajtája vagy esete",
    "part_of": "az első a második része",
    "determined_by": "az első a második alapján határozandó meg vagy számítandó",
}

_PROMPT = """Magyar adójogi szakasz szövegében kapcsolatokat keresünk ELŐRE MEGADOTT fogalmak között.

SZAKASZ: {law} {section}
SZÖVEG:
{text}

FOGALMAK (csak ezek használhatók, pontosan ebben az alakban):
{concepts}

KAPCSOLATTÍPUSOK:
{types}

Feladat: add vissza azokat a kapcsolatokat a fenti fogalmak között, amelyeket a SZÖVEG kifejezetten
kimond. Minden kapcsolathoz adj szó szerinti, legfeljebb {max_ev} karakteres idézetet a szövegből
(evidence), amely a kapcsolatot alátámasztja.
- Ne következtess, ne használj külső tudást.
- Ha a szöveg nem mond ki kapcsolatot, adj vissza üres listát. A kevesebb, de biztos kapcsolat jobb.
- Legfeljebb {max_rel} kapcsolat."""


# ------------------------------------------------------------- segédek

def split_windows(text, window_chars=WINDOW_CHARS):
    if len(text) <= window_chars:
        return [text]
    windows, rest = [], text
    while len(rest) > window_chars:
        cut = max(rest.rfind("; ", 0, window_chars), rest.rfind(". ", 0, window_chars))
        if cut < window_chars // 2:
            cut = rest.rfind(" ", 0, window_chars)
        if cut < window_chars // 2:
            cut = window_chars
        windows.append(rest[:cut + 1].strip())
        rest = rest[cut + 1:].lstrip()
    if rest.strip():
        windows.append(rest.strip())
    return windows

def _norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().casefold()

def input_hash(window, concepts):
    h = hashlib.sha1()
    h.update(window.encode("utf-8"))
    h.update("\x1f".join(concepts).encode("utf-8"))
    return h.hexdigest()[:16]

def schema_for(concepts):
    return {
        "type": "object",
        "properties": {
            "relations": {
                "type": "array",
                "maxItems": MAX_RELATIONS,
                "items": {
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "enum": concepts},
                        "dst": {"type": "string", "enum": concepts},
                        "type": {"type": "string", "enum": list(RELATION_TYPES)},
                        "evidence": {"type": "string", "maxLength": MAX_EVIDENCE_CHARS},
                    },
                    "required": ["src", "dst", "type", "evidence"],
                },
            }
        },
        "required": ["relations"],
    }

def call_llm(prompt, schema, model):
    r = requests.post(f"{OLLAMA_HOST}/api/generate", json={
        "model": model, "prompt": prompt, "stream": False, "format": schema,
        "options": {"temperature": 0.0, "seed": SEED, "top_k": 1, "top_p": 1.0,
                    "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
    }, timeout=600)
    r.raise_for_status()
    d = r.json()
    return d.get("response", ""), d.get("prompt_eval_count"), d.get("eval_count"), d.get("done_reason")

def validate(raw, window, concepts):
    data = json.loads(raw)                      # a csonkolt JSON itt hangosan elhasal
    allowed = set(concepts)
    wnorm = _norm(window)
    out, rejected, unverified = [], 0, 0
    seen = set()
    for it in (data.get("relations") or [])[:MAX_RELATIONS]:
        src, dst, typ = it.get("src"), it.get("dst"), it.get("type")
        if src not in allowed or dst not in allowed or src == dst or typ not in RELATION_TYPES:
            rejected += 1
            continue
        ev = (it.get("evidence") or "")[:MAX_EVIDENCE_CHARS]
        verified = bool(ev) and _norm(ev) in wnorm
        unverified += not verified
        key = (src, dst, typ)
        if key in seen:
            continue
        seen.add(key)
        out.append({"src": src, "dst": dst, "type": typ, "evidence": ev, "verified": verified})
    return out, rejected, unverified

def append_jsonl(path, rec):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

def done_keys():
    keys = set()
    if os.path.exists(RAW_FILE):
        with open(RAW_FILE, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                keys.add((r["prompt_version"], r["model"], r["input_hash"]))
    return keys


# ------------------------------------------------------------- feladatok

def gold_sections(path="/app/tesztkerdesek.json"):
    topic = {"ÁFA törvény": "AFA", "SZJA törvény": "SZJA"}
    with open(path, encoding="utf-8") as fh:
        qs = json.load(fh)["questions"]
    return sorted({f"section:{topic[r['law']]}:{r['section']}" for q in qs for r in q["relevant_sections"]})

def build_tasks(cur, idx, only=None):
    # szakaszszöveg a KG futás hatályállapotából
    tasks = []
    for sec in kg_build.load_sections_db(cur, idx.snapshot_date):
        topic, name, num, content = sec["topic"], sec["short_name"], sec["section_number"], sec["content"]
        sk = f"section:{topic}:{num}"
        if only is not None and sk not in only:
            continue
        matcher = idx._matchers.get(topic)
        if matcher is None:
            continue
        for wi, window in enumerate(split_windows(content or "")):
            found = matcher.find(window)
            keys = sorted(found, key=lambda k: (-idx.nodes[k]["props"].get("idf", 0), k))
            keys = keys[:MAX_CONCEPTS_PER_WINDOW]
            if len(keys) < MIN_CONCEPTS_PER_WINDOW:
                continue
            labels = [idx.nodes[k]["label"] for k in keys]
            tasks.append({"topic": topic, "short_name": name, "section_number": num, "window_index": wi,
                          "window": window, "concept_keys": keys, "concepts": labels})
    return tasks


# ------------------------------------------------------------- futtatás

def run_extraction(args):
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    run_id, snapshot = kg_rag.resolve_run(cur, args.run_id)
    idx = kg_rag.load_index(cur, run_id, snapshot)

    only = set(gold_sections()) if args.gold else None
    if args.sections:
        only = set(f"section:{s.strip()}" for s in args.sections.split(","))
    tasks = build_tasks(cur, idx, only)
    cur.close()
    conn.close()
    if args.limit:
        tasks = tasks[:args.limit]

    done = set() if args.no_resume else done_keys()
    types_txt = "\n".join(f"- {k}: {v}" for k, v in RELATION_TYPES.items())
    print(f"KG-futás: {run_id} ({snapshot}) | ablak: {len(tasks)} | modell: {args.model} | prompt: {PROMPT_VERSION}")

    started = datetime.datetime.now()
    durations, stats = [], {"ok": 0, "ok_empty": 0, "failed": 0, "skipped": 0, "truncated": 0,
                            "relations": 0, "verified": 0, "rejected": 0, "unverified": 0}
    for i, t in enumerate(tasks, 1):
        h = input_hash(t["window"], t["concepts"])
        if (PROMPT_VERSION, args.model, h) in done:
            stats["skipped"] += 1
            continue
        prompt = _PROMPT.format(law=t["short_name"], section=t["section_number"], text=t["window"],
                                concepts="\n".join(f"- {c}" for c in t["concepts"]), types=types_txt,
                                max_ev=MAX_EVIDENCE_CHARS, max_rel=MAX_RELATIONS)
        t0 = time.time()
        raw = ""
        try:
            raw, p_tok, o_tok, reason = call_llm(prompt, schema_for(t["concepts"]), args.model)
            if reason == "length":
                stats["truncated"] += 1
            rels, rejected, unverified = validate(raw, t["window"], t["concepts"])
        except Exception as e:  # a hibát megőrizzük, nem nyeljük el
            stats["failed"] += 1
            append_jsonl(FAIL_FILE, {"prompt_version": PROMPT_VERSION, "model": args.model, "input_hash": h,
                                     "topic": t["topic"], "section_number": t["section_number"],
                                     "window_index": t["window_index"], "error": f"{type(e).__name__}: {e}",
                                     "raw": raw[:2000]})
            print(f"  [{i}/{len(tasks)}] {t['topic']} {t['section_number']}/{t['window_index']} -- HIBA: {e}")
            continue
        dt = time.time() - t0
        durations.append(dt)
        stats["ok_empty" if not rels else "ok"] += 1
        stats["relations"] += len(rels)
        stats["verified"] += sum(r["verified"] for r in rels)
        stats["rejected"] += rejected
        stats["unverified"] += unverified
        key_of = dict(zip(t["concepts"], t["concept_keys"]))
        append_jsonl(RAW_FILE, {
            "prompt_version": PROMPT_VERSION, "model": args.model, "input_hash": h, "kg_run_id": run_id,
            "topic": t["topic"], "section_number": t["section_number"], "window_index": t["window_index"],
            "concepts": t["concepts"], "prompt_eval_count": p_tok, "eval_count": o_tok, "done_reason": reason,
            "relations": [dict(r, src_key=key_of[r["src"]], dst_key=key_of[r["dst"]]) for r in rels],
            "rejected": rejected, "elapsed_s": round(dt, 2),
        })
        avg = sum(durations) / len(durations)
        left = (len(tasks) - i) * avg / 60
        print(f"  [{i}/{len(tasks)}] {t['topic']} {t['section_number']}/{t['window_index']} -- "
              f"{len(rels)} kapcsolat ({sum(r['verified'] for r in rels)} igazolt), {dt:.1f}s, "
              f"prompt {p_tok} tok, hátra ~{left:.0f} perc")

    meta = dict(stats, model=args.model, prompt_version=PROMPT_VERSION, kg_run_id=run_id,
                windows_total=len(tasks), started_at=started.isoformat(timespec="seconds"),
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                avg_seconds_per_window=round(sum(durations) / len(durations), 2) if durations else None)
    with open(META_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("\n" + json.dumps(meta, ensure_ascii=False, indent=2))


def load_edges(args):
    # csak az igazolt (szó szerinti evidence) kapcsolatok kerülnek a gráfba; idempotens
    from psycopg2.extras import execute_values, Json
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    run_id, _snapshot = kg_rag.resolve_run(cur, args.run_id)
    cur.execute("SELECT node_key, id, law_id FROM kg_nodes WHERE run_id = %s;", (run_id,))
    id_of = {k: (i, law) for k, i, law in cur.fetchall()}

    rows, skipped = {}, 0
    with open(RAW_FILE, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["prompt_version"] != PROMPT_VERSION or r["model"] != args.model:
                continue
            for rel in r["relations"]:
                if not rel["verified"] and not args.include_unverified:
                    skipped += 1
                    continue
                s, d = id_of.get(rel["src_key"]), id_of.get(rel["dst_key"])
                if not s or not d:
                    skipped += 1
                    continue
                key = (s[0], d[0], rel["type"].upper(), r["section_number"])
                if key not in rows:
                    rows[key] = (run_id, s[0], d[0], rel["type"].upper(), "llm", 1.0, rel["evidence"],
                                 s[1], r["section_number"],
                                 Json({"model": r["model"], "prompt_version": r["prompt_version"],
                                       "verified": rel["verified"]}))
    cur.execute("DELETE FROM kg_edges WHERE run_id = %s AND method = 'llm';", (run_id,))
    execute_values(cur, """
        INSERT INTO kg_edges (run_id, src_node_id, dst_node_id, edge_type, method, weight, evidence,
                              source_law_id, source_section_number, properties) VALUES %s;""",
                   [rows[k] for k in sorted(rows)])
    conn.commit()
    cur.close()
    conn.close()
    print(f"Betöltve: {len(rows)} llm-él a {run_id}. futásba (kihagyva: {skipped}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fogalom-kapcsolatok tipizálása zárt szókinccsel")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--run-id", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="csak az első N ablak (mintapróba)")
    ap.add_argument("--gold", action="store_true", help="csak a gold kérdéssor releváns szakaszai")
    ap.add_argument("--sections", default=None, help='pl. "AFA:188. §,SZJA:62. §"')
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--load", action="store_true", help="a nyers kimenet igazolt éleinek betöltése a kg_edges-be")
    ap.add_argument("--include-unverified", action="store_true")
    args = ap.parse_args()
    load_edges(args) if args.load else run_extraction(args)
