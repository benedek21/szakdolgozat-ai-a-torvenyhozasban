# A tudásgráf LLM-es rétege: fogalmak közti kapcsolatok tipizálása ZÁRT szókinccsel.
# Az entitásokat NEM az LLM találja ki: a kg_build.py determinisztikus fogalmai közül
# kap listát szakaszonként, és csak ezek közti, a szövegből igazolható kapcsolatot adhat
# vissza (Ollama JSON-séma, enum a fogalomnevekre és a kapcsolattípusokra).
#
# Futtatás (egyszerre csak ez fusson az Ollamán):
#   docker compose run --rm embedder python /app/kg_relations.py --gold --limit 20   # mintapróba
#   docker compose run --rm embedder python /app/kg_relations.py                     # teljes futás (resume-olható)
#   docker compose run --rm embedder python /app/kg_relations.py --load              # igazolt élek → kg_edges
#
# kgrel-v2 (HYBRID_KG_IMPLEMENTATION.md 18.): az LLM nem keres kapcsolatot, csak egy meglévő RELATED élt
# címkéz egyetlen elemzési egységen, 9 zárt címkéből. A v1 útja változatlan.
#   ... kg_relations.py --self-test                                                  # DB és LLM nélkül
#   ... kg_relations.py --prompt-version kgrel-v2 --pilot-size 120 --pilot-seed 20261103   # minta, LLM nélkül
#   ... kg_relations.py --prompt-version kgrel-v2 --items-file <pilot> --model qwen3.5:4b --limit 10
#   ... kg_relations.py --prompt-version kgrel-v2 --items-file <pilot> --report
#   ... kg_relations.py --prompt-version kgrel-v2 --load --model M --accept-types EXEMPTS --pilot-id P

import os
import re
import sys
import json
import time
import random
import hashlib
import argparse
import datetime
from collections import Counter, defaultdict

import requests
import psycopg2

sys.path.insert(0, "/app")

import kg_build
import kg_rag
import kg_cooccur as kc
import kg_lexicon as lx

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


# ============================================================= kgrel-v2
# Egy meglévő RELATED él (A, B) címkézése egyetlen elemzési egységen. Az egység a kg_cooccur egységbontása,
# ugyanaz, amelyből az él keletkezett; az evidence maga az egység, ezért szó szerinti. A címke irányt is hordoz.

V2 = "kgrel-v2"
V2_UNITS_PER_EDGE = 3
V2_UNIT_MAX_CHARS = 1200
V2_DEF_CHARS = 200
V2_NUM_CTX = 4096
V2_NUM_PREDICT = 32
V2_NUM_PREDICT_THINK = 2048
V2_PILOT_SEED = 20261103
V2_TYPES = ("SUBTYPE_OF", "EXCLUDES", "EXEMPTS", "REQUIRES")
V2_LABELS = tuple(f"{t}({d})" for t in V2_TYPES for d in ("A,B", "B,A")) + ("NONE",)
V2_SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": list(V2_LABELS)}},
             "required": ["label"]}

_V2_PROMPT = """Magyar adójogi szövegrészben két előre megadott fogalom kapcsolatát kell besorolni.

SZÖVEGRÉSZ ({law} {section}):
{unit}

A = {a}{a_def}
B = {b}{b_def}

CÍMKÉK:
- SUBTYPE_OF(A,B): A a B fajtája vagy esete („A B-nek minősül”). SUBTYPE_OF(B,A): B az A fajtája vagy esete.
- EXCLUDES(A,B): B nem tartozik A alá („nem minősül A-nak B”, „A, kivéve B”). EXCLUDES(B,A): A nem tartozik B alá.
- EXEMPTS(A,B): A mentes B alól, vagy A mentesíti B-t. EXEMPTS(B,A): B mentes A alól, vagy B mentesíti A-t.
- REQUIRES(A,B): A feltétele B („A, feltéve, hogy B”). REQUIRES(B,A): B feltétele A.
- NONE: a négy kapcsolat egyike sem áll fenn ebben a szövegrészben (más összefüggés vagy puszta felsorolás).

Csak azt vedd figyelembe, amit a SZÖVEGRÉSZ kifejezetten kimond. Ne következtess, ne használj külső tudást.

PÉLDÁK (kitalált szövegek):
1. „A falusi szolgáltatás körébe tartozik a tanyasi vendéglátás is.” A = falusi szolgáltatás, B = tanyasi vendéglátás → SUBTYPE_OF(B,A)
2. „Nem minősül jutalomnak a csapatverseny díja.” A = jutalom, B = csapatverseny díja → EXCLUDES(A,B)
3. „A közösségi kertészet mentes a kertfenntartási járulék alól.” A = közösségi kertészet, B = kertfenntartási járulék → EXEMPTS(A,B)
4. „A kerékpáros jóváírás akkor vehető igénybe, ha a munkavállaló munkába járási nyilatkozatot tesz.” A = kerékpáros jóváírás, B = munkába járási nyilatkozat → REQUIRES(A,B)
5. „A borravaló, a szállásdíj és az útiköltség esetében az alap a teljes összeg.” A = borravaló, B = szállásdíj → NONE

{answer}"""

_V2_ANSWER = {False: 'Válasz JSON-ban: {"label": "<címke>"}',
              True: "A válaszod utolsó sora pontosan egy címke legyen a fenti listából, más szöveg nélkül."}


class LabelError(ValueError):
    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind                        # "parse" (nem olvasható) vagy "validation" (nem zárt címke)


def v2_prompt(item, think):
    return _V2_PROMPT.format(law=item["short_name"], section=item["section_number"], unit=item["unit"],
                             a=item["a_label"], b=item["b_label"],
                             a_def=f" (definíció: {item['a_def']})" if item["a_def"] else "",
                             b_def=f" (definíció: {item['b_def']})" if item["b_def"] else "",
                             answer=_V2_ANSWER[bool(think)])


def v2_prompt_sha():
    return hashlib.sha1((_V2_PROMPT + json.dumps(_V2_ANSWER, ensure_ascii=False)).encode("utf-8")).hexdigest()[:12]


def v2_input_hash(unit, a_label, b_label, a_def, b_def):
    return hashlib.sha1("\x1f".join((unit, a_label, b_label, a_def, b_def)).encode("utf-8")).hexdigest()[:16]


def v2_key(kg_run_id, model, think, input_hash):
    return (kg_run_id, V2, model, bool(think), input_hash)


def parse_label(raw, think):
    """Séma mellett {"label": <címke>}; think-kel a válasz utolsó nem üres sora pontosan egy címke."""
    if think:
        lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
        if not lines:
            raise LabelError("parse", "üres válasz")
        if lines[-1] not in V2_LABELS:
            raise LabelError("validation", f"az utolsó sor nem címke: {lines[-1][:80]!r}")
        return lines[-1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LabelError("parse", f"JSON: {e}") from None
    label = data.get("label") if isinstance(data, dict) else None
    if label not in V2_LABELS:
        raise LabelError("validation", f"nem zárt címke: {label!r}")
    return label


def label_edge(label, a_key, b_key):
    """Címke → (típus, forrás, cél), NONE → None."""
    if label == "NONE":
        return None
    typ, args = label.split("(")
    return (typ, a_key, b_key) if args == "A,B)" else (typ, b_key, a_key)


# ------------------------------------------------------------- jelöltek: (él, egység) elemek

def v2_items(sections, matchers, related, info, units_per_edge=V2_UNITS_PER_EDGE, max_chars=V2_UNIT_MAX_CHARS):
    """RELATED élek → (él, egység) elemek, élenként legfeljebb units_per_edge (None: mind), szövegsorrendben.

    Az egységbontás és a fogalom-illesztés a kg_cooccur.extract-é (kc.units, kc.unit_concepts, ugyanaz a
    rendezés). related: {(src, dst): pmi}, src < dst; info: {kulcs: (címke, definíció vagy "")}.
    Vissza: (elemek, {(src, dst): az élt hordozó egységek száma}); az utóbbinak az él count-jával kell egyeznie.
    """
    occ = defaultdict(list)
    for s in kc._ordered(sections):
        for u in kc.units(s.get("content")):
            found = kc.unit_concepts(u["text"], matchers[s["topic"]])
            keys = [k for k in found if lx.key_topic(k) == s["topic"]]
            for i, x in enumerate(keys):
                for y in keys[i + 1:]:
                    if (x, y) in related:
                        occ[(x, y)].append((s, u, found[x], found[y]))
    items = []
    for (x, y) in sorted(occ):
        for k, (s, u, sx, sy) in enumerate(occ[(x, y)][:units_per_edge]):
            (a, sa), (b, sb) = sorted([(x, sx), (y, sy)], key=lambda t: (t[1][0], t[0]))
            text = u["text"]
            unit = text if len(text) <= max_chars else kc.evidence_text(text, sa, sb, max_chars)
            (a_label, a_def), (b_label, b_def) = info[a], info[b]
            items.append({
                "item_id": hashlib.sha1(f"{x}\x1f{y}\x1f{k}".encode("utf-8")).hexdigest()[:10],
                "src_key": x, "dst_key": y, "a_key": a, "b_key": b, "a_label": a_label, "b_label": b_label,
                "a_def": a_def, "b_def": b_def, "topic": s["topic"], "short_name": s.get("short_name", s["topic"]),
                "law_id": s.get("law_id"), "section_number": s["section_number"], "path": u["path"],
                "unit_index": k, "unit_chars": len(text), "unit": unit, "pmi": related[(x, y)],
                "input_hash": v2_input_hash(unit, a_label, b_label, a_def, b_def),
            })
    return items, {p: len(v) for p, v in occ.items()}


def v2_candidates(cur, run_id, snapshot, units_per_edge=V2_UNITS_PER_EDGE):
    """A futás (él, egység) elemei a DB-ből; az egységszámnak élenként a tárolt count-tal kell egyeznie."""
    idx = kg_rag.load_index(cur, run_id, snapshot)
    edges = {(e["src"], e["dst"]): e for es in idx.out.values() for e in es if e["type"] == "RELATED"}
    sections = kg_build.load_sections_db(cur, snapshot)
    matchers = {t: kc.matcher_for(idx.nodes, t) for t in sorted({s["topic"] for s in sections})}
    info = {}
    for k, n in idx.nodes.items():
        if n["type"] == "concept":
            p = n["props"]
            d = (p.get("definition") or "")[:V2_DEF_CHARS] if p.get("definition_rank", 9) <= 1 else ""
            info[k] = (n["label"], d)
    items, counts = v2_items(sections, matchers, {p: e["props"].get("pmi") for p, e in edges.items()}, info,
                             units_per_edge)
    bad = {p: (counts.get(p, 0), e["props"].get("count")) for p, e in edges.items()
           if counts.get(p, 0) != e["props"].get("count")}
    if bad:
        for p, (got, want) in sorted(bad.items())[:10]:
            print(f"  eltérés: {p}: {got} egység, a futásban count = {want}")
        raise SystemExit(f"Hiba: {len(bad)}/{len(edges)} RELATED él egységei nem állnak elő újra; "
                         "a kgrel-v2 nem ugyanazokat az egységeket látná, mint a kg_cooccur.")
    return items, len(edges), len(sections)


# ------------------------------------------------------------- pilotminta

def tertile(v, cuts):
    return 0 if v <= cuts[0] else 1 if v <= cuts[1] else 2


def stratified_sample(items, n, seed):
    """Rétegzett minta: törvény × PMI-harmad (élek szerint) × egységhossz-harmad (elemek szerint).
    Arányos elosztás legnagyobb maradékkal; a bemenet sorrendjétől független."""
    items = sorted(items, key=lambda it: it["item_id"])
    pmis = {(it["src_key"], it["dst_key"]): it["pmi"] for it in items}.values()
    pcut = (kc.percentile(list(pmis), 100 / 3), kc.percentile(list(pmis), 200 / 3))
    lens = [it["unit_chars"] for it in items]
    lcut = (kc.percentile(lens, 100 / 3), kc.percentile(lens, 200 / 3))
    groups = defaultdict(list)
    for it in items:
        groups[(it["topic"], tertile(it["pmi"], pcut), tertile(it["unit_chars"], lcut))].append(it)
    n = min(n, len(items))
    exact = {g: n * len(v) / len(items) for g, v in groups.items()}
    quota = {g: int(x) for g, x in exact.items()}
    for g in sorted(exact, key=lambda g: (-(exact[g] - quota[g]), g))[:n - sum(quota.values())]:
        quota[g] += 1
    rng = random.Random(seed)
    chosen = []
    for g in sorted(groups):
        for it in rng.sample(groups[g], quota[g]):
            chosen.append(dict(it, stratum=list(g)))
    strata = {"pmi_cuts": pcut, "len_cuts": lcut,
              "groups": {"/".join(map(str, g)): [len(groups[g]), quota[g]] for g in sorted(groups)}}
    return sorted(chosen, key=lambda it: it["item_id"]), strata


def control_items(items, verified):
    """Pozitív kontroll: a patterns_verified.tsv élei, ha a pár RELATED él, és az egység tartalmazza az
    ellenőrzött idézetet. Az elvárt címke ismert; a pilotban csak tájékoztató."""
    out = []
    for (typ, src, dst, evidence), vby in sorted(verified.items()):
        for it in items:
            if {it["a_key"], it["b_key"]} == {src, dst} and _norm(evidence) in _norm(it["unit"]):
                expected = f"{typ}(A,B)" if src == it["a_key"] else f"{typ}(B,A)"
                out.append(dict(it, control={"expected": expected, "verified_by": vby}))
    return out


def v2_dir(run_id):
    return os.path.join(OUT_DIR, f"run_{run_id}", V2)


def config_dir(run_id, model, think):
    # a ":" Windows-gazdán nem lehet fájlnévben (a kg_out bind mount)
    return os.path.join(v2_dir(run_id), re.sub(r"[^A-Za-z0-9._-]", "_", model) + ("_think" if think else ""))


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:         # "x": egyszer generált minta, nem írjuk felül
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def file_sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()[:12]


def make_pilot(cur, run_id, snapshot, args):
    path = args.items_file or os.path.join(v2_dir(run_id), "pilot_items.jsonl")
    if os.path.exists(path):
        raise SystemExit(f"Hiba: {path} már létezik; a pilotmintát egyszer generáljuk (bővítés: új seed, új fájl).")
    every, n_edges, n_sections = v2_candidates(cur, run_id, snapshot, units_per_edge=None)
    items = [it for it in every if it["unit_index"] < V2_UNITS_PER_EDGE]
    sample, strata = stratified_sample(items, args.pilot_size, args.pilot_seed)
    # a kontroll egysége a 3-as kereten túl is lehet
    controls = {c["item_id"]: c for c in control_items(every, kg_build.load_verified())}
    in_sample = {it["item_id"] for it in sample}
    rows = [dict(it, kg_run_id=run_id, sample=True, control=controls.get(it["item_id"], {}).get("control"))
            for it in sample]
    rows += [dict(c, kg_run_id=run_id, sample=False) for i, c in controls.items() if i not in in_sample]
    write_jsonl(path, rows)
    meta = {"prompt_version": V2, "kg_run_id": run_id, "snapshot": str(snapshot), "pilot_size": args.pilot_size,
            "pilot_seed": args.pilot_seed, "related_edges": n_edges, "sections": n_sections,
            "candidates": len(items), "sample": len(sample), "controls": len(controls),
            "controls_in_sample": len(set(controls) & in_sample),
            "units_per_edge": V2_UNITS_PER_EDGE, "unit_max_chars": V2_UNIT_MAX_CHARS,
            "cut_units": sum(1 for it in items if it["unit_chars"] > V2_UNIT_MAX_CHARS),
            "strata": strata, "file": os.path.basename(path), "file_sha1": file_sha(path),
            "created_at": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.splitext(path)[0] + "_meta.json", "x", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


# ------------------------------------------------------------- futtatás

def model_capabilities(model):
    r = requests.post(f"{OLLAMA_HOST}/api/show", json={"model": model}, timeout=60)
    r.raise_for_status()
    return r.json().get("capabilities") or []


def call_v2(prompt, model, think, think_param):
    body = {"model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": 0.0, "seed": SEED, "top_k": 1, "top_p": 1.0, "num_ctx": V2_NUM_CTX,
                        "num_predict": V2_NUM_PREDICT_THINK if think else V2_NUM_PREDICT}}
    if not think:
        body["format"] = V2_SCHEMA            # think mellett egyes Ollama-verziókban nem gondolkodik (18.2)
    if think_param:
        body["think"] = bool(think)
    r = requests.post(f"{OLLAMA_HOST}/api/generate", json=body, timeout=600)
    r.raise_for_status()
    return r.json()


def unload(model):
    try:
        requests.post(f"{OLLAMA_HOST}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    except requests.RequestException as e:
        print(f"Figyelem: a modell kiürítése nem sikerült: {e}")


def run_v2(args):
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    run_id, snapshot = kg_rag.resolve_run(cur, args.run_id)
    if args.pilot_size:
        make_pilot(cur, run_id, snapshot, args)
        return
    if args.items_file:
        items = read_jsonl(args.items_file)
        if {it["kg_run_id"] for it in items} != {run_id}:
            raise SystemExit(f"Hiba: az elemfájl nem a {run_id}. futásé.")
    else:
        items, _n_edges, _n_sections = v2_candidates(cur, run_id, snapshot)
    cur.close()
    conn.close()
    if args.limit:
        items = items[:args.limit]

    caps = model_capabilities(args.model)
    think_param = "thinking" in caps
    if args.think and not think_param:
        raise SystemExit(f"Hiba: a {args.model} nem gondolkodó modell (capabilities: {caps}).")
    out = config_dir(run_id, args.model, args.think)
    raw_path, fail_path = os.path.join(out, "raw.jsonl"), os.path.join(out, "failures.jsonl")
    os.makedirs(out, exist_ok=True)
    done = set() if args.no_resume or not os.path.exists(raw_path) else \
        {v2_key(r["kg_run_id"], r["model"], r["think"], r["input_hash"]) for r in read_jsonl(raw_path)}
    version = requests.get(f"{OLLAMA_HOST}/api/version", timeout=30).json().get("version")
    print(f"KG-futás: {run_id} | elem: {len(items)} | modell: {args.model} | think: {args.think} | "
          f"Ollama {version} | prompt: {V2} ({v2_prompt_sha()})")

    started = datetime.datetime.now()
    durations, labels = [], Counter()
    stats = {"ok": 0, "skipped": 0, "truncated": 0, "http": 0, "timeout": 0, "parse": 0, "validation": 0}
    for i, it in enumerate(items, 1):
        if v2_key(run_id, args.model, args.think, it["input_hash"]) in done:
            stats["skipped"] += 1
            continue
        base = {"kg_run_id": run_id, "prompt_version": V2, "model": args.model, "think": bool(args.think),
                "input_hash": it["input_hash"], "item_id": it["item_id"]}
        t0, resp = time.time(), {}
        try:
            resp = call_v2(v2_prompt(it, args.think), args.model, args.think, think_param)
            if resp.get("done_reason") == "length":
                stats["truncated"] += 1
            label = parse_label(resp.get("response", ""), args.think)
        except (requests.RequestException, LabelError) as e:
            kind = e.kind if isinstance(e, LabelError) else "timeout" if isinstance(e, requests.Timeout) else "http"
            stats[kind] += 1
            append_jsonl(fail_path, dict(base, kind=kind, error=f"{type(e).__name__}: {e}",
                                         done_reason=resp.get("done_reason"), raw=(resp.get("response") or "")[:2000],
                                         thinking=(resp.get("thinking") or "")[:4000]))
            print(f"  [{i}/{len(items)}] {it['item_id']} -- HIBA ({kind}): {e}")
            continue
        dt = time.time() - t0
        durations.append(dt)
        stats["ok"] += 1
        labels[label] += 1
        edge = label_edge(label, it["a_key"], it["b_key"])
        append_jsonl(raw_path, dict(
            base, label=label, edge=list(edge) if edge else None, src_key=it["src_key"], dst_key=it["dst_key"],
            a_key=it["a_key"], b_key=it["b_key"], topic=it["topic"], law_id=it.get("law_id"),
            section_number=it["section_number"], path=it["path"], unit_index=it["unit_index"], unit=it["unit"],
            response=resp.get("response"), thinking=resp.get("thinking"), done_reason=resp.get("done_reason"),
            prompt_eval_count=resp.get("prompt_eval_count"), eval_count=resp.get("eval_count"),
            elapsed_s=round(dt, 2)))
        left = (len(items) - i) * sum(durations) / len(durations) / 60
        print(f"  [{i}/{len(items)}] {it['topic']} {it['section_number']} {it['a_label']} | {it['b_label']} "
              f"-> {label}, {dt:.1f}s, hátra ~{left:.0f} perc")
    unload(args.model)

    meta = dict(stats, labels=dict(sorted(labels.items())), model=args.model, think=bool(args.think),
                think_param_sent=think_param, capabilities=caps, ollama_version=version, prompt_version=V2,
                prompt_sha=v2_prompt_sha(), kg_run_id=run_id, items=len(items),
                items_file=os.path.basename(args.items_file) if args.items_file else None,
                items_file_sha1=file_sha(args.items_file) if args.items_file else None, limit=args.limit,
                options={"temperature": 0.0, "seed": SEED, "top_k": 1, "top_p": 1.0, "num_ctx": V2_NUM_CTX,
                         "num_predict": V2_NUM_PREDICT_THINK if args.think else V2_NUM_PREDICT,
                         "format": None if args.think else "V2_SCHEMA"},
                started_at=started.isoformat(timespec="seconds"),
                finished_at=datetime.datetime.now().isoformat(timespec="seconds"),
                avg_seconds_per_item=round(sum(durations) / len(durations), 2) if durations else None)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("\n" + json.dumps(meta, ensure_ascii=False, indent=2))


# ------------------------------------------------------------- pilotjelentés (18.4)

def cohen_kappa(x, y):
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in cx) / (n * n)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 3)


def report_v2(args):
    items = read_jsonl(args.items_file)
    run_id = items[0]["kg_run_id"]
    sample = {it["input_hash"] for it in items if it["sample"]}
    control = {it["input_hash"]: it["control"]["expected"] for it in items if it.get("control")}
    configs = {}
    for name in sorted(os.listdir(v2_dir(run_id))):
        raw_path = os.path.join(v2_dir(run_id), name, "raw.jsonl")
        if not os.path.exists(raw_path):
            continue
        recs = {r["input_hash"]: r for r in read_jsonl(raw_path) if r["input_hash"] in sample or r["input_hash"] in control}
        fail_path = os.path.join(v2_dir(run_id), name, "failures.jsonl")
        fails = [f for f in read_jsonl(fail_path) if f["input_hash"] not in recs] if os.path.exists(fail_path) else []
        fails = {f["input_hash"]: f for f in fails}             # resume után a legutóbbi hiba számít
        sample_recs = [r for h, r in recs.items() if h in sample]
        labels = Counter(r["label"] for r in sample_recs)
        attempted = len(sample_recs) + sum(1 for h in fails if h in sample)
        configs[name] = {
            "attempted": attempted, "ok": len(sample_recs),
            "parse_success": round(len(sample_recs) / attempted, 3) if attempted else None,
            "failures": dict(Counter(f["kind"] for h, f in fails.items() if h in sample)),
            "none_rate": round(labels["NONE"] / len(sample_recs), 3) if sample_recs else None,
            "labels": dict(sorted(labels.items())),
            "truncated": sum(1 for r in sample_recs if r.get("done_reason") == "length"),
            "s_per_item": round(sum(r["elapsed_s"] for r in sample_recs) / len(sample_recs), 2) if sample_recs else None,
            "control_hits": f"{sum(1 for h, e in control.items() if recs.get(h, {}).get('label') == e)}/{len(control)}",
            "_labels": {r["input_hash"]: r["label"] for r in sample_recs},
        }
    kappa = {}
    names = sorted(configs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(set(configs[a]["_labels"]) & set(configs[b]["_labels"]))
            kappa[f"{a} vs {b}"] = {"n": len(common), "kappa": cohen_kappa(
                [configs[a]["_labels"][h] for h in common], [configs[b]["_labels"][h] for h in common])}
    for c in configs.values():
        del c["_labels"]
    rep = {"prompt_version": V2, "kg_run_id": run_id, "items_file": os.path.basename(args.items_file),
           "items_file_sha1": file_sha(args.items_file), "sample": len(sample), "controls": len(control),
           "configs": configs, "kappa": kappa}
    with open(os.path.join(v2_dir(run_id), "pilot_report.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


# ------------------------------------------------------------- aggregálás és betöltés (18.6)

def aggregate_v2(records, accepted, pilot_id):
    """(forrás, cél, típus) élenként az összes egység, amelyen a modell ezt a címkét adta; csak elfogadott
    típus. A forrásszakasz és az evidence az első (szövegsorrendben) ilyen egységé. Ha egy párra több
    típus/irány jön, mind bekerül, és a második visszatérési érték listázza."""
    def order(r):
        return (r["topic"], lx.section_sort_key(r["section_number"]), r["section_number"], r["unit_index"])

    total = Counter((r["src_key"], r["dst_key"]) for r in records)
    by_edge = defaultdict(list)
    for r in sorted(records, key=order):
        if r["edge"] and r["edge"][0] in accepted:
            by_edge[tuple(r["edge"])].append(r)
    edges = []
    for (typ, src, dst), rs in sorted(by_edge.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        first = rs[0]
        pair = (first["src_key"], first["dst_key"])
        edges.append({"type": typ, "src": src, "dst": dst, "section_number": first["section_number"],
                      "law_id": first.get("law_id"), "evidence": first["unit"], "properties": {
                          "model": first["model"], "prompt_version": V2, "think": first["think"],
                          "kg_run_id": first["kg_run_id"], "input_hashes": [r["input_hash"] for r in rs],
                          "units_labeled": len(rs), "units_total": total[pair], "type_accepted_in": pilot_id}})
    per_pair = defaultdict(set)
    for e in edges:
        per_pair[tuple(sorted((e["src"], e["dst"])))].add((e["type"], e["src"], e["dst"]))
    conflicts = {p: sorted(v) for p, v in sorted(per_pair.items()) if len(v) > 1}
    return edges, conflicts


def load_v2(args):
    from psycopg2.extras import execute_values, Json
    accepted = {t.strip() for t in (args.accept_types or "").split(",") if t.strip()}
    if not accepted or not accepted <= set(V2_TYPES) or not args.pilot_id:
        raise SystemExit(f"Hiba: --accept-types (a {V2_TYPES} részhalmaza, a piloton elfogadottak) és --pilot-id kell.")
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    run_id, _snapshot = kg_rag.resolve_run(cur, args.run_id)
    raw_path = os.path.join(config_dir(run_id, args.model, args.think), "raw.jsonl")
    records = [r for r in read_jsonl(raw_path) if r["kg_run_id"] == run_id]
    edges, conflicts = aggregate_v2(records, accepted, args.pilot_id)
    cur.execute("SELECT node_key, id FROM kg_nodes WHERE run_id = %s;", (run_id,))
    id_of = dict(cur.fetchall())
    rows = [(run_id, id_of[e["src"]], id_of[e["dst"]], e["type"], "llm", 1.0, e["evidence"], e["law_id"],
             e["section_number"], Json(e["properties"])) for e in edges]
    cur.execute("DELETE FROM kg_edges WHERE run_id = %s AND method = 'llm';", (run_id,))
    execute_values(cur, """
        INSERT INTO kg_edges (run_id, src_node_id, dst_node_id, edge_type, method, weight, evidence,
                              source_law_id, source_section_number, properties) VALUES %s;""", rows)
    conn.commit()
    cur.close()
    conn.close()
    print(f"Betöltve: {len(rows)} llm-él a {run_id}. futásba ({len(records)} címkézett egység, "
          f"típusok: {sorted(accepted)}). Ellentmondó párok: {len(conflicts)}")
    for p, v in conflicts.items():
        print(f"  {p}: {v}")


# ------------------------------------------------------------- önteszt (DB és LLM nélkül)

def _self_test():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'OK ' if cond else 'HIBA'} {name}")
        ok &= bool(cond)

    # címke-parse
    check("séma: érvényes címke", parse_label('{"label": "EXEMPTS(B,A)"}', False) == "EXEMPTS(B,A)")
    for raw, kind in (('{"label": "APPLIES_TO(A,B)"}', "validation"), ('{"label": "NONE"', "parse"),
                      ("[]", "validation")):
        try:
            parse_label(raw, False)
            check(f"séma: {raw!r} elutasítva", False)
        except LabelError as e:
            check(f"séma: {raw!r} → {kind}", e.kind == kind)
    check("think: az utolsó nem üres sor a címke",
          parse_label("Az A mentes a B alól.\n\nEXEMPTS(A,B)\n", True) == "EXEMPTS(A,B)")
    for raw in ("EXEMPTS(A,B)\nmert a szöveg így mondja", "**EXEMPTS(A,B)**", "Válasz: NONE", ""):
        try:
            parse_label(raw, True)
            check(f"think: {raw!r} elutasítva", False)
        except LabelError:
            check(f"think: {raw!r} elutasítva", True)
    check("címke: 9 érték", len(V2_LABELS) == 9 and V2_SCHEMA["properties"]["label"]["enum"] == list(V2_LABELS))
    check("címke → irányos él", label_edge("SUBTYPE_OF(A,B)", "a", "b") == ("SUBTYPE_OF", "a", "b")
          and label_edge("REQUIRES(B,A)", "a", "b") == ("REQUIRES", "b", "a") and label_edge("NONE", "a", "b") is None)

    # egység-újrahasznosítás: ugyanazok az egységek, mint a kg_cooccur.extract-ben
    vocab = [("concept:T:aa", "adóalany"), ("concept:T:ing", "ingatlan"), ("concept:T:ber", "bérbeadás"),
             ("concept:T:szla", "számla"), ("concept:T:aam", "alanyi adómentesség"), ("concept:T:am", "adómentesség")]
    mt = lx.ConceptMatcher(vocab)
    long_mid = " nagyon hosszú közbeékelt szöveg" * 50
    secs = [
        {"topic": "T", "section_number": "10. §", "short_name": "T tv.", "law_id": 1,
         "content": "Az ingatlan bérbeadása mentes. Mentes az adó alól: a) az ingatlan bérbeadása; b) a számla."},
        {"topic": "T", "section_number": "2. §", "short_name": "T tv.", "law_id": 1,
         "content": "Az adóalany ingatlan bérbeadását végzi. Az adóalany ingatlan bérbeadásáról számlát ad. "
                    "A bérbeadás" + long_mid + " után az ingatlan."},
        {"topic": "T", "section_number": "3. §", "short_name": "T tv.", "law_id": 1,
         "content": "Az alanyi adómentesség választása esetén az adóalany nem ad számlát."},
    ]
    edges, _rep = kc.extract(secs, {"T": mt}, {k: 1 for k, _ in vocab}, {"T": 100})
    related = {(e["src"], e["dst"]): e["pmi"] for e in edges}
    info = {k: (lbl, "def " + lbl if k == "concept:T:ing" else "") for k, lbl in vocab}
    items, counts = v2_items(secs, {"T": mt}, related, info)
    check("egységszám élenként = a kg_cooccur count-ja", related and all(counts[(e["src"], e["dst"])] == e["count"]
                                                                          for e in edges))
    ber_ing = [it for it in items if (it["src_key"], it["dst_key"]) == ("concept:T:ber", "concept:T:ing")]
    check("élenként legfeljebb 3 egység, szövegsorrendben",
          counts[("concept:T:ber", "concept:T:ing")] == 5 and len(ber_ing) == 3
          and [it["section_number"] for it in ber_ing] == ["2. §", "2. §", "2. §"]
          and [it["unit_index"] for it in ber_ing] == [0, 1, 2])
    check("A = a szövegben előbb előforduló fogalom",
          ber_ing[0]["a_key"] == "concept:T:ing" and ber_ing[2]["a_key"] == "concept:T:ber")
    cut = ber_ing[2]
    check("hosszú egység a két fogalom köré vágva (≤ 1200 karakter)",
          cut["unit_chars"] > V2_UNIT_MAX_CHARS and len(cut["unit"]) <= V2_UNIT_MAX_CHARS
          and "bérbeadás" in cut["unit"].lower() and "ingatlan" in cut["unit"].lower())
    check("definíció csak a megadott fogalomnál, az A/B-hez igazítva",
          cut["a_def"] == "" and cut["b_def"] == "def ingatlan" and ber_ing[0]["a_def"] == "def ingatlan")
    check("elemazonosító egyedi", len({it["item_id"] for it in items}) == len(items))

    # kulcs
    h1 = v2_input_hash("egység", "A", "B", "", "")
    check("input_hash: a definíció is része", h1 != v2_input_hash("egység", "A", "B", "d", "")
          and h1 == v2_input_hash("egység", "A", "B", "", ""))
    check("resume-kulcs: futás és think is része",
          len({v2_key(2, "m", False, h1), v2_key(3, "m", False, h1), v2_key(2, "m", True, h1)}) == 3)
    check("prompt: think nélkül JSON-kérés, think-kel utolsó soros címke",
          '{"label"' in v2_prompt(ber_ing[0], False) and "utolsó sora" in v2_prompt(ber_ing[0], True)
          and "(definíció: def ingatlan)" in v2_prompt(ber_ing[0], False))

    # rétegzett minta
    pool = [{"item_id": f"{i:04d}", "src_key": f"s{i // 3}", "dst_key": f"d{i // 3}", "topic": "AFA" if i % 4 else "SZJA",
             "pmi": (i // 3) * 0.01, "unit_chars": 50 + (i * 37) % 900} for i in range(300)]
    s1, st1 = stratified_sample(pool, 120, V2_PILOT_SEED)
    s2, _ = stratified_sample(list(reversed(pool)), 120, V2_PILOT_SEED)
    s3, _ = stratified_sample(pool, 120, V2_PILOT_SEED + 1)
    check("minta: pontosan n elem, ismétlés nélkül", len(s1) == 120 and len({x["item_id"] for x in s1}) == 120)
    check("minta: a bemenet sorrendjétől független, a seedtől függ",
          [x["item_id"] for x in s1] == [x["item_id"] for x in s2] and s1 != s3)
    check("minta: rétegenként arányos (±1)",
          all(abs(q - 120 * n / 300) < 1 for n, q in st1["groups"].values()))
    check("minta: n > készlet → mind", len(stratified_sample(pool[:30], 120, 1)[0]) == 30)

    # pozitív kontroll
    every, _ = v2_items(secs, {"T": mt}, related, info, units_per_edge=None)
    ctl = control_items(every, {("EXEMPTS", "concept:T:ber", "concept:T:ing", "ingatlan bérbeadása mentes"): "v1#1"})
    check("kontroll: a kereten túli egység is, irány az A/B-hez igazítva",
          len(every) > len(items) and len(ctl) == 1 and ctl[0]["unit_index"] == 3
          and ctl[0]["control"]["expected"] == "EXEMPTS(B,A)")

    # aggregálás
    def rec(h, label, a, b, sec, k, src="x", dst="y"):
        return {"input_hash": h, "label": label, "edge": list(label_edge(label, a, b) or []) or None,
                "src_key": src, "dst_key": dst, "a_key": a, "b_key": b, "topic": "T", "section_number": sec,
                "unit_index": k, "unit": f"egység {h}", "model": "m", "think": False, "kg_run_id": 2, "law_id": 1}
    recs = [rec("h3", "EXEMPTS(A,B)", "x", "y", "10. §", 0), rec("h1", "EXEMPTS(A,B)", "x", "y", "2. §", 0),
            rec("h2", "NONE", "x", "y", "2. §", 1), rec("h4", "SUBTYPE_OF(B,A)", "x", "y", "11. §", 0),
            rec("h5", "REQUIRES(A,B)", "p", "q", "3. §", 0, "p", "q")]
    ag, conf = aggregate_v2(recs, {"EXEMPTS", "SUBTYPE_OF"}, "pilot-1")
    ex = [e for e in ag if e["type"] == "EXEMPTS"]
    check("aggregálás: egységek összevonva, első egység szakasza és idézete",
          len(ex) == 1 and ex[0]["properties"]["units_labeled"] == 2 and ex[0]["properties"]["units_total"] == 4
          and ex[0]["section_number"] == "2. §" and ex[0]["evidence"] == "egység h1"
          and ex[0]["properties"]["input_hashes"] == ["h1", "h3"])
    check("aggregálás: el nem fogadott típus és NONE kimarad", {e["type"] for e in ag} == {"EXEMPTS", "SUBTYPE_OF"})
    check("aggregálás: ellentmondó típusok mind bent, jelezve",
          list(conf) == [("x", "y")] and len(conf[("x", "y")]) == 2
          and any(e["type"] == "SUBTYPE_OF" and (e["src"], e["dst"]) == ("y", "x") for e in ag))
    check("aggregálás: a bemenet sorrendjétől független",
          aggregate_v2(list(reversed(recs)), {"EXEMPTS", "SUBTYPE_OF"}, "pilot-1") == (ag, conf))

    check("Cohen-kappa", cohen_kappa(list("aabb"), list("aabb")) == 1.0
          and cohen_kappa(list("abab"), list("aabb")) == 0.0 and cohen_kappa([], []) is None)
    check("kimeneti könyvtár: a modellnév fájlnévbiztos",
          config_dir(2, "qwen3.5:4b", True).endswith(os.path.join("run_2", V2, "qwen3.5_4b_think")))

    print("kg_relations (kgrel-v2) önteszt:", "OK" if ok else "HIBA")
    return ok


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
    ap.add_argument("--prompt-version", choices=[PROMPT_VERSION, V2], default=PROMPT_VERSION)
    ap.add_argument("--think", action="store_true", help="kgrel-v2: gondolkodó mód (séma nélkül, utolsó soros címke)")
    ap.add_argument("--pilot-size", type=int, default=None, help="kgrel-v2: rétegzett pilotminta, LLM nélkül")
    ap.add_argument("--pilot-seed", type=int, default=V2_PILOT_SEED)
    ap.add_argument("--items-file", default=None, help="kgrel-v2: elemfájl (pilot); minden modell ugyanezen fut")
    ap.add_argument("--report", action="store_true", help="kgrel-v2: modellenkénti pilotjelentés az elemfájlra")
    ap.add_argument("--accept-types", default=None, help="kgrel-v2 --load: a piloton elfogadott típusok")
    ap.add_argument("--pilot-id", default=None, help="kgrel-v2 --load: az elfogadó pilot azonosítója")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(0 if _self_test() else 1)
    if args.prompt_version == V2:
        report_v2(args) if args.report else load_v2(args) if args.load else run_v2(args)
    else:
        load_edges(args) if args.load else run_extraction(args)
