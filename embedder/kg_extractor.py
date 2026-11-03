# Futtatas:
#   docker compose run --rm embedder python /app/kg_extractor.py --limit 5
#   docker compose run --rm embedder python /app/kg_extractor.py

import os
import sys
import json
import time
import argparse
import datetime

import requests
import psycopg2

sys.path.insert(0, "/app")

DB_URL = os.getenv("DATABASE_URL")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")

EXTRACTION_MODEL = "gemma3:4b"
PROMPT_VERSION = "kg-v2"
WINDOW_CHARS = 6000          # a leghosszabb szakasz 51163 kar, nem fer egy num_ctx-be
SEED = 42
TEMPERATURE = 0.0
NUM_CTX = 8192
NUM_PREDICT = 1024

OUT_DIR = "/app/kg_out"
RAW_FILE = os.path.join(OUT_DIR, "extraction_raw.jsonl")
FAIL_FILE = os.path.join(OUT_DIR, "extraction_failures.jsonl")
META_FILE = os.path.join(OUT_DIR, "extraction_meta.json")

ENTITY_TYPES = ("concept", "actor", "institution", "tax", "procedure", "document")
RELATION_TYPES = ("defines", "applies_to", "requires", "exempts", "excludes",
                  "part_of", "rate_of", "obligation_of", "related_to")

MAX_ENTITIES = 12
MAX_RELATIONS = 12
MAX_EVIDENCE_CHARS = 120

_PROMPT = """Magyar adójogi szakasz szövegéből fogalmi tudásgráfot építünk.

SZAKASZ: {law} {section}
SZÖVEG:
{text}

Add vissza JSON-ban a szövegben szereplő adójogi fogalmakat és a köztük lévő kapcsolatokat.

entities: a szövegben szereplő adójogi fogalmak. Minden elemhez:
  name - a fogalom megnevezése PONTOSAN ÚGY, AHOGY A SZÖVEGBEN SZEREPEL, teljes magyar
         helyesírással és ékezetekkel (például: "általános forgalmi adó", "adóalany",
         "gazdasági tevékenység"). Ne alakítsd át, ne rövidítsd, ne hagyd el az ékezeteket,
         ne alakítsd alanyesetre.
  type - pontosan egy: concept (jogi fogalom), actor (szereplő), institution (intézmény),
         tax (adónem), procedure (eljárás), document (okirat)

relations: a szövegből kiolvasható kapcsolatok. Minden elemhez:
  src      - a kiinduló fogalom, szó szerint az entities egyik name-je
  dst      - a cél fogalom, szó szerint az entities egyik name-je
  type     - pontosan egy: defines (az első meghatározza a másodikat),
             applies_to (az első a másodikra vonatkozik), requires (az első feltétele a második),
             exempts (az első mentesíti a másodikat), excludes (az első kizárja a másodikat),
             part_of (az első része a másodiknak), rate_of (az első a második mértéke),
             obligation_of (az első a második kötelezettsége), related_to (egyéb kapcsolat)
  evidence - a szöveg legfeljebb {max_evidence} karakteres, szó szerinti részlete, amely a
             kapcsolatot alátámasztja

Szabályok:
- Csak olyan fogalmat vegyél fel, amely a szövegben szó szerint megjelenik. Ne következtess,
  ne hozz be külső tudást, ne találj ki szót.
- Ha egy fogalom nincs a szövegben, hagyd ki. A kevesebb, de pontos elem jobb.
- Legfeljebb {max_entities} entitás és {max_relations} kapcsolat.
- A szakaszszámokat (például "2. §"), a dátumokat és a törvénycímeket ne vedd fel entitásnak.
- Csak a JSON-t add vissza, magyarázat nélkül.

{{"entities": [{{"name": "...", "type": "..."}}], "relations": [{{"src": "...", "dst": "...", "type": "...", "evidence": "..."}}]}}"""

def load_current_sections():
    # a ma hatalyos szakaszok; a valid_to futasidoben LEAD(valid_from)-1
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    cur.execute("""
        WITH version_dates AS (
            SELECT id AS version_id, law_id, valid_from,
                   (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        )
        SELECT lv.law_id, l.short_name, ls.section_number, ls.content
        FROM law_sections ls
        JOIN version_dates vd ON ls.version_id = vd.version_id
        JOIN law_versions lv ON ls.version_id = lv.id
        JOIN laws l ON lv.law_id = l.id
        WHERE lv.processing_status IN ('extracted', 'processed')
          AND lv.valid_from <= CURRENT_DATE
          AND (vd.valid_to IS NULL OR vd.valid_to >= CURRENT_DATE)
        ORDER BY lv.law_id, ls.id;
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def split_windows(text, window_chars=WINDOW_CHARS):
    # bekezdes-, majd szohataron vag, hogy a mondatok ne szakadjanak el
    if len(text) <= window_chars:
        return [text]
    windows, rest = [], text
    while len(rest) > window_chars:
        cut = rest.rfind("\n", 0, window_chars)
        if cut < window_chars // 2:
            cut = rest.rfind(" ", 0, window_chars)
        if cut < window_chars // 2:
            cut = window_chars
        windows.append(rest[:cut].strip())
        rest = rest[cut:].lstrip()
    if rest.strip():
        windows.append(rest.strip())
    return [w for w in windows if w]

def call_llm(prompt):
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": EXTRACTION_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": TEMPERATURE,
                "seed": SEED,
                "top_k": 1,
                "top_p": 1.0,
                "num_ctx": NUM_CTX,
                "num_predict": NUM_PREDICT,
            },
        },
        timeout=600,
    )
    response.raise_for_status()
    data = response.json()
    return (data.get("response", ""),
            data.get("prompt_eval_count"),
            data.get("eval_count"))

def parse_payload(raw_text, window_text):
    # a format=json miatt a valasz mar JSON, de a hibat nem nyeljuk el
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("a valasz nem objektum")

    window_folded = window_text.casefold()
    rejected_not_in_text = 0
    rejected_bad_type = 0

    entities, seen = [], set()
    for item in (data.get("entities") or [])[:MAX_ENTITIES]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        etype = str(item.get("type") or "").strip().lower()
        if not name:
            continue
        if etype not in ENTITY_TYPES:
            rejected_bad_type += 1
            continue
        # determinisztikus hallucinacio-szuro: a nev legyen benne a forrasszovegben
        if name.casefold() not in window_folded:
            rejected_not_in_text += 1
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        entities.append({"name": name, "type": etype})

    names = {e["name"].casefold() for e in entities}
    relations = []
    evidence_unverified = 0
    for item in (data.get("relations") or [])[:MAX_RELATIONS]:
        if not isinstance(item, dict):
            continue
        src = str(item.get("src") or "").strip()
        dst = str(item.get("dst") or "").strip()
        rtype = str(item.get("type") or "").strip().lower()
        if not src or not dst or rtype not in RELATION_TYPES:
            continue
        if src.casefold() == dst.casefold():
            continue
        # csak olyan el, aminek mindket vege atment az entitas-szuron
        if src.casefold() not in names or dst.casefold() not in names:
            continue
        evidence = str(item.get("evidence") or "")[:MAX_EVIDENCE_CHARS]
        if evidence and evidence.casefold() not in window_folded:
            evidence_unverified += 1
        relations.append({"src": src, "dst": dst, "type": rtype, "evidence": evidence})

    if not entities:
        raise ValueError(f"nincs ervenyes entitas "
                         f"(szovegben nem szerepelt: {rejected_not_in_text}, "
                         f"rossz tipus: {rejected_bad_type})")
    stats = {
        "rejected_not_in_text": rejected_not_in_text,
        "rejected_bad_type": rejected_bad_type,
        "evidence_unverified": evidence_unverified,
    }
    return entities, relations, stats

def load_done():
    # resume: a mar kiirt (law_id, section_number, window_index) harmasok
    done = set()
    if not os.path.exists(RAW_FILE):
        return done
    with open(RAW_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((rec["law_id"], rec["section_number"], rec["window_index"]))
    return done

def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

def run(limit=None, resume=True):
    os.makedirs(OUT_DIR, exist_ok=True)
    sections = load_current_sections()
    if limit:
        sections = sections[:limit]

    tasks = []
    for law_id, short_name, section_number, content in sections:
        for index, window in enumerate(split_windows(content)):
            tasks.append((law_id, short_name, section_number, index, window))

    done = load_done() if resume else set()
    print(f"Szakasz: {len(sections)} | ablak: {len(tasks)} | mar kesz: {len(done)}")
    print(f"Modell: {EXTRACTION_MODEL} | prompt: {PROMPT_VERSION} | "
          f"ablak: {WINDOW_CHARS} kar | temperature: {TEMPERATURE} | seed: {SEED}")

    started = datetime.datetime.now()
    ok = failed = skipped = 0
    entity_rows = relation_rows = 0
    rejected_not_in_text = rejected_bad_type = evidence_unverified = 0
    max_prompt_tokens = 0
    durations = []

    for step, (law_id, short_name, section_number, index, window) in enumerate(tasks, start=1):
        marker = (law_id, section_number, index)
        if marker in done:
            skipped += 1
            continue

        prompt = _PROMPT.format(law=short_name, section=section_number, text=window,
                                max_entities=MAX_ENTITIES, max_relations=MAX_RELATIONS,
                                max_evidence=MAX_EVIDENCE_CHARS)
        t0 = time.time()
        try:
            raw_text, prompt_tokens, output_tokens = call_llm(prompt)
            entities, relations, parse_stats = parse_payload(raw_text, window)
        except Exception as exc:
            failed += 1
            append_jsonl(FAIL_FILE, {
                "law_id": law_id, "section_number": section_number,
                "window_index": index, "error": f"{type(exc).__name__}: {exc}",
                "window_chars": len(window),
            })
            print(f"  [{step}/{len(tasks)}] {short_name} {section_number}/{index} -- HIBA: {type(exc).__name__}")
            continue

        elapsed = time.time() - t0
        durations.append(elapsed)
        if prompt_tokens:
            max_prompt_tokens = max(max_prompt_tokens, prompt_tokens)

        append_jsonl(RAW_FILE, {
            "law_id": law_id, "short_name": short_name,
            "section_number": section_number, "window_index": index,
            "window_chars": len(window),
            "prompt_eval_count": prompt_tokens, "eval_count": output_tokens,
            "entities": entities, "relations": relations,
            "parse_stats": parse_stats,
            "elapsed_s": round(elapsed, 2),
        })
        ok += 1
        entity_rows += len(entities)
        relation_rows += len(relations)
        rejected_not_in_text += parse_stats["rejected_not_in_text"]
        rejected_bad_type += parse_stats["rejected_bad_type"]
        evidence_unverified += parse_stats["evidence_unverified"]

        avg = sum(durations) / len(durations)
        remaining = (len(tasks) - skipped - ok - failed) * avg
        print(f"  [{step}/{len(tasks)}] {short_name} {section_number}/{index} -- "
              f"{len(entities)} entitas, {len(relations)} el, {elapsed:.1f}s "
              f"(prompt {prompt_tokens} token, elutasitva {parse_stats['rejected_not_in_text']}, "
              f"hatralevo becsles {remaining / 60:.0f} perc)")

    meta = {
        "extraction_model": EXTRACTION_MODEL,
        "prompt_version": PROMPT_VERSION,
        "window_chars": WINDOW_CHARS,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "num_ctx": NUM_CTX,
        "max_evidence_chars": MAX_EVIDENCE_CHARS,
        "sections_total": len(sections),
        "windows_total": len(tasks),
        "windows_ok": ok,
        "windows_failed": failed,
        "windows_skipped": skipped,
        "raw_entity_rows": entity_rows,
        "raw_relation_rows": relation_rows,
        "rejected_not_in_text": rejected_not_in_text,
        "rejected_bad_type": rejected_bad_type,
        "evidence_unverified": evidence_unverified,
        "max_prompt_eval_count": max_prompt_tokens,
        "avg_seconds_per_window": round(sum(durations) / len(durations), 2) if durations else None,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "raw_artifact": RAW_FILE,
    }
    with open(META_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"Kesz: {ok} ablak | hibas: {failed} | kihagyva (resume): {skipped}")
    print(f"Nyers entitas-elofordulas: {entity_rows} | nyers el: {relation_rows}")
    print(f"Elutasitva -- a szovegben nem szerepelt: {rejected_not_in_text} | "
          f"rossz tipus: {rejected_bad_type}")
    print(f"Nem igazolhato evidence: {evidence_unverified} / {relation_rows}")
    print(f"Leghosszabb prompt: {max_prompt_tokens} token (num_ctx={NUM_CTX})")
    if durations:
        average = sum(durations) / len(durations)
        print(f"Atlag: {average:.1f}s/ablak -> a teljes 676 ablak becsult ideje "
              f"{676 * average / 3600:.1f} ora")
    print(f"Artifact: {RAW_FILE}")
    print(f"Meta: {META_FILE}")
    if failed:
        print(f"Hibanaplo: {FAIL_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entitas-extrakcio a hatalyos szakaszokbol")
    parser.add_argument("--limit", type=int, default=None, help="csak az elso N szakasz (probafutas)")
    parser.add_argument("--no-resume", action="store_true", help="a mar kesz ablakokat is ujra futtatja")
    args = parser.parse_args()
    run(limit=args.limit, resume=not args.no_resume)