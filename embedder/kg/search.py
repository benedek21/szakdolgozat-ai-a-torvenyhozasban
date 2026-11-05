# Tudásgráf-alapú visszakeresés ("kg" keresési mód).
# A rerank seedek mellé a tudásgráfból hoz kontextust:
#   1. fogalom-illesztés a kérdésre: lexikai (tő-alapú) + vektoros (fogalom-embedding);
#   2. jelölt szakaszok: a fogalmak ABOUT / MENTIONS / AMOUNT_OF élei, a seedek CITES élei, és a kérdés
#      fogalmai közti fogalom–fogalom élek szakaszai (COOC, a Microsoft text-unit-rangsorának megfelelője);
#   3. kontextus: szakaszonként a kérdéshez legközelebbi chunk, fogalom-definíciók,
#      számszerű tények és fogalom–fogalom kapcsolatok idézettel, rögzített karakter-kerettel.
# A kapcsolatok rangsora a Microsoft local search _filter_relationships logikája: előbb a hálózaton belüli
# élek (mindkét végpont a kérdés fogalma), utána a kívüliek (links, kombinált fokszám, kulcs).
# A kimenet a meglévő 6 elemű retrieval tuple; a gráfból jövő sor similarity-je None.

import math
import datetime
import threading
from collections import defaultdict

from kg import lexicon as lx
from kg import patterns as kp

KG_MAX_CONCEPTS = 5
KG_CONCEPT_MIN_SIM = 0.83        # vektoros fogalom-illesztés küszöbe
KG_MAX_SECTIONS = 6
KG_MAX_DEFINITIONS = 3
KG_DEF_MAX_CHARS = 700
KG_MAX_FACTS = 4
KG_MAX_RELATIONS = 8
KG_MAX_SECONDARY = 3             # hálózaton kívüli RELATED-szomszédok (PMI szerint), csak definíció-sort hoznak
KG_CHAR_BUDGET = 8000            # a gráf által hozzáadott szöveg plafonja (a hígulás ellen)
KG_AUX_SHARE = 0.30              # definíciók + tények + kapcsolatok max. aránya a KG-kereten belül

W_ABOUT = 3.0
W_MENTION = 1.0
W_AMOUNT = 1.0
W_CITES = 1.5
W_COOC = 1.5                     # a kérdés két fogalmáról együtt szóló szakasz (rögzítve a mérés előtt)

# a fogalom–fogalom élek közös típuskészlete: a mintaalapú típusos réteg (kg.patterns) és az együttes
# előfordulási RELATED (kg.cooccur); a felhasználási pontok erre szűrnek, nem a method-ra
CONCEPT_EDGE_TYPES = kp.RELATION_EDGE_TYPES | {"RELATED"}

# ablációs változatok (evaluate_batch --kg-variant): melyik fogalom–fogalom réteg él a lekérdezésben;
# a DEFINED_USING / SAME_TERM determinisztikus réteg mindegyikben marad
KG_VARIANT_TYPES = {
    "full": CONCEPT_EDGE_TYPES,
    "no_related": CONCEPT_EDGE_TYPES - {"RELATED"},
    "no_typed": frozenset({"RELATED"}),
    "no_concept_edges": frozenset(),
}

def is_concept_edge(e, nodes):
    # a típus mellett a végpontoknak is fogalomnak kell lenniük
    return (e["type"] in CONCEPT_EDGE_TYPES and nodes.get(e["src"], {}).get("type") == "concept"
            and nodes.get(e["dst"], {}).get("type") == "concept")


# ------------------------------------------------------------ memóriaindex

class KGIndex:
    """Egy kg_runs futás teljes gráfja memóriában (run 2: 1 214 csomópont)."""

    def __init__(self, nodes, edges, run_id=None, snapshot_date=None):
        self.run_id, self.snapshot_date = run_id, snapshot_date
        self.nodes = {n["key"]: n for n in nodes}
        self.out = defaultdict(list)
        self.inc = defaultdict(list)
        self.cedges = defaultdict(list)          # fogalom -> fogalom–fogalom élei, iránytól függetlenül
        for e in edges:
            self.out[e["src"]].append(e)
            self.inc[e["dst"]].append(e)
            if is_concept_edge(e, self.nodes):
                self.cedges[e["src"]].append(e)
                self.cedges[e["dst"]].append(e)
        self.sections_per_topic = defaultdict(int)
        for k, n in self.nodes.items():
            if n["type"] == "section":
                self.sections_per_topic[lx.key_topic(k)] += 1
        self.topic_of_name = {n["label"]: lx.key_topic(k) for k, n in self.nodes.items() if n["type"] == "law"}
        self.max_idf = max((n["props"].get("idf", 0) for n in self.nodes.values()
                            if n["type"] == "concept"), default=1.0) or 1.0
        self._matchers = {t: lx.matcher_from_nodes(lx.law_wide_concepts(self.nodes, t), self.nodes)
                          for t in self.sections_per_topic}

    # --- fogalom-illesztés
    def link_lexical(self, query, topic=None):
        topics = [topic] if topic in self._matchers else sorted(self._matchers)
        out = []
        for t in topics:
            for key, _cnt in self._matchers[t].find(query, strict_case=False).items():
                out.append((key, 1.0, "lexical"))
        # a túl általános fogalom ("adó") csak akkor marad, ha címként vagy definícióként hordoz jelet
        out = [x for x in out if not self._too_generic(x[0]) or self._has_anchor(x[0])]
        # a specifikusabb (nagyobb idf) fogalom előre; determinisztikus
        out.sort(key=lambda x: (-self.nodes[x[0]]["props"].get("idf", 0), x[0]))
        return out

    def _has_anchor(self, key):
        p = self.nodes[key]["props"]
        return p.get("definition_rank", 9) <= 1 or any(e["type"] == "ABOUT" for e in self.inc[key])

    def specificity(self, key):
        return self.nodes[key]["props"].get("idf", 0) / self.max_idf

    def _too_generic(self, key):
        return lx.is_hub(self.nodes[key]["props"].get("df", 0), self.sections_per_topic[lx.key_topic(key)])

    # --- fogalom–fogalom élek
    @staticmethod
    def _strength(e):
        return (e.get("props") or {}).get("pmi", e["weight"]) if e["type"] == "RELATED" else e["weight"]

    @classmethod
    def _edge_order(cls, e):
        # a típusos (mintaalapú) él előbb, utána a RELATED PMI szerint; determinisztikus
        return (e["type"] == "RELATED", -cls._strength(e), e["src"], e["dst"], e["type"])

    def concept_links(self, concept_keys, types=CONCEPT_EDGE_TYPES):
        """A kérdés fogalmait érintő fogalom–fogalom élek (MS _filter_relationships).

        Vissza: (hálózaton belüli élek, hálózaton kívüli [(él, külső végpont, links)]). A belső élek
        _edge_order szerint; a külsők a links (a külső végpont hány különböző kérdés-fogalomhoz
        kapcsolódik), a kombinált fokszám (a két végpont fogalom–fogalom fokszáma), végül a kulcs szerint.
        """
        keys = set(concept_keys)
        seen, inside, outside = set(), [], []
        for ck in sorted(keys):
            for e in self.cedges[ck]:
                if id(e) in seen or e["type"] not in types:
                    continue
                seen.add(id(e))
                (inside if e["src"] in keys and e["dst"] in keys else outside).append(e)
        inside.sort(key=self._edge_order)
        ext = lambda e: e["dst"] if e["src"] in keys else e["src"]
        links = defaultdict(set)
        for e in outside:
            links[ext(e)].add(e["src"] if e["src"] in keys else e["dst"])
        deg = lambda k: sum(1 for x in self.cedges[k] if x["type"] in types)
        outside = sorted(((e, ext(e), len(links[ext(e)])) for e in outside),
                         key=lambda x: (-x[2], -(deg(x[0]["src"]) + deg(x[0]["dst"])),
                                        x[0]["src"], x[0]["dst"], x[0]["type"]))
        return inside, outside

    # --- jelöltek
    def expand(self, seed_keys, linked, types=CONCEPT_EDGE_TYPES):
        seeds = set(seed_keys)
        score = defaultdict(float)
        reasons = defaultdict(list)
        scanned = 0

        def add(sec, val, why):
            # az értelmező rendelkezés (SZJA 3. §, ~51 000 kar.) definíció-sorként jön, nem szakaszként
            if sec in seeds or sec not in self.nodes or self.nodes[sec]["props"].get("definition_section"):
                return
            score[sec] += val
            reasons[sec].append(why)

        secondary = set()
        for ck, w, _via in linked:
            label = self.nodes[ck]["label"]
            topic = lx.key_topic(ck)
            spec = self.specificity(ck)
            for e in self.inc[ck]:
                scanned += 1
                if e["type"] == "ABOUT":
                    add(e["src"], W_ABOUT * w * e["weight"], f"ABOUT:{label}")
                elif e["type"] == "MENTIONS" and not self._too_generic(ck):
                    add(e["src"], W_MENTION * w * spec * (1 + math.log(e["weight"])), f"MENTIONS:{label}")
                elif e["type"] == "AMOUNT_OF":
                    add(f"section:{topic}:{e['source_section_number']}", W_AMOUNT * w, f"AMOUNT:{label}")
            for e in self.out[ck]:
                scanned += 1
                if e["type"] == "DEFINED_USING" or (is_concept_edge(e, self.nodes) and e["type"] != "RELATED"
                                                    and e["type"] in types):
                    secondary.add(e["dst"])

        # közös kontextus: a hálózaton belüli fogalom–fogalom él minden szakasza
        weight = {ck: w for ck, w, _via in linked}
        inside, outside = self.concept_links(weight, types)
        for e in inside:
            topic = lx.key_topic(e["src"])
            a, b = self.nodes[e["src"]]["label"], self.nodes[e["dst"]]["label"]
            secs = (e.get("props") or {}).get("sections") or [e["source_section_number"]]
            scanned += 1
            for num in secs:
                add(f"section:{topic}:{num}", W_COOC * weight[e["src"]] * weight[e["dst"]], f"COOC:{a}+{b}")

        # másodlagos fogalmak: előbb a definíciós és típusos szomszédok (ábécérendben, mint eddig), utána a
        # hálózaton kívüli RELATED-szomszédok közül a KG_MAX_SECONDARY legnagyobb PMI-jű
        secondary = sorted(secondary)
        rel_out = sorted((x for x in outside if x[0]["type"] == "RELATED"),
                         key=lambda x: (-self._strength(x[0]), x[1]))
        extra = []
        for _e, other, _links in rel_out:
            if len(extra) == KG_MAX_SECONDARY:
                break
            if other not in secondary and other not in extra:
                extra.append(other)
        secondary += extra

        for sk in sorted(seeds):
            for e in self.out[sk] + self.inc[sk]:
                scanned += 1
                if e["type"] == "CITES":
                    other = e["dst"] if e["src"] == sk else e["src"]
                    add(other, W_CITES * (1 + math.log(e["weight"])) / 2, "CITES")

        ranked = sorted(score, key=lambda s: (-score[s], s))
        candidates = [(s, round(score[s], 4), reasons[s]) for s in ranked]
        return candidates, secondary, scanned

    def definitions(self, concept_keys):
        out = []
        for ck in concept_keys:
            p = self.nodes[ck]["props"]
            if p.get("definition") and p.get("definition_rank", 9) <= 1:
                out.append((ck, p["definition_section"], f"[Fogalom] {self.nodes[ck]['label']}: "
                            f"{p['definition'][:KG_DEF_MAX_CHARS]}"))
        return out

    def facts(self, concept_keys, allowed_sections=None):
        # csak a kiválasztott (seed vagy jelölt) szakaszok tényei: megerősítenek, nem hoznak új zajt
        out, seen = [], set()
        for ck in concept_keys:
            for e in self.inc[ck]:
                if e["type"] != "AMOUNT_OF":
                    continue
                key = (e["src"], e["source_section_number"])
                if key in seen:
                    continue
                seen.add(key)
                topic = lx.key_topic(ck)
                sk = f"section:{topic}:{e['source_section_number']}"
                if allowed_sections is not None and sk not in allowed_sections:
                    continue
                out.append((sk,
                            f"[Számszerű tény] {self.nodes[e['src']]['label']} — "
                            f"{self.nodes[ck]['label']}: {e['evidence']}"))
        return out

    def relations(self, concept_keys, types=CONCEPT_EDGE_TYPES):
        """Fogalom–fogalom kapcsolatok idézettel, a concept_links rangsorában (előbb a hálózaton belüliek).

        Vissza: mind a rangsorolt kapcsolat {"section", "text", "pair", "type", "in_network", "status"};
        status = "kept" az első KG_MAX_RELATIONS-ben, különben "rank". Egy (src, dst, típus) egyszer
        szerepel: a típusos él szakaszonként külön él, a kontextusba egy idézet elég.
        """
        inside, outside = self.concept_links(concept_keys, types)
        out, seen = [], set()
        for e, inn in [(e, True) for e in inside] + [(x[0], False) for x in outside]:
            if (e["src"], e["dst"], e["type"]) in seen:
                continue
            seen.add((e["src"], e["dst"], e["type"]))
            i = len(out)
            a, b = self.nodes[e["src"]]["label"], self.nodes[e["dst"]]["label"]
            arrow = " — " if e["type"] == "RELATED" else f" —{e['type']}→ "
            quote = f": «{e['evidence']}»" if e.get("evidence") else ""
            out.append({"section": f"section:{e['src'].split(':')[1]}:{e['source_section_number']}",
                        "text": f"[Kapcsolat] {a}{arrow}{b}{quote}", "pair": f"{a} + {b}", "type": e["type"],
                        "in_network": inn, "status": "kept" if i < KG_MAX_RELATIONS else "rank"})
        return out


# ------------------------------------------------------------ DB-betöltés

_cache = {}
_lock = threading.Lock()

def latest_run(cursor, target_date):
    cursor.execute("""
        SELECT id, snapshot_date FROM kg_runs
        WHERE status = 'ready' AND snapshot_date <= %s
        ORDER BY snapshot_date DESC, id DESC LIMIT 1;
    """, (target_date,))
    return cursor.fetchone()

def resolve_run(cursor, run_id=None):
    # a megadott vagy a legutóbbi kész futás: (id, snapshot_date)
    if run_id is None:
        run = latest_run(cursor, datetime.date.today())
    else:
        cursor.execute("SELECT id, snapshot_date FROM kg_runs WHERE id = %s;", (run_id,))
        run = cursor.fetchone()
    if not run:
        raise SystemExit("Hiba: nincs kész KG-futás. Előbb: kg/build.py")
    return run

def load_index(cursor, run_id, snapshot_date=None):
    with _lock:
        if run_id in _cache:
            return _cache[run_id]
        cursor.execute("""
            SELECT node_key, node_type, label, law_id, section_number, properties
            FROM kg_nodes WHERE run_id = %s;
        """, (run_id,))
        nodes = [{"key": k, "type": t, "label": l, "law_id": li, "section_number": s, "props": p or {}}
                 for k, t, l, li, s, p in cursor.fetchall()]
        cursor.execute("""
            SELECT s.node_key, d.node_key, e.edge_type, e.method, e.weight, e.evidence,
                   e.source_law_id, e.source_section_number, e.properties
            FROM kg_edges e
            JOIN kg_nodes s ON s.id = e.src_node_id
            JOIN kg_nodes d ON d.id = e.dst_node_id
            WHERE e.run_id = %s
            ORDER BY e.id;
        """, (run_id,))
        edges = [{"src": a, "dst": b, "type": t, "method": m, "weight": w, "evidence": ev,
                  "source_law_id": sl, "source_section_number": ss, "props": p or {}}
                 for a, b, t, m, w, ev, sl, ss, p in cursor.fetchall()]
        idx = KGIndex(nodes, edges, run_id=run_id, snapshot_date=snapshot_date)
        _cache.clear()          # csak a legutóbbi futást tartjuk
        _cache[run_id] = idx
        return idx

def link_vector(cursor, run_id, query_embedding, law_id=None, k=KG_MAX_CONCEPTS):
    law_sql = "AND law_id = %(law)s" if law_id else ""
    cursor.execute(f"""
        SELECT node_key, 1 - (embedding <=> %(e)s::vector) AS sim
        FROM kg_nodes
        WHERE run_id = %(run)s AND node_type = 'concept' AND embedding IS NOT NULL {law_sql}
        ORDER BY embedding <=> %(e)s::vector, node_key
        LIMIT %(k)s;
    """, {"e": str(query_embedding), "run": run_id, "law": law_id, "k": k})
    return [(key, float(sim), "vector") for key, sim in cursor.fetchall() if sim >= KG_CONCEPT_MIN_SIM]

def _section_versions(cursor, keys, target_date):
    # (topic, section_number) -> (section_id, short_name, valid_from, valid_to) a target_date-en
    if not keys:
        return {}
    topics = [k[0] for k in keys]
    nums = [k[1] for k in keys]
    cursor.execute("""
        WITH version_dates AS (
            SELECT id AS version_id, law_id, valid_from,
                   (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
            FROM law_versions
        ), wanted AS (
            SELECT * FROM unnest(%(t)s::text[], %(n)s::text[]) AS w(topic, section_number)
        )
        SELECT DISTINCT ON (l.topic, ls.section_number)
               l.topic, ls.section_number, ls.id, l.short_name, vd.valid_from, vd.valid_to
        FROM wanted w
        JOIN laws l ON l.topic = w.topic
        JOIN law_versions lv ON lv.law_id = l.id
        JOIN version_dates vd ON vd.version_id = lv.id
        JOIN law_sections ls ON ls.version_id = lv.id AND ls.section_number = w.section_number
        WHERE lv.valid_from <= %(d)s::date
          AND (vd.valid_to IS NULL OR vd.valid_to >= %(d)s::date)
        ORDER BY l.topic, ls.section_number, vd.valid_from DESC;
    """, {"t": topics, "n": nums, "d": target_date})
    return {(t, s): (sid, name, vf, vt) for t, s, sid, name, vf, vt in cursor.fetchall()}

def _best_chunk(cursor, section_id, query_embedding):
    cursor.execute("""
        SELECT chunk_text FROM document_chunks
        WHERE section_id = %s AND embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector, chunk_index
        LIMIT 1;
    """, (section_id, str(query_embedding)))
    row = cursor.fetchone()
    return row[0] if row else None


# ------------------------------------------------------------ fő belépő

def _split_key(section_key):
    _, topic, num = section_key.split(":", 2)
    return topic, num

def search_kg(cursor, query, query_embedding, seeds, law_filter=None, target_date=None,
              char_budget=KG_CHAR_BUDGET, variant=None):
    """seeds: a rerank sorai. Vissza: (gráfból hozott sorok, stats).

    variant: KG_VARIANT_TYPES kulcsa (rag.retrieve kg_variant), None esetén "full".
    """
    if target_date is None:
        target_date = datetime.date.today()
    variant = variant or "full"
    types = KG_VARIANT_TYPES[variant]
    stats = {"used": False, "fallback_rerank": False, "ranking": "kg_score", "kg_variant": variant,
             "seed_count": len(seeds), "char_budget": char_budget, "chars_used": 0}

    run = latest_run(cursor, target_date)
    if not run:
        stats.update(fallback_rerank=True, reason="nincs a dátumra érvényes kész KG-futás")
        return [], stats
    run_id, snapshot = run
    idx = load_index(cursor, run_id, snapshot)
    stats.update(kg_run_id=run_id, kg_snapshot=str(snapshot), snapshot_matches=(snapshot == target_date))

    topic = law_filter if law_filter in idx.sections_per_topic else None
    law_id = idx.nodes[f"law:{topic}"]["law_id"] if topic else None

    # 1. fogalom-illesztés
    linked = idx.link_lexical(query, topic)
    seen = {k for k, _, _ in linked}
    for key, sim, via in link_vector(cursor, run_id, query_embedding, law_id):
        if key not in seen:
            linked.append((key, sim, via))
            seen.add(key)
    linked = linked[:KG_MAX_CONCEPTS]
    stats["concepts"] = [{"label": idx.nodes[k]["label"], "via": via, "w": round(w, 3)} for k, w, via in linked]

    # 2. jelöltek
    seed_keys = [f"section:{idx.topic_of_name[row[0]]}:{row[3]}" for row in seeds if row[0] in idx.topic_of_name]
    candidates, secondary, scanned = idx.expand(seed_keys, linked, types)
    if topic:
        candidates = [c for c in candidates if lx.key_topic(c[0]) == topic]
    stats.update(edges_scanned=scanned, neighbours_found=len(candidates))

    concept_keys = [k for k, _, _ in linked]
    sec_concepts = [k for k in dict.fromkeys(secondary)
                    if k in idx.nodes and idx.nodes[k]["type"] == "concept" and k not in concept_keys]
    defs = idx.definitions(concept_keys + sec_concepts)[:KG_MAX_DEFINITIONS]
    rel_ranked = idx.relations(concept_keys, types)
    rels = [r for r in rel_ranked if r["status"] == "kept"]

    if not candidates and not defs:
        stats.update(fallback_rerank=True, reason="a gráf nem adott jelöltet")
        return [], stats

    # 3. szöveg és keret
    seed_set = set(seed_keys)
    top = candidates[:KG_MAX_SECTIONS]
    facts = idx.facts(concept_keys, seed_set | {s for s, _, _ in top})[:KG_MAX_FACTS]
    want = {_split_key(s) for s, _, _ in top}
    want |= {(lx.key_topic(ck), def_sec) for ck, def_sec, _ in defs}
    want |= {_split_key(s) for s, _ in facts}
    want |= {_split_key(r["section"]) for r in rels}
    versions = _section_versions(cursor, sorted(want), target_date)

    rows, used, kept, dangling = [], 0, 0, 0
    aux_budget = int(char_budget * KG_AUX_SHARE)

    def emit(key, text, limit):
        nonlocal used
        v = versions.get(key)
        if not v:
            return False
        sep = 2 if rows else 0
        if used + len(text) + sep > limit:
            return False
        rows.append((v[1], v[2], v[3], key[1], text, None))
        used += len(text) + sep
        return True

    main_budget = char_budget - aux_budget
    status = {}                     # a jelöltek sorsa a statsba (MS return_candidate_context)
    for sk, sc, why in top:
        key = _split_key(sk)
        v = versions.get(key)
        if not v:
            dangling += 1
            status[sk] = "dangling"
            continue
        chunk = _best_chunk(cursor, v[0], query_embedding)
        if not chunk:
            status[sk] = "no_chunk"
        elif emit(key, chunk, main_budget):
            kept += 1
            status[sk] = "kept"
        else:
            status[sk] = "budget"

    # a statsban a ténylegesen kontextusba került sorok száma szerepel, nem a tervezetté
    limit = used + aux_budget
    n_defs = sum(emit((lx.key_topic(ck), def_sec), text, limit) for ck, def_sec, text in defs)
    n_facts = sum(emit(_split_key(sk), text, limit) for sk, text in facts)
    # forrásszakaszonként egy sor, a csoportok a rangsor szerinti első előfordulás sorrendjében
    by_sec = defaultdict(list)
    for r in rels:
        by_sec[r["section"]].append(r)
    n_rels = 0
    for sk, group in by_sec.items():
        key = _split_key(sk)
        ok = emit(key, "\n".join(r["text"] for r in group), limit)
        n_rels += len(group) if ok else 0
        for r in group:
            r["status"] = "kept" if ok else ("budget" if key in versions else "dangling")

    why = {s: "; ".join(w[:3]) for s, _, w in candidates}
    sub = {}
    for role, keys in (("seed", seed_keys), ("graph", [f"section:{idx.topic_of_name.get(r[0])}:{r[3]}" for r in rows]),
                       ("concept", concept_keys)):
        for k in keys:
            if k in idx.nodes and k not in sub:
                n = idx.nodes[k]
                sub[k] = {"key": k, "role": role, "why": why.get(k, ""),
                          "label": n["label"] if n["type"] == "concept" else f"{lx.key_topic(k)} {n['section_number']}"}
    sub_edges = {(e["src"], e["dst"], e["type"]) for k in sub for e in idx.out[k]
                 if e["dst"] in sub and e["src"] != e["dst"]
                 and not (is_concept_edge(e, idx.nodes) and e["type"] not in types)}
    stats.update(nodes=list(sub.values()),
                 edges=[{"src": a, "dst": b, "type": t} for a, b, t in sorted(sub_edges)])
    stats.update(used=bool(rows), fallback_rerank=not rows, neighbours_kept=kept,
                 definitions=n_defs, facts=n_facts, relations=n_rels, aux_rows=n_defs + n_facts,
                 chars_used=used, dangling=dangling,
                 candidates=[{"section": s, "score": sc, "why": w[:4], "status": status.get(s, "rank")}
                             for s, sc, w in candidates],
                 relation_candidates=[{k: r[k] for k in ("pair", "type", "in_network", "section", "status")}
                                      for r in rel_ranked])
    return rows, stats
