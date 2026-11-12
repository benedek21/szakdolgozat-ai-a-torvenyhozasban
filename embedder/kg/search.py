# Tudásgráf-alapú visszakeresés
# A rerank seedek mellé a tudásgráfból hoz kontextust:
#   1. fogalom-illesztés a kérdésre: lexikai + vektoros
#   2. jelölt szakaszok: a fogalmak ABOUT / MENTIONS / AMOUNT_OF élei, a seedek CITES élei, és a kérdés fogalmai közti fogalom–fogalom élek szakaszai;
#      a sorrend a gráfpontszám és a kérdéshez mért hasonlóság rangfúziója (RRF)
#   3. kontextus: szakaszonként a kérdéshez legközelebbi chunk, fogalom-definíciók, számszerű tények és fogalom–fogalom kapcsolatok idézettel, rögzített karakter-kerettel.
# A kapcsolatok rangsora: előbb a hálózaton belüli élek, utána a kívüliek

import re
import math
import datetime
import threading
from collections import defaultdict

from kg import lexicon as lx
from kg import patterns as kp

KG_MAX_CONCEPTS = 5
KG_CONCEPT_MIN_SIM = 0.83        # vektoros fogalom-illesztés küszöbe
KG_MAX_SECTIONS = 6
RRF_K = 60                       # a rangfúzió szokásos állandója (Cormack et al. 2009), nem hangolt
KG_MAX_DEFINITIONS = 3
KG_DEF_MAX_CHARS = 700
KG_MAX_FACTS = 4
KG_TIMELINE_SECTIONS = 3        # legfeljebb ennyi szakasz idősora a változási blokkban
AFA_PREFIX = re.compile(r"\báfa-?(?=[a-záéíóöőúüű]{3})", re.IGNORECASE)
# időbeli kérdés évszám vagy változásra utaló szó
KG_DIFF_BLOCK_CHARS = 1200      # egy szakasz szövegváltozási blokkjában ennyi karakterig idézünk, utána csak a dátum áll
KG_DIFF_SENT_CHARS = 200        # egy idézett mondat legfeljebb ennyi karakter
DIFF_STATUS = {"modified": "módosult", "added": "új szakasz", "removed": "kikerült a törvényből"}
SENT_SPLIT = re.compile(r"(?<=[^\d][.;:]) ")     # sorszám ("3. számú melléklet") után nincs mondathatár
TEMPORAL_YEAR = re.compile(r"\b(19[5-9]\d|20\d\d)\b")
TEMPORAL_WORDS = re.compile(r"változ|mikortól|mióta|\bóta\b|emelt|emelk", re.IGNORECASE)
KG_MAX_RELATIONS = 8
KG_MAX_SECONDARY = 3             # hálózaton kívüli RELATED-szomszédok, csak definíció-sort hoznak
KG_CHAR_BUDGET = 8000            # a gráf által hozzáadott szöveg plafonja
KG_AUX_SHARE = 0.30              # definíciók + tények + kapcsolatok max. aránya a KG-kereten belül

W_ABOUT = 3.0
W_MENTION = 1.0
W_AMOUNT = 1.0
W_CITES = 1.5
W_COOC = 1.5                     # a kérdés két fogalmáról együtt szóló szakasz

# a fogalom–fogalom élek közös típuskészlete: a kg.patterns és az együttes kg.cooccur, a felhasználási pontok erre szűrnek
CONCEPT_EDGE_TYPES = kp.RELATION_EDGE_TYPES | {"RELATED"}

# melyik fogalom–fogalom réteg él a lekérdezésben;
KG_VARIANT_TYPES = {
    "full": CONCEPT_EDGE_TYPES,
    "no_related": CONCEPT_EDGE_TYPES - {"RELATED"},
    "no_typed": frozenset({"RELATED"}),
    "no_concept_edges": frozenset(),
    "no_vector": CONCEPT_EDGE_TYPES,
    "no_cites": CONCEPT_EDGE_TYPES,
    "no_cite_units": CONCEPT_EDGE_TYPES,
    "no_timeline": CONCEPT_EDGE_TYPES,
    "no_qrank": CONCEPT_EDGE_TYPES,
    "no_aux": CONCEPT_EDGE_TYPES,
    "merge": CONCEPT_EDGE_TYPES,
    "no_textdiff": CONCEPT_EDGE_TYPES,
}

KG_VARIANT_SWITCHES = {"no_vector": {"vector": False}, "no_cites": {"cites": False}, "no_cite_units": {"cite_units": False}, "no_timeline": {"timeline": False},
                       "no_qrank": {"qrank": False}, "no_aux": {"aux": False}, "no_textdiff": {"textdiff": False},
                       "merge": {"merge": True}}

def variant_switches(variant):
    """Az ablációs változat kapcsolói (vektoros illesztés, CITES, idősor, rangfúzió, segédsorok, merge stb.)."""
    return {"vector": True, "cites": True, "cite_units": True, "timeline": True, "qrank": True, "aux": True, "merge": False, "textdiff": True, **KG_VARIANT_SWITCHES.get(variant or "full", {})}

def chunk_matches_unit(body, unit):
    """Igaz, ha a chunk a hivatkozott egységgel (pl. ``(2)``, ``a)``, ``(2) a)``) kezdődik, illetve azt tartalmazza."""
    m = re.match(r"(?:\((\d+[a-z]?)\))?\s*(?:([a-z]{1,2})\))?$", unit)
    para, point = m.group(1), m.group(2)
    if para and not body.startswith(f"({para})"):
        return False
    return not point or re.search(rf"(?:^|[\s:;,]){point}\)\s(?!pont|alpont)", body) is not None

def is_concept_edge(e, nodes):
    """Igaz, ha az él fogalom–fogalom él: típusa a ``CONCEPT_EDGE_TYPES``-ban van, és mindkét végpontja fogalom."""
    return (e["type"] in CONCEPT_EDGE_TYPES and nodes.get(e["src"], {}).get("type") == "concept" and nodes.get(e["dst"], {}).get("type") == "concept")


class KGIndex:
    """Egy kész ``kg_runs`` futás memóriabeli indexe a kereséshez.

    Csomópontok, kimenő és bejövő élek, fogalom–fogalom élek, törvényenkénti fogalomfelismerők és idf-adatok.
    """
    def __init__(self, nodes, edges):
        """Felépíti az indexet a csomópont- és éllistából."""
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
        self.max_idf = max((n["props"].get("idf", 0) for n in self.nodes.values() if n["type"] == "concept"), default=1.0) or 1.0
        self._matchers = {t: lx.matcher_from_nodes(lx.law_wide_concepts(self.nodes, t), self.nodes) for t in self.sections_per_topic}

    def link_lexical(self, query, topic=None):
        """A kérdésben szó szerint (szótővel) talált fogalmak, ``(kulcs, 1.0, "lexical")`` alakban.

        A hub fogalom csak meghatározás vagy szakaszcím mellett marad; sorrend: idf szerint csökkenő. Az ÁFA-nál az
        „áfa-” összetételt „adó-” alakban is keresi.
        """
        topics = [topic] if topic in self._matchers else sorted(self._matchers)
        out = []
        for t in topics:
            # az ÁFA törvény az "áfa-" összetételeket "adó-" alakban írja (áfamentesség -> adómentesség)
            texts = [query, AFA_PREFIX.sub("adó", query)] if t == "AFA" else [query]
            out += [(key, 1.0, "lexical") for key in dict.fromkeys(k for x in dict.fromkeys(texts) for k in self._matchers[t].find(x, strict_case=False))]
        out = [x for x in out if not self._too_generic(x[0]) or self._has_anchor(x[0])]
        out.sort(key=lambda x: (-self.nodes[x[0]]["props"].get("idf", 0), x[0]))
        return out

    def _has_anchor(self, key):
        """Igaz, ha a fogalomnak elsődleges meghatározása van, vagy szakaszcímből (``ABOUT``) származik."""
        p = self.nodes[key]["props"]
        return p.get("definition_rank", 9) <= 1 or any(e["type"] == "ABOUT" for e in self.inc[key])

    def specificity(self, key):
        """A fogalom specifikussága: idf a legnagyobb idf-hez viszonyítva (0–1)."""
        return self.nodes[key]["props"].get("idf", 0) / self.max_idf

    def _too_generic(self, key):
        """Igaz, ha a fogalom hub (a törvény szakaszainak túl nagy hányadában szerepel)."""
        return lx.is_hub(self.nodes[key]["props"].get("df", 0), self.sections_per_topic[lx.key_topic(key)])

    @staticmethod
    def _strength(e):
        """Az él erőssége: ``RELATED``-nél a PMI, máskor a súly."""
        return (e.get("props") or {}).get("pmi", e["weight"]) if e["type"] == "RELATED" else e["weight"]

    @classmethod
    def _edge_order(cls, e):
        """Élsorrend: előbb a típusos él, utána a ``RELATED`` PMI szerint, holtversenyben a kulcsok."""
        return (e["type"] == "RELATED", -cls._strength(e), e["src"], e["dst"], e["type"])

    def concept_links(self, concept_keys, types=CONCEPT_EDGE_TYPES):
        """A fogalmak fogalom–fogalom élei, két csoportban.

        ``inside``: mindkét végpont az illesztett fogalmak között; ``outside``: az egyik végpont kívül esik, a külső
        fogalmat kötő élek száma szerint rendezve. Visszatérés: ``(inside, outside)``.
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

    def expand(self, seed_keys, linked, types=CONCEPT_EDGE_TYPES, cites=True):
        """A gráfból jött jelölt szakaszok pontozása az illesztett fogalmakból és a seedekből.

        Pontot ad a ``ABOUT``, ``MENTIONS`` (specifikussággal), ``AMOUNT_OF`` él, a hálózaton belüli fogalom–fogalom
        élek szakaszai, és ``cites`` esetén a seedek ``CITES`` szomszédai. Visszatérés: ``(jelöltek pontszámmal és
        indokkal, másodlagos fogalmak, beolvasott élek száma, a seedek által hivatkozott egységek)``.
        """
        seeds = set(seed_keys)
        score = defaultdict(float)
        reasons = defaultdict(list)
        scanned = 0

        def add(sec, val, why):
            """Pontot ad egy szakasznak az indokkal; a seedeket és az értelmező szakaszokat kihagyja."""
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
                if e["type"] == "DEFINED_USING" or (is_concept_edge(e, self.nodes) and e["type"] != "RELATED" and e["type"] in types):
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

        # másodlagos fogalmak: előbb a definíciós és típusos szomszédok, utána a hálózaton kívüli RELATED-szomszédok
        secondary = sorted(secondary)
        rel_out = sorted((x for x in outside if x[0]["type"] == "RELATED"), key=lambda x: (-self._strength(x[0]), x[1]))
        extra = []
        for _e, other, _links in rel_out:
            if len(extra) == KG_MAX_SECONDARY:
                break
            if other not in secondary and other not in extra:
                extra.append(other)
        secondary += extra

        cite_units = defaultdict(list)          # a seed által hivatkozott szakasz -> hivatkozott egységek
        for sk in (sorted(seeds) if cites else ()):
            for e in self.out[sk] + self.inc[sk]:
                scanned += 1
                if e["type"] == "CITES":
                    other = e["dst"] if e["src"] == sk else e["src"]
                    add(other, W_CITES * (1 + math.log(e["weight"])) / 2, "CITES")
                    targets = (e.get("props") or {}).get("targets") if e["src"] == sk else None
                    if targets:
                        cite_units[other] += [u for u in targets if u not in cite_units[other]]

        ranked = sorted(score, key=lambda s: (-score[s], s))
        candidates = [(s, round(score[s], 4), reasons[s]) for s in ranked]
        return candidates, secondary, scanned, dict(cite_units)

    def definitions(self, concept_keys):
        """A fogalmak elsődleges meghatározása ``[Fogalom]`` sorként, a meghatározó szakasszal."""
        out = []
        for ck in concept_keys:
            p = self.nodes[ck]["props"]
            if p.get("definition") and p.get("definition_rank", 9) <= 1:
                out.append((ck, p["definition_section"], f"[Fogalom] {self.nodes[ck]['label']}: {p['definition'][:KG_DEF_MAX_CHARS]}"))
        return out

    def facts(self, concept_keys, allowed_sections=None):
        """A fogalmakhoz kötött számszerű tények ``[Számszerű tény]`` sorként, opcionálisan a megadott szakaszokra szűrve."""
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
                out.append((sk, f"[Számszerű tény] {self.nodes[e['src']]['label']} — {self.nodes[ck]['label']}: {e['evidence']}"))
        return out

    def relations(self, concept_keys, types=CONCEPT_EDGE_TYPES):
        """A fogalom–fogalom kapcsolatok ``[Kapcsolat]`` sorként, idézettel; az első ``KG_MAX_RELATIONS`` marad meg."""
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

_cache = {}
_lock = threading.Lock()

def latest_run(cursor, target_date):
    """A ``target_date`` napig kész legutóbbi futás ``(id, snapshot_date)``; ha nincs, ``None``."""
    cursor.execute("""
        SELECT id, snapshot_date FROM kg_runs
        WHERE status = 'ready' AND snapshot_date <= %s
        ORDER BY snapshot_date DESC, id DESC LIMIT 1;
    """, (target_date,))
    return cursor.fetchone()

def resolve_run(cursor, run_id=None):
    """A megadott vagy (``None`` esetén) a ma érvényes legutóbbi kész futás ``(id, snapshot_date)``."""
    if run_id is None:
        return latest_run(cursor, datetime.date.today())
    cursor.execute("SELECT id, snapshot_date FROM kg_runs WHERE id = %s;", (run_id,))
    return cursor.fetchone()

def load_index(cursor, run_id):
    """Egy futás ``KGIndex``-e az adatbázisból; a legutóbb betöltött futást gyorsítótárazza (szálbiztosan)."""
    with _lock:
        if run_id in _cache:
            return _cache[run_id]
        cursor.execute("""
            SELECT n.node_key, n.node_type, n.label, n.law_id, n.section_number, n.properties
            FROM kg_nodes n WHERE n.run_id = %s;
        """, (run_id,))
        nodes = [{"key": k, "type": t, "label": l, "law_id": li, "section_number": s, "props": p or {}} for k, t, l, li, s, p in cursor.fetchall()]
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
        idx = KGIndex(nodes, edges)
        _cache.clear()
        _cache[run_id] = idx
        return idx

def link_vector(cursor, run_id, query_embedding, law_id=None, k=KG_MAX_CONCEPTS):
    """A kérdés-embeddinghez legközelebbi ``k`` fogalom a futásban (opcionálisan egy törvényre): ``(kulcs, hasonlóság)``."""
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
    """A szakaszok ``target_date`` napon hatályos változata: ``(téma, szakasz)`` -> ``(section_id, rövid név, hatály kezdete, vége)``."""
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
    """A szakasz kérdéshez legközelebbi chunkja; ha nincs vektorizált chunk, ``None``."""
    cursor.execute("""
        SELECT chunk_text FROM document_chunks
        WHERE section_id = %s AND embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector, chunk_index
        LIMIT 1;
    """, (section_id, str(query_embedding)))
    row = cursor.fetchone()
    return row[0] if row else None

def _cited_chunk(cursor, section_id, units, query_embedding):
    """A hivatkozott egységek chunkjai közül a kérdéshez legközelebbi; ha egyik egység sem párosítható, ``None``."""
    cursor.execute("""
        SELECT chunk_text FROM document_chunks
        WHERE section_id = %s AND embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector, chunk_index;
    """, (section_id, str(query_embedding)))
    for (text,) in cursor.fetchall():
        body = text.split("\n", 1)[-1]
        if any(chunk_matches_unit(body, u) for u in units):
            return text
    return None

def temporal_start(query):
    """Az időbeli kérdés idősorának kezdete (a legkorábbi említett év, vagy a kezdetek); nem időbeli kérdésnél ``None``."""
    years = [int(y) for y in TEMPORAL_YEAR.findall(query)]
    if not years and not TEMPORAL_WORDS.search(query):
        return None
    return datetime.date(min(years), 1, 1) if years else datetime.date.min

def timeline(cursor, section_keys, start, target_date):
    """Szakaszonként a számszerű értékek (``STATES_AMOUNT``) változásai a kész futásokon át.

    Visszatérés: ``{szakaszkulcs: idősor szövege}``; csak a legalább egyszer változó szakaszok kerülnek bele.
    """
    if not section_keys:
        return {}
    cursor.execute("""
        SELECT snapshot_date FROM kg_runs WHERE status = 'ready'
          AND snapshot_date >= COALESCE((SELECT max(snapshot_date) FROM kg_runs
                                         WHERE status = 'ready' AND snapshot_date <= %(s)s), '-infinity')
        ORDER BY snapshot_date;
    """, {"s": start})
    dates = sorted({d for (d,) in cursor.fetchall()})
    if not dates:
        return {}
    cursor.execute("""
        SELECT DISTINCT ON (r.snapshot_date, s.node_key, d.node_key)
               r.snapshot_date, s.node_key, d.node_key, d.label, e.evidence
        FROM kg_edges e
        JOIN kg_runs r ON r.id = e.run_id AND r.status = 'ready'
        JOIN kg_nodes s ON s.id = e.src_node_id
        JOIN kg_nodes d ON d.id = e.dst_node_id
        WHERE e.edge_type = 'STATES_AMOUNT' AND s.node_key = ANY(%(k)s) AND r.snapshot_date >= %(d0)s
        ORDER BY r.snapshot_date, s.node_key, d.node_key, r.id DESC, e.id;
    """, {"k": list(section_keys), "d0": dates[0]})
    state = defaultdict(lambda: defaultdict(dict))      # szakasz -> dátum -> érték -> (címke, evidence)
    for d, sk, ak, label, ev in cursor.fetchall():
        state[sk][d][ak] = (label, ev)
    out = {}
    for sk in section_keys:
        steps, prev = [], None
        for d in dates:
            cur = state[sk].get(d, {})
            if prev is None and not cur:
                continue                                # a szakasz még nem létezett
            if prev is None or set(cur) != set(prev):
                steps.append((d, cur, [cur[a] for a in sorted(cur) if prev is None or a not in prev]))
            prev = cur
        if len(steps) < 2:
            continue
        lines = []
        for d, cur, new in steps:
            vals = ", ".join(cur[a][0] for a in sorted(cur, key=lambda a: float(a.rsplit(":", 1)[1]))) or "nincs érték"
            note = " (a kérdés dátumán még nem hatályos)" if d > target_date else ""
            evs = list(dict.fromkeys(ev for _, ev in new if ev))
            lines.append(f"{d:%Y.%m.%d}-tól{note}: {vals}" + "".join(f" — „{ev}”" for ev in evs))
        out[sk] = "\n".join(lines)
    return out

def text_timeline(cursor, section_keys, start, target_date):
    """Szakaszonként a szöveg változásai a törvény időállapotai között, szó szerinti mondatokkal.

    Visszatérés: ``{szakaszkulcs: változások szövege}`` a ``section_changes`` táblából, a ``KG_DIFF_*`` keretekkel.
    """
    if not section_keys:
        return {}
    keys = [_split_key(s) for s in section_keys]
    cursor.execute("""
        SELECT l.topic, sc.section_number, cv.valid_from, sc.change_status, p.content, c.content
        FROM unnest(%(t)s::text[], %(n)s::text[]) AS w(topic, section_number)
        JOIN laws l ON l.topic = w.topic
        JOIN section_changes sc ON sc.law_id = l.id AND sc.section_number = w.section_number AND sc.change_status <> 'unchanged'
        JOIN law_versions cv ON cv.id = sc.curr_version_id
        LEFT JOIN law_sections p ON p.version_id = sc.prev_version_id AND p.section_number = sc.section_number
        LEFT JOIN law_sections c ON c.version_id = sc.curr_version_id AND c.section_number = sc.section_number
        WHERE cv.valid_from > %(s)s
        ORDER BY l.topic, sc.section_number, cv.valid_from;
    """, {"t": [k[0] for k in keys], "n": [k[1] for k in keys], "s": start})
    # shortcut: a mondat első KG_DIFF_SENT_CHARS karaktere látszik, az ennél hátrébb álló eltérés nem; szószintű diff kell, ha ez gyakori
    cut = lambda t: t if len(t) <= KG_DIFF_SENT_CHARS else t[:KG_DIFF_SENT_CHARS] + "…"
    quote = lambda label, sents: f" {label}: " + " ".join(f"„{cut(t)}”" for t in sents[:2]) if sents else ""
    steps = defaultdict(list)                           # szakasz -> [dátumsor, idézet]
    for topic, num, d, status, prev, cur in cursor.fetchall():
        old, new = SENT_SPLIT.split(prev or ""), SENT_SPLIT.split(cur or "")
        line = f"{d:%Y.%m.%d}-tól{' (a kérdés dátumán még nem hatályos)' if d > target_date else ''} {DIFF_STATUS.get(status, status)}"
        steps[f"section:{topic}:{num}"].append([line, quote("korábban", [t for t in old if t and t not in new]) + quote("új szöveg", [t for t in new if t and t not in old])])
    for v in steps.values():
        # a keretet a rövid idézetek kapják előbb (a célzott módosítás rövid, az átírás hosszú); a többi lépésnél csak a dátum áll
        used = sum(len(line) + 1 for line, _ in v)
        for i in sorted(range(len(v)), key=lambda i: (len(v[i][1]), i)):
            if used + len(v[i][1]) > KG_DIFF_BLOCK_CHARS:
                v[i][1] = ""
            used += len(v[i][1])
    return {sk: "\n".join(line + q for line, q in v) for sk, v in steps.items()}

def _query_rank(cursor, candidates, query_embedding, target_date):
    """A gráfrangsor és a kérdéshez mért hasonlóság rangfúziója (``RRF_K``).

    A hasonlóság a szakasz legközelebbi chunkja; azonos gráfpontszám azonos rangot kap, így a holtversenyt a
    hasonlóság dönti el, nem a szakaszkulcs.
    """
    versions = _section_versions(cursor, sorted({_split_key(s) for s, _, _ in candidates}), target_date)
    ids = {versions[_split_key(s)][0]: s for s, _, _ in candidates if _split_key(s) in versions}
    cursor.execute("""
        SELECT section_id, max(1 - (embedding <=> %s::vector)) FROM document_chunks
        WHERE section_id = ANY(%s) AND embedding IS NOT NULL
        GROUP BY section_id;
    """, (str(query_embedding), list(ids)))
    sim = {ids[i]: float(x) for i, x in cursor.fetchall()}
    g_rank = {}
    for i, (_s, sc, _w) in enumerate(candidates):
        g_rank.setdefault(sc, i + 1)
    s_rank = {s: i + 1 for i, s in enumerate(sorted(sim, key=lambda s: (-sim[s], s)))}
    fused = lambda c: 1 / (RRF_K + g_rank[c[1]]) + 1 / (RRF_K + s_rank.get(c[0], len(candidates) + 1))
    return sorted(candidates, key=lambda c: (-fused(c), c[0])), sim

def _split_key(section_key):
    """A szakaszkulcs részei: ``section:AFA:188. §`` -> ``('AFA', '188. §')``."""
    _, topic, num = section_key.split(":", 2)
    return topic, num

def search_kg(cursor, query, query_embedding, seeds, law_filter=None, target_date=None, char_budget=KG_CHAR_BUDGET, variant=None):
    """A ``kg`` mód gráfrésze: a seedek után a gráfból jött szakaszok és a segédsorok.

    Lépések: fogalomillesztés (szó szerint és vektorosan), jelöltpontozás, rangfúzió a kérdéshez mért
    hasonlósággal, szakaszonként egy chunk a ``char_budget`` keretig, végül ``[Fogalom]``, ``[Számszerű tény]``,
    ``[Kapcsolat]`` és időbeli kérdésnél ``[Időbeli változás]`` sorok (a keret legfeljebb 30%-a). Ha nincs kész
    futás a kérdés dátumáig, vagy a gráf nem ad semmit, a statisztika jelzi a visszaesést. Visszatérés:
    ``(sorok, stats)``.
    """
    if target_date is None:
        target_date = datetime.date.today()
    variant = variant or "full"
    types = KG_VARIANT_TYPES[variant]
    switches = variant_switches(variant)
    stats = {"used": False, "fallback_rerank": False, "ranking": "kg_score", "kg_variant": variant,
             "seed_count": len(seeds), "char_budget": char_budget, "chars_used": 0}

    run = latest_run(cursor, target_date)
    if not run:
        stats.update(fallback_rerank=True, reason="nincs a dátumra érvényes kész KG-futás")
        return [], stats
    run_id, snapshot = run
    idx = load_index(cursor, run_id)
    stats.update(kg_run_id=run_id, kg_snapshot=str(snapshot), snapshot_matches=(snapshot == target_date))

    topic = law_filter if law_filter in idx.sections_per_topic else None
    law_id = idx.nodes[f"law:{topic}"]["law_id"] if topic else None

    # 1. fogalom-illesztés
    linked = idx.link_lexical(query, topic)
    seen = {k for k, _, _ in linked}
    vector_links = link_vector(cursor, run_id, query_embedding, law_id) if switches["vector"] else []
    for key, sim, via in vector_links:
        if key not in seen:
            linked.append((key, sim, via))
            seen.add(key)
    linked = linked[:KG_MAX_CONCEPTS]
    stats["concepts"] = [{"label": idx.nodes[k]["label"], "via": via, "w": round(w, 3)} for k, w, via in linked]

    # 2. jelöltek
    seed_keys = [f"section:{idx.topic_of_name[row[0]]}:{row[3]}" for row in seeds if row[0] in idx.topic_of_name]
    candidates, secondary, scanned, cite_units = idx.expand(seed_keys, linked, types, cites=switches["cites"])
    if not switches["cite_units"]:
        cite_units = {}
    if topic:
        candidates = [c for c in candidates if lx.key_topic(c[0]) == topic]
    sim = {}
    if switches["qrank"] and candidates:
        candidates, sim = _query_rank(cursor, candidates, query_embedding, target_date)
        stats["ranking"] = "rrf"
    stats.update(edges_scanned=scanned, neighbours_found=len(candidates))

    concept_keys = [k for k, _, _ in linked]
    sec_concepts = [k for k in dict.fromkeys(secondary) if k in idx.nodes and idx.nodes[k]["type"] == "concept" and k not in concept_keys]
    defs = idx.definitions(concept_keys + sec_concepts)[:KG_MAX_DEFINITIONS]
    rel_ranked = idx.relations(concept_keys, types)
    rels = [r for r in rel_ranked if r["status"] == "kept"]
    if not switches["aux"]:
        defs, rel_ranked, rels = [], [], []

    if not candidates and not defs:
        stats.update(fallback_rerank=True, reason="a gráf nem adott jelöltet")
        return [], stats

    # 3. szöveg és keret
    seed_set = set(seed_keys)
    top = candidates[:KG_MAX_SECTIONS]
    facts = idx.facts(concept_keys, seed_set | {s for s, _, _ in top})[:KG_MAX_FACTS] if switches["aux"] else []
    want = {_split_key(s) for s, _, _ in top}
    want |= {(lx.key_topic(ck), def_sec) for ck, def_sec, _ in defs}
    want |= {_split_key(s) for s, _ in facts}
    want |= {_split_key(r["section"]) for r in rels}
    start = temporal_start(query) if switches["timeline"] else None
    tl_keys = list(dict.fromkeys(seed_keys + [s for s, _, _ in top])) if start else []
    want |= {_split_key(s) for s in tl_keys}
    versions = _section_versions(cursor, sorted(want), target_date)

    rows, used, kept, dangling = [], 0, 0, 0
    aux_budget = int(char_budget * KG_AUX_SHARE)

    def emit(key, text, limit):
        """Hozzáad egy sort a kontextushoz, ha a szakasz hatályos és a ``limit`` keret engedi."""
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
    status = {}                     # a jelöltek sorsa a statsba
    cite_hit = {}                   # CITES-jelölt: a hivatkozott egység chunkja került-e a kontextusba
    for sk, sc, why in top:
        key = _split_key(sk)
        v = versions.get(key)
        if not v:
            dangling += 1
            status[sk] = "dangling"
            continue
        units = cite_units.get(sk)
        cited = _cited_chunk(cursor, v[0], units, query_embedding) if units else None
        cite_hit[sk] = cited is not None
        chunk = cited or _best_chunk(cursor, v[0], query_embedding)
        if not chunk:
            status[sk] = "no_chunk"
        elif emit(key, chunk, main_budget):
            kept += 1
            status[sk] = "kept"
        else:
            status[sk] = "budget"

    # a statsban a kontextusba került sorok száma
    limit = used + aux_budget
    # időbeli kérdésnél a változási blokk az elsőbbségi kiegészítő sor
    tl_keys = [s for s in tl_keys if s in seed_set or status.get(s) == "kept"]
    tl = timeline(cursor, tl_keys, start, target_date) if tl_keys else {}
    # ahol nincs számszerű idősor, ott a szakasz szövegének változásai állnak; a számszerű blokkok az elsők
    txt = text_timeline(cursor, [s for s in tl_keys if s not in tl], start, target_date) if switches["textdiff"] else {}
    tl_kept = []
    for sk in [s for s in tl_keys if s in tl] + [s for s in tl_keys if s in txt]:
        if len(tl_kept) < KG_TIMELINE_SECTIONS:
            key = _split_key(sk)
            v = versions.get(key)
            what = "számszerű értékei a gráf időbeli futásai" if sk in tl else "szövegének változásai a törvény időállapotai"
            head = f"[Időbeli változás] {v[1] if v else lx.key_topic(sk)} {key[1]} {what} szerint:\n"
            if emit(key, head + (tl.get(sk) or txt[sk]), limit):
                tl_kept.append(sk)
    stats["timeline"] = ({"start": str(start), "with_changes": sorted(tl), "text_changes": sorted(txt), "kept": tl_kept} if start else None)
    n_defs = sum(emit((lx.key_topic(ck), def_sec), text, limit) for ck, def_sec, text in defs)
    n_facts = sum(emit(_split_key(sk), text, limit) for sk, text in facts)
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
    for role, keys in (("seed", seed_keys), ("graph", [f"section:{idx.topic_of_name.get(r[0])}:{r[3]}" for r in rows]), ("concept", concept_keys)):
        for k in keys:
            if k in idx.nodes and k not in sub:
                n = idx.nodes[k]
                sub[k] = {"key": k, "role": role, "why": why.get(k, ""),
                          "label": n["label"] if n["type"] == "concept" else f"{lx.key_topic(k)} {n['section_number']}"}
    sub_edges = {(e["src"], e["dst"], e["type"]) for k in sub for e in idx.out[k]
                 if e["dst"] in sub and e["src"] != e["dst"]
                 and not (is_concept_edge(e, idx.nodes) and e["type"] not in types)}
    stats.update(nodes=list(sub.values()), edges=[{"src": a, "dst": b, "type": t} for a, b, t in sorted(sub_edges)])
    stats.update(used=bool(rows), fallback_rerank=not rows, neighbours_kept=kept,
                 definitions=n_defs, facts=n_facts, relations=n_rels, aux_rows=n_defs + n_facts,
                 chars_used=used, dangling=dangling,
                 candidates=[{"section": s, "score": sc, "why": w[:4], "status": status.get(s, "rank"),
                              **({"sim": round(sim[s], 4)} if s in sim else {}),
                              **({"cite_units": cite_units[s], "cite_unit_hit": cite_hit.get(s, False)}
                                 if s in cite_units else {})}
                             for s, sc, w in candidates],
                 relation_candidates=[{k: r[k] for k in ("pair", "type", "in_network", "section", "status")}
                                      for r in rel_ranked])
    return rows, stats
