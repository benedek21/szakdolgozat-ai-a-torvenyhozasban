# Hibrid tudásgráf.
# Csomópontok: law, part, chapter, section, concept, external_act, amount.
# Élek: PART_OF, DEFINES, ABOUT, MENTIONS, DEFINED_USING, SAME_TERM, CITES, REFERS_TO, STATES_AMOUNT,
# a mintaalapú fogalom–fogalom kapcsolatok: EXEMPTS, SUBTYPE_OF, EXCLUDES;
# az együttes előfordulási réteg: RELATED, irány nélkül.

import os
import sys
import json
import argparse
import datetime
from collections import Counter, defaultdict

sys.path.insert(0, "/app")

from kg import lexicon as lx
from kg import patterns as kp
from kg import cooccur as kc

BUILDER_VERSION = "kg-det-v7"
DB_URL = os.getenv("DATABASE_URL")

MAX_DEFINITION_CHARS = 1500
CHAPTER_ABOUT_WEIGHT = 0.3       # a fejezetcím gyengébb téma-jel, mint a § feletti alcím
MAX_EVIDENCE_CHARS = kp.EVIDENCE_CHARS
AMOUNT_CONCEPT_MIN_IDF = 2.0     # összeg <-> fogalom él csak kellően specifikus fogalomra
VERIFIED_PATTERNS_FILE = "/app/kg/patterns_verified.tsv"


def load_verified(path=VERIFIED_PATTERNS_FILE):
    """{(típus, forrás, cél, idézet): "minta#sorszám"}"""
    import csv
    with open(path, encoding="utf-8") as fh:
        return {(r["type"], r["src"], r["dst"], r["evidence"]): r["verified_by"] for r in csv.DictReader(fh, delimiter="\t")}

_SECTIONS_SQL = """
    WITH version_dates AS (
        SELECT id AS version_id, law_id, valid_from,
               (LEAD(valid_from) OVER (PARTITION BY law_id ORDER BY valid_from) - 1) AS valid_to
        FROM law_versions
    )
    SELECT lv.law_id, l.topic, l.short_name, ls.section_number, ls.content,
           ls.part, ls.chapter, ls.chapter_title, ls.section_title,
           ls.version_id, vd.valid_from, vd.valid_to
    FROM law_sections ls
    JOIN version_dates vd ON ls.version_id = vd.version_id
    JOIN law_versions lv ON ls.version_id = lv.id
    JOIN laws l ON lv.law_id = l.id
    WHERE lv.processing_status IN ('extracted', 'processed')
      AND lv.valid_from <= %(d)s::date
      AND (vd.valid_to IS NULL OR vd.valid_to >= %(d)s::date)
    ORDER BY lv.law_id, ls.id;
"""

_COLS = ("law_id", "topic", "short_name", "section_number", "content", "part", "chapter",
         "chapter_title", "section_title", "version_id", "valid_from", "valid_to")

def load_sections_db(cur, snapshot_date):
    """A ``snapshot_date`` napon hatályos szakaszok szótárakként (szöveg, hierarchia, törvény)."""
    cur.execute(_SECTIONS_SQL, {"d": snapshot_date})
    return [dict(zip(_COLS, row)) for row in cur.fetchall()]

def load_citations_db(cur, snapshot_date):
    """A ``snapshot_date`` napon hatályos belső és ÁFA–SZJA hivatkozások, szakaszpáronként összesítve."""
    cur.execute("""
        SELECT sr.law_id, sr.src_section_number, COALESCE(lt.id, sr.law_id), sr.dst_section_number, count(*)
        FROM section_references sr
        LEFT JOIN laws lt ON lt.topic = sr.dst_law_topic
        WHERE sr.ref_type IN ('internal', 'cross_law')
          AND sr.valid_from <= %(d)s::date
          AND (sr.valid_to IS NULL OR sr.valid_to >= %(d)s::date)
        GROUP BY 1, 2, 3, 4;
    """, {"d": snapshot_date})
    return cur.fetchall()


class KGBuilder:
    """A tudásgráf determinisztikus építője: csomópontok és élek a szakaszokból és a hivatkozásokból.

    Minden él a forrásszakaszra vezethető vissza; típusos fogalom–fogalom él csak a vak mintán ellenőrzött
    listából (``patterns_verified.tsv``) kerül be.
    """
    def __init__(self):
        """Üres csomópont- és éltár, valamint a vak mintán ellenőrzött típusos élek beolvasása."""
        self.nodes = {}                 # key -> dict
        self.edges = {}                 # (src, dst, type, method, source_section) -> dict
        self.verified = load_verified()

    # csomópontok, élek
    def node(self, key, node_type, label, law_id=None, section_number=None, **props):
        """Felvesz egy csomópontot, vagy a meglévőt kiegészíti a megadott tulajdonságokkal; visszatérés: a csomópont."""
        n = self.nodes.get(key)
        if n is None:
            n = {"key": key, "type": node_type, "label": label, "law_id": law_id, "section_number": section_number, "props": {}}
            self.nodes[key] = n
        n["props"].update({k: v for k, v in props.items() if v is not None})
        return n

    def edge(self, src, dst, edge_type, method, weight=1.0, evidence=None, source=None, **props):
        """Felvesz egy élt (hurokél nélkül); azonos kulcsú élnél a súly nő, a tulajdonságok kiegészülnek."""
        if src == dst:
            return
        src_sec = source[1] if source else ""
        ek = (src, dst, edge_type, method, src_sec)
        e = self.edges.get(ek)
        if e is None:
            self.edges[ek] = {"src": src, "dst": dst, "type": edge_type, "method": method,
                              "weight": weight, "evidence": (evidence or "")[:MAX_EVIDENCE_CHARS] or None,
                              "source_law_id": source[0] if source else None,
                              "source_section_number": src_sec, "props": props}
        else:
            e["weight"] += weight

    @staticmethod
    def section_key(topic, num):
        """A szakasz-csomópont kulcsa ``section:<téma>:<szakasz>`` alakban."""
        return f"section:{topic}:{num}"

    def add_concept(self, topic, law_id, label, origin, section, definition=None, scope=None):
        """Felvesz egy fogalmat a forrásával (eredet, szakasz, meghatározás, hatókör).

        A túl rövid, túl hosszú vagy csak számból álló címkét elveti; visszatérés: a kulcs vagy ``None``.
        """
        label = lx.normalize_label(label)
        if len(label) < 2 or len(label.split()) > 12 or label.isdigit():
            return None
        key = lx.concept_key(topic, label)
        if key.endswith(":"):
            return None
        n = self.node(key, "concept", label, law_id=law_id)
        props = n["props"]
        props.setdefault("origins", [])
        if origin not in props["origins"]:
            props["origins"].append(origin)
        props.setdefault("scopes", [])
        sc = scope or ("law" if origin in ("definition", "title", "chapter_title") else None)
        if sc and sc not in props["scopes"]:
            props["scopes"].append(sc)
        if definition:
            # prioritás: törvényi értelmező rendelkezés > hatókörös definíció > rövidítés
            rank = {"definition": 0, "scoped_definition": 1, "abbreviation": 2}.get(origin, 3)
            if rank < props.get("definition_rank", 9):
                props.update(definition=definition[:MAX_DEFINITION_CHARS], definition_rank=rank, definition_section=section, definition_scope=scope)
        return key

    def build(self, sections, citations=()):
        """A teljes gráf felépítése, rögzített sorrendben.

        Szerkezet, fogalmak, tulajdonnevek, említések, együttes előfordulás, mintaalapú kapcsolatok, meghatározásbeli
        fogalmak, azonos kifejezések, hivatkozások, számszerű tények. Visszatérés: ``self``.
        """
        by_law = defaultdict(list)
        for s in sections:
            by_law[s["topic"]].append(s)

        for topic, secs in by_law.items():
            self._structure(topic, secs)
            self._concepts(topic, secs)

        self._proper_nouns(by_law)
        self._mentions(by_law)
        self._cooccurrence(by_law)
        self._relations(by_law)
        self._defined_using()
        self._same_term()
        self._citations(sections, citations)
        self._amounts(by_law)
        return self

    def _structure(self, topic, secs):
        """Törvény, rész, fejezet és szakasz csomópontok, valamint a köztük futó ``PART_OF`` élek."""
        law_id, name = secs[0]["law_id"], secs[0]["short_name"]
        law_key = f"law:{topic}"
        self.node(law_key, "law", name, law_id=law_id)
        for s in secs:
            parent = law_key
            if s.get("part"):
                pk = f"part:{topic}:{s['part']}"
                self.node(pk, "part", s["part"], law_id=law_id)
                self.edge(pk, law_key, "PART_OF", "structure")
                parent = pk
            if s.get("chapter"):
                ck = f"chapter:{topic}:{s['chapter']}"
                label = f"{s['chapter']} {s.get('chapter_title') or ''}".strip()
                self.node(ck, "chapter", label, law_id=law_id)
                self.edge(ck, parent, "PART_OF", "structure")
                parent = ck
            sk = self.section_key(topic, s["section_number"])
            self.node(sk, "section", f"{name} {s['section_number']}", law_id=law_id,
                      section_number=s["section_number"], chars=len(s["content"] or ""),
                      version_id=s.get("version_id"),
                      valid_from=str(s["valid_from"]) if s.get("valid_from") else None,
                      definition_section=lx.is_definition_section(s["content"] or "") or None)
            self.edge(sk, parent, "PART_OF", "structure")
            # a fejezetcím
            ct = (s.get("chapter_title") or "").strip()
            if ct and "rendelkezés" not in ct.casefold() and ct.casefold() not in lx.GENERIC_TITLES:
                label = ct[:1].upper() + ct[1:].lower() if ct.isupper() else ct
                ck = self.add_concept(topic, law_id, label, "chapter_title", s["section_number"])
                if ck:
                    self.edge(sk, ck, "ABOUT", "structure", weight=CHAPTER_ABOUT_WEIGHT, source=(law_id, s["section_number"]), level="chapter")

    def _concepts(self, topic, secs):
        """Fogalmak a meghatározásokból, a rövidítésekből és a szakaszcímekből.

        Élek: ``DEFINES`` (szakasz -> fogalom vagy külső jogszabály) és ``ABOUT`` (szakasz -> címbeli fogalom; az örökölt
        cím fél súllyal).
        """
        law_id = secs[0]["law_id"]
        for s in secs:
            text, num = s["content"] or "", s["section_number"]
            sk = self.section_key(topic, num)
            src = (law_id, num)

            if lx.is_definition_section(text):
                head = text[:120].casefold()
                scope = next((v for w, v in lx.SCOPE_WORDS.items() if f"{w} alkalmazásában" in head), "law")
                for d in lx.extract_numbered_definitions(text):
                    ck = self.add_concept(topic, law_id, d["term"], "definition", num, d["definition"], scope)
                    if ck:
                        self.edge(sk, ck, "DEFINES", "regex", evidence=d["definition"], source=src, scope=scope, number=d["number"])
            else:
                for d in lx.extract_scoped_definitions(text):
                    ck = self.add_concept(topic, law_id, d["term"], "scoped_definition", num, d["definition"], d["scope"])
                    if ck:
                        self.edge(sk, ck, "DEFINES", "regex", evidence=d["definition"], source=src, scope=d["scope"])

            for a in lx.extract_abbreviations(text):
                if a["kind"] == "external_act":
                    ak = "act:" + " ".join(lx.term_stems(a["term"]))
                    self.node(ak, "external_act", a["term"], antecedent=a["antecedent"][:300])
                    self.edge(sk, ak, "DEFINES", "regex", evidence=a["antecedent"], source=src, kind="abbreviation")
                else:
                    ck = self.add_concept(topic, law_id, a["term"], "abbreviation", num, a["antecedent"], a["scope"])
                    if ck:
                        self.edge(sk, ck, "DEFINES", "regex", evidence=a["antecedent"], source=src, scope=a["scope"], kind="abbreviation")

        titles = lx.propagate_titles([(s["section_number"], s.get("chapter"), s.get("section_title")) for s in secs])
        for s in secs:
            t = titles.get(s["section_number"])
            if not t:
                continue
            title, inherited = t
            ck = self.add_concept(topic, law_id, title, "title", s["section_number"])
            if ck:
                self.edge(self.section_key(topic, s["section_number"]), ck, "ABOUT", "structure",
                          weight=0.5 if inherited else 1.0, source=(law_id, s["section_number"]),
                          inherited=inherited)

    def _proper_nouns(self, by_law):
        """Megjelöli a tulajdonnév-jellegű fogalmakat; ezek csak nagy kezdőbetűvel illeszkednek."""
        for topic, secs in by_law.items():
            items = lx.law_wide_concepts(self.nodes, topic)
            for k, (upper, total) in lx.proper_noun_concepts(items, (s["content"] for s in secs)).items():
                self.nodes[k]["props"].update(case_sensitive=True, upper_mid_sentence=[upper, total])

    def _mentions(self, by_law):
        """``MENTIONS`` (fogalom) és ``REFERS_TO`` (külső jogszabály) élek a szakaszszövegekből.

        Közben kiszámolja a fogalmak dokumentumgyakoriságát (df) és idf-jét, valamint a szakaszszámot törvényenként.
        """
        self._matchers = {t: kc.matcher_for(self.nodes, t) for t in by_law}
        df = Counter()
        n_docs = defaultdict(int)
        for topic, secs in by_law.items():
            matcher = self._matchers[topic]
            for s in secs:
                n_docs[topic] += 1
                found = matcher.find(s["content"] or "")
                sk = self.section_key(topic, s["section_number"])
                for ck, cnt in found.items():
                    etype = "REFERS_TO" if ck.startswith("act:") else "MENTIONS"
                    self.edge(sk, ck, etype, "lexicon", weight=float(cnt), source=(s["law_id"], s["section_number"]))
                    df[ck] += 1
        self.n_sections = dict(n_docs)
        for k, n in self.nodes.items():
            if n["type"] in ("concept", "external_act"):
                topic = lx.key_topic(k) if n["type"] == "concept" else None
                docs = n_docs[topic] if topic else sum(n_docs.values())
                n["props"]["df"] = df.get(k, 0)
                n["props"]["idf"] = round(lx.idf(df.get(k, 0), docs), 4)

    def _relations(self, by_law):
        """Mintaalapú fogalom–fogalom kapcsolatok, ugyanazzal az illesztővel, mint a ``MENTIONS``.

        Minden eseményt megőriz a riporthoz; élként csak a vak mintán ellenőrzött kapcsolat kerül be (``verified_by``).
        """
        self.pattern_events = []
        for topic, secs in by_law.items():
            matcher = self._matchers[topic]
            for s in secs:
                for ev in kp.extract(s["content"] or "", matcher, MAX_EVIDENCE_CHARS):
                    ev.update(topic=topic, section_number=s["section_number"])
                    self.pattern_events.append(ev)
                    if ev["status"] != "ok":
                        continue
                    verified_by = self.verified.get((ev["type"], ev["src"], ev["dst"], ev["evidence"]))
                    ev["in_graph"] = verified_by is not None
                    if ev["in_graph"]:
                        self.edge(ev["src"], ev["dst"], ev["type"], "regex", evidence=ev["evidence"],
                                  source=(s["law_id"], s["section_number"]), pattern=ev["pattern"],
                                  pattern_version=kp.PATTERN_VERSION, path=ev["path"],
                                  verified_by=verified_by)

    def _cooccurrence(self, by_law):
        """``RELATED`` élek: két fogalom ugyanabban az elemzési egységben (PMI-súllyal, szűrve)."""
        sections = [s for topic in sorted(by_law) for s in by_law[topic]]
        df = {k: n["props"].get("df", 0) for k, n in self.nodes.items() if n["type"] == "concept"}
        edges, self.cooc_report = kc.extract(sections, self._matchers, df, self.n_sections, MAX_EVIDENCE_CHARS)
        self.cooc_edges = edges
        for e in edges:
            self.edge(e["src"], e["dst"], "RELATED", "cooccurrence", weight=e["pmi"], evidence=e["evidence"],
                      source=(e["law_id"], e["section_number"]), **kc.edge_props(e))

    def _defined_using(self):
        """``DEFINED_USING`` élek: a fogalom elsődleges meghatározásában említett más fogalmak."""
        for k, n in list(self.nodes.items()):
            d = n["props"].get("definition")
            if n["type"] != "concept" or not d or n["props"].get("definition_rank", 9) > 1:
                continue
            topic = lx.key_topic(k)
            for other, _cnt in self._matchers[topic].find(d).items():
                if other != k and not other.startswith("act:"):
                    self.edge(k, other, "DEFINED_USING", "lexicon", source=(n["law_id"], n["props"].get("definition_section")))

    def _same_term(self):
        """``SAME_TERM`` élek az azonos szótövű fogalmak között (pl. ugyanaz a kifejezés a két törvényben)."""
        by_stem = defaultdict(list)
        for k, n in self.nodes.items():
            if n["type"] == "concept":
                by_stem[k.split(":", 2)[2]].append(k)
        for keys in by_stem.values():
            keys = sorted(keys)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    self.edge(keys[i], keys[j], "SAME_TERM", "lexicon")

    def _citations(self, sections, citations):
        """``CITES`` élek a hivatkozási táblából, a hivatkozott bekezdésekkel és pontokkal.

        A gráfon kívüli végpontú (lógó) hivatkozás kimarad; a számukat a ``dangling_citations`` tárolja.
        """
        topic_of = {s["law_id"]: s["topic"] for s in sections}
        content = {(s["law_id"], s["section_number"]): s["content"] or "" for s in sections}
        missing = 0
        for law_id, src, dst_law, dst, cnt in citations:
            sk = self.section_key(topic_of.get(law_id), src)
            dk = self.section_key(topic_of.get(dst_law), dst)
            if sk not in self.nodes or dk not in self.nodes:
                missing += 1          # dangling él (J6): a KG-be nem kerül be
                continue
            # a hivatkozott bekezdés/pont a forrásszakasz szövegéből
            targets = lx.citation_targets(content.get((law_id, src), ""), dst, topic_of.get(law_id), topic_of.get(dst_law))
            self.edge(sk, dk, "CITES", "citation", weight=float(cnt), source=(law_id, src), **({"targets": targets} if targets else {}))
        self.dangling_citations = missing

    def _amounts(self, by_law):
        """Számszerű tények: ``STATES_AMOUNT`` (szakasz -> összeg) és ``AMOUNT_OF`` (összeg -> fogalom) élek.

        Az összeghez a mondatában szereplő, elég specifikus (``AMOUNT_CONCEPT_MIN_IDF``) fogalmak kapcsolódnak, legfeljebb 8.
        """
        for topic, secs in by_law.items():
            matcher = self._matchers[topic]
            for s in secs:
                sk = self.section_key(topic, s["section_number"])
                for a in lx.extract_amounts(s["content"] or ""):
                    ak = f"amount:{a['kind']}:{a['value']}"
                    self.node(ak, "amount", a["label"], kind=a["kind"], value=a["value"])
                    linked = sorted(ck for ck in matcher.find(a["sentence"])
                                    if not ck.startswith("act:")
                                    and self.nodes[ck]["props"].get("idf", 0) >= AMOUNT_CONCEPT_MIN_IDF)
                    self.edge(sk, ak, "STATES_AMOUNT", "regex", evidence=a["sentence"], source=(s["law_id"], s["section_number"]), concepts=linked[:8])
                    for ck in linked[:8]:
                        self.edge(ak, ck, "AMOUNT_OF", "lexicon", evidence=a["sentence"], source=(s["law_id"], s["section_number"]))

    def stats(self):
        """A gráf statisztikája: csomópont- és éltípusok, fogalom-eredetek, lefedettség."""
        nt = Counter(n["type"] for n in self.nodes.values())
        et = Counter(f"{e['type']}/{e['method']}" for e in self.edges.values())
        origins = Counter(o for n in self.nodes.values() if n["type"] == "concept" for o in n["props"].get("origins", []))
        with_def = sum(1 for n in self.nodes.values() if n["type"] == "concept" and n["props"].get("definition"))
        sections = [k for k, n in self.nodes.items() if n["type"] == "section"]
        mentioned = {e["src"] for e in self.edges.values() if e["type"] in ("MENTIONS", "ABOUT", "DEFINES")}
        return {
            "nodes": dict(sorted(nt.items())), "edges": dict(sorted(et.items())),
            "concept_origins": dict(origins), "concepts_with_definition": with_def,
            "sections_with_concept": sum(1 for s in sections if s in mentioned),
            "sections_total": len(sections),
            "dangling_citations": self.dangling_citations,
            "patterns": kp.summarize(self.pattern_events),
            "cooccurrence": self.cooc_report,
        }

def embedding_model():
    """A fogalom-embedding modellje (ugyanaz, mint a chunkoké)."""
    import rag
    return rag.EMBEDDING_MODEL

def embed_concepts(builder, device=None):
    """A fogalmak embeddingje ``passage: címke: definíció`` szöveggel; visszatérés: ``{kulcs: vektor}``."""
    import torch
    from sentence_transformers import SentenceTransformer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    keys, texts = [], []
    for k, n in sorted(builder.nodes.items()):
        if n["type"] != "concept":
            continue
        d = n["props"].get("definition") or ""
        texts.append(f"passage: {n['label']}: {d[:600]}" if d else f"passage: {n['label']}")
        keys.append(k)
    print(f"Fogalom-embedding: {len(texts)} szöveg, {embedding_model()} ({device})")
    import rag
    model = SentenceTransformer(embedding_model(), device=device, revision=rag.MODEL_REVISIONS.get(embedding_model()))
    vecs = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return dict(zip(keys, (v.tolist() for v in vecs)))

def write_db(conn, builder, snapshot_date, params, embeddings):
    """Kiírja a gráfot egy új ``kg_runs`` futásba (``building`` -> ``ready``), és visszaadja a futás azonosítóját."""
    from psycopg2.extras import execute_values, Json
    cur = conn.cursor()
    cur.execute("""INSERT INTO kg_runs (snapshot_date, builder_version, params, status)
                   VALUES (%s, %s, %s, 'building') RETURNING id;""",
                (snapshot_date, BUILDER_VERSION, Json(params)))
    run_id = cur.fetchone()[0]

    node_rows = []
    for k, n in sorted(builder.nodes.items()):
        emb = embeddings.get(k)
        node_rows.append((run_id, n["type"], k, n["label"], n["law_id"], n["section_number"], Json(n["props"]), str(emb) if emb else None))
    ids = execute_values(cur, """
        INSERT INTO kg_nodes (run_id, node_type, node_key, label, law_id, section_number, properties, embedding)
        VALUES %s RETURNING node_key, id;""", node_rows,
        template="(%s, %s, %s, %s, %s, %s, %s, %s::vector)", fetch=True, page_size=500)
    id_of = dict(ids)

    edge_rows = [(run_id, id_of[e["src"]], id_of[e["dst"]], e["type"], e["method"], e["weight"],
                  e["evidence"], e["source_law_id"], e["source_section_number"], Json(e["props"]))
                 for _k, e in sorted(builder.edges.items())]
    execute_values(cur, """
        INSERT INTO kg_edges (run_id, src_node_id, dst_node_id, edge_type, method, weight, evidence,
                              source_law_id, source_section_number, properties)
        VALUES %s;""", edge_rows, page_size=1000)

    stats = builder.stats()
    cur.execute("UPDATE kg_runs SET status = 'ready', finished_at = now(), stats = %s WHERE id = %s;", (Json(stats), run_id))
    conn.commit()
    cur.close()
    return run_id

def _print_report(builder):
    """Kiírja a gráf statisztikáját és a leggyakrabban említett fogalmakat."""
    st = builder.stats()
    print(json.dumps(st, ensure_ascii=False, indent=2))
    concepts = [n for n in builder.nodes.values() if n["type"] == "concept"]
    top = sorted(concepts, key=lambda n: (-n["props"].get("df", 0), n["key"]))[:15]
    print("\nLeggyakrabban említett fogalmak (df):")
    for n in top:
        print(f"  {n['props'].get('df', 0):4d}  {n['label']}  [{', '.join(n['props'].get('origins', []))}]")
    print("\nNagybetűvel illesztett (tulajdonnév-jellegű) fogalmak:")
    for n in sorted((c for c in concepts if c["props"].get("case_sensitive")), key=lambda n: n["key"]):
        print(f"  {n['key']}  nagybetűs/összes a mondat belsejében: {n['props']['upper_mid_sentence']}")
    print("\nMinta definíciók:")
    for n in [c for c in concepts if c["props"].get("definition_rank") == 0][:5]:
        print(f"  {n['label']}: {n['props']['definition'][:110]}...")
    _print_patterns(builder, st["patterns"])
    _print_cooccurrence(builder)

def _print_patterns(builder, summary):
    """Kiírja a mintaalapú kapcsolatok összesítését: mintánként elfogadott, élként felvett és elutasított."""
    events = builder.pattern_events
    print(f"\nMintaalapú kapcsolatok ({kp.PATTERN_VERSION}; a gráfba csak az ellenőrzött élek kerülnek):")
    print(f"  {'minta':<14} {'típus':<14} {'mondat':>6} {'ok':>5} {'él':>5}  eldobva okonként")
    for name, p in summary.items():
        rej = ", ".join(f"{r}={n}" for r, n in sorted(p["rejected"].items(), key=lambda x: (-x[1], x[0])))
        print(f"  {name:<14} {p['type']:<14} {p['sentences']:>6} {p['ok']:>5} {p['edges']:>5}  {rej}")
    by_type = Counter()
    for p in summary.values():
        by_type[p["type"]] += p["edges"]
    print("  élek típusonként: " + ", ".join(f"{t}={n}" for t, n in sorted(by_type.items())))

    label = lambda key: builder.nodes[key]["label"]
    in_graph = [e for e in events if e.get("in_graph")]
    matched = {(e["type"], e["src"], e["dst"], e["evidence"]) for e in in_graph}
    print(f"  a gráfba kerül: {len(in_graph)} él (ellenőrzött lista: {len(builder.verified)} R él, ebből a "
          f"{kp.PATTERN_VERSION} kinyeri: {len(matched & set(builder.verified))})")
    for e in sorted(in_graph, key=lambda e: (e["topic"], lx.section_sort_key(e["section_number"]), e["type"])):
        print(f"    {label(e['src'])} —{e['type']}→ {label(e['dst'])}   [{e['topic']} {e['section_number']} "
              f"{e['path']}; {builder.verified[(e['type'], e['src'], e['dst'], e['evidence'])]}]")

def _print_cooccurrence(builder, top=15):
    """Kiírja az együttes előfordulási réteg szűrési lépcsőit, a PMI-eloszlást és a legerősebb éleket."""
    import statistics
    rep = builder.cooc_report
    edges = builder.cooc_edges
    label = lambda key: builder.nodes[key]["label"]
    print(f"\nEgyüttes előfordulási réteg ({kc.COOC_VERSION}): {rep['units']} egység, {rep['concepts_in_units']} fogalom szerepel egységben")
    print("  jelölt párok és szűrők:")
    names = {"candidates": "jelölt pár", "min_count": f"count >= {kc.MIN_COUNT}", "pmi_positive": "pmi > 0",
             "hub": f"hub-kizárás (df/szakasz > {kc.HUB_MAX_DF_RATIO})",
             "weight_pct": f"alsó {kc.MIN_EDGE_WEIGHT_PCT}% PMI kiesik"}
    for name, n in rep["stages"].items():
        print(f"    {names[name]:<38} {n:>6}")
    print(f"  percentilis-küszöb: {rep['weight_pct_threshold']:.3e}")
    print(f"  kizárt hubok ({len(rep['hubs_removed'])}): " + ", ".join(
        f"{label(h)} [{builder.nodes[h]['props'].get('df', 0)}/{builder.n_sections[h.split(':')[1]]}]"
        for h in rep["hubs_removed"]))
    by_topic = Counter(e["topic"] for e in edges)
    print("  RELATED élek törvényenként: " + ", ".join(f"{t}={n}" for t, n in sorted(by_topic.items())))

    deg = Counter()
    for e in edges:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    concepts = sorted(key for key, n in builder.nodes.items() if n["type"] == "concept")
    with_edge = [deg[c] for c in concepts if deg[c]]
    if with_edge:
        print(f"  RELATED-fokszám (éllel rendelkező fogalmak, n={len(with_edge)}): min {min(with_edge)} / "
              f"medián {statistics.median(with_edge)} / max {max(with_edge)}")
    print(f"  RELATED él nélküli fogalom: {len(concepts) - len(with_edge)} / {len(concepts)}")
    print("  legnagyobb fokszámú fogalmak: " + ", ".join(f"{label(c)} ({d})" for c, d in sorted(deg.items(), key=lambda x: (-x[1], x[0]))[:10]))

    print(f"\n  Top {top} él PMI szerint:")
    for e in sorted(edges, key=lambda e: (-e["pmi"], e["src"], e["dst"]))[:top]:
        print(f"    {label(e['src'])} — {label(e['dst'])}   pmi={e['pmi']:.3e} count={e['count']} "
              f"[{e['topic']} {e['section_number']} {e['path']}; {len(e['sections'])} szakasz]")
        print(f"      „{e['evidence']}”")

def main():
    """Parancssor: tudásgráf építése a mai vagy a ``--date`` napra, fogalom-embeddinggel, új ``kg_runs`` futásként."""
    ap = argparse.ArgumentParser(description="Hibrid tudásgráf")
    ap.add_argument("--date", default=None, help="hatályállapot (YYYY-MM-DD), alapértelmezés: ma")
    ap.add_argument("--no-embed", action="store_true", help="fogalom-embedding nélkül")
    args = ap.parse_args()

    snapshot = datetime.date.fromisoformat(args.date) if args.date else datetime.date.today()

    import psycopg2
    conn = psycopg2.connect(DB_URL)
    cur = conn.cursor()
    sections = load_sections_db(cur, snapshot)
    citations = load_citations_db(cur, snapshot)

    print(f"Hatályállapot: {snapshot} | szakasz: {len(sections)} | hivatkozási él: {len(citations)}")

    builder = KGBuilder().build(sections, citations)
    _print_report(builder)

    cur.close()
    embeddings = {} if args.no_embed else embed_concepts(builder)
    params = {"snapshot_date": str(snapshot), "builder_version": BUILDER_VERSION,
              "amount_concept_min_idf": AMOUNT_CONCEPT_MIN_IDF, "embedding_model": embedding_model() if embeddings else None,
              "matcher": {"min_prefix": lx.ConceptMatcher.MIN_PREFIX, "max_extra": lx.ConceptMatcher.MAX_EXTRA,
                          "proper_min_share": lx.PROPER_MIN_SHARE, "proper_min_count": lx.PROPER_MIN_COUNT},
              "patterns": {"version": kp.PATTERN_VERSION, "max_role_tokens": kp.MAX_ROLE_TOKENS,
                           "verified_file": os.path.basename(VERIFIED_PATTERNS_FILE),
                           "verified_entries": len(builder.verified),
                           "verified_in_graph": sum(1 for e in builder.pattern_events if e.get("in_graph"))},
              "cooc_version": kc.COOC_VERSION, "cooccurrence": kc.params()}
    run_id = write_db(conn, builder, snapshot, params, embeddings)
    conn.close()
    print(f"\nKész: kg_runs.id = {run_id} (status = ready)")


if __name__ == "__main__":
    main()
