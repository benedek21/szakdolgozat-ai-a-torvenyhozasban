# Mintaalapú, determinisztikus fogalom–fogalom kapcsolatok a tudásgráfhoz (LLM nélkül).
# A jogszabályszöveg formulás: a mondatszerkezet adja a kapcsolat típusát és irányát.
# A minta szövegtartományokat (szerepeket) jelöl ki, a fogalmat a meglévő ConceptMatcher csak a
# tartományon belül keresi. Ha egy szerepben 0 vagy több egymással versengő fogalom van, nincs él:
# kis lefedettség, nagy pontosság. Új csomópont nem keletkezik.
# DB- és modellfüggetlen, önállóan tesztelhető:
#   docker compose run --rm embedder python /app/kg_patterns.py
#
# Minták és irányok (rögzítve a mérés előtt):
#   exempts        "X mentes az Y alól" / "Mentes az Y alól X"   → X —EXEMPTS→ Y        (X mentes Y alól)
#   determined_by  "az X alapja <névelő> Y"                       → X alapja —DETERMINED_BY→ Y
#   obligation     "X köteles Y-t ..."                            → Y —OBLIGATION_OF→ X  (Y az X kötelezettsége)
#   subtype        "X Y-nak minősül" / "Y-nak minősül X"          → X —SUBTYPE_OF→ Y
#   not_subtype    "X nem minősül Y-nak" / "nem minősül Y-nak X"  → Y —EXCLUDES→ X
#   except         "Y, kivéve X"                                  → Y —EXCLUDES→ X
# Az EXCLUDES iránya egységes: a forrás a tágabb kör, a cél nem tartozik alá (= kg_relations
# "excludes": "a második nem tartozik az első alá"). A "feltéve, hogy / ha" (REQUIRES) kimarad: túl laza.
#
# kgpat-v2 (a kgpat-v1 vak mintája után: 22/47 R, egyik típus sem érte el a 80%-ot):
#   - fej-szabály: a szerepbe csak a szerep főnévi szerkezetének feje kerülhet; ha a fogalom után a
#     tartományban további szerkezeti tag áll ("a befektetési arany értékesítése", "Közösségen belüli
#     fuvarozás"), a fogalom csak jelző, nincs él (not_head);
#   - a determined_by és az obligation minta kimarad: a valódi meghatározó (vámérték, árrés) és a
#     kötelezettség tárgya (adatot szolgáltatni) nem fogalom, zárt szókinccsel nem ábrázolható;
#   - a buildbe az ACCEPTED_TYPES típusai és a vak mintán egyenként R-t kapott élek
#     (kg_out/patterns_verified.tsv) kerülnek, a többi csak a riportban látszik.

import re

import kg_lexicon as lx

PATTERN_VERSION = "kgpat-v2"

# a vak mintán ≥ 80%-ot elért típusok; a kgpat-v1-ből egy sem (2026-11-03), a kgpat-v2-nek nincs független mintája
ACCEPTED_TYPES = frozenset()
DROPPED_PATTERNS = frozenset({"determined_by", "obligation"})

# a fogalom–fogalom kapcsolatok zárt szókincse (= kg_relations.RELATION_TYPES nagybetűvel);
# a felhasználási pontok (kg_rag, kg_analysis) erre szűrnek, nem a method-ra
RELATION_EDGE_TYPES = frozenset({"APPLIES_TO", "EXEMPTS", "EXCLUDES", "REQUIRES", "OBLIGATION_OF",
                                 "SUBTYPE_OF", "PART_OF", "DETERMINED_BY"})

MAX_ROLE_TOKENS = 12             # ennél hosszabb szereptartomány nem lesz él (a fogalom nem a fej)
EVIDENCE_CHARS = 320             # idézethossz; a kg_build és a kg_cooccur is ezt használja

REASONS = ("no_concept", "multi_concept", "not_head", "empty_span", "too_long", "negation",
           "negation_unclear", "not_nominal", "no_role", "condition", "same_concept")

_NEG = {"nem", "sem"}
_ARTICLES = {"a", "az", "egy"}
_DATIVE_RE = re.compile(r"(?:nak|nek)$")
# a fogalom utáni szó, amely a főnévi szerkezetet lezárja (mellérendelés, új tagmondat, határozó);
# minden más szó ("értékesítése", "belüli", "részére") azt jelzi, hogy a fogalom nem a fej
_HEAD_CLOSERS = {"és", "vagy", "illetve", "ill", "valamint", "továbbá", "sem", "is", "pedig", "egyaránt",
                 "abban", "akkor", "ha", "amennyiben", "feltéve", "kivéve", "azzal",
                 "aki", "akinek", "akik", "ami", "amit", "amely", "amelyet", "amelynek", "amelyek", "amelyre"}


# ---------------------------------------------------------------- tagolás

_PARA_RE = re.compile(r"(?:^|(?<=[.;:]\s))\(\d+[a-z]?\)\s(?!bekezdés)")
_SENT_RE = re.compile(r"\.\s+(?=[A-ZÁÉÍÓÖŐÚÜŰ])")
_ROMAN_RE = re.compile(r"[IVXLCDM]+")
_NO_SPLIT_ABBR = {"tv", "pl", "stb", "ill", "dr", "ún"}
# "a) pontja", "b) alpontja" hivatkozás, nem felsorolás
_ITEM_RE = re.compile(r"(?:(?<=[\s;:,])|^)([a-z]{1,2})\)\s(?!\s*(?:al)?pont)")
_DASH_RE = re.compile(r"\s[–—-]\s")
_BOUND_RE = re.compile(r"[,;:]\s")
_COND_RE = re.compile(r"\s*,?\s*(?:ha|amennyiben|hogy|akkor)\b")
_COLON_RE = re.compile(r"\s*:")

def _paren_ranges(text):
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
            if depth == 0:
                out.append((start, i + 1))
    if depth:
        out.append((start, len(text)))       # lezáratlan zárójel: a végéig maszk
    return out

def _inside(pos, ranges):
    return any(s <= pos < e for s, e in ranges)

def _paragraphs(text):
    marks = list(_PARA_RE.finditer(text))
    if not marks:
        return [("", text)]
    out = [("", text[:marks[0].start()])] if marks[0].start() > 0 else []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group(0).strip(), text[m.end():end]))
    return out

def sentences(text):
    """Mondatbontás jogi rövidítésekkel: "85. §", "XIII. Fejezet", "153/C.", "Vám tv." nem mondatvég."""
    parens = _paren_ranges(text)
    out, start = [], 0
    for m in _SENT_RE.finditer(text):
        if _inside(m.start(), parens):
            continue
        w = re.search(r"(\S*)$", text[start:m.start()]).group(1)
        if (w[-1:].isdigit() or _ROMAN_RE.fullmatch(w) or (len(w) == 1 and w.isupper())
                or w.casefold() in _NO_SPLIT_ABBR or re.search(r"/[A-Z]+$", w)):
            continue
        out.append(text[start:m.start() + 1])
        start = m.end()
    out.append(text[start:])
    return [s.strip() for s in out if s.strip()]

def _list_items(text, parent=None):
    # parent=None: a), b), c) …; parent="a": aa), ab) …; csak folytonos, legalább kételemű sorozat
    masked = _paren_ranges(text)
    items, expected = [], "a" if parent is None else parent + "a"
    for m in _ITEM_RE.finditer(text):
        letter = m.group(1)
        if _inside(m.start(), masked) or letter != expected:
            continue
        items.append(m)
        expected = letter[:-1] + chr(ord(letter[-1]) + 1)
    return items if len(items) >= 2 else []

def _unit(sent, para, letters, lead, body):
    return {"sent": sent, "path": " ".join([para] + [f"{x})" for x in letters]).strip(),
            "lead": lead, "body": body, "text": f"{lead} {body}" if lead else body,
            "junction": len(lead) + 1 if lead else 0}

def split_units(text):
    """Szakaszszöveg → elemzési egységek szövegsorrendben.

    A felsorolásos mondatnál ("Mentes az adó alól: a) …; b) …") a bevezető mondatrész (lead)
    minden pontra öröklődik; az egység szövege lead + pont, a junction a pont kezdete.
    """
    units, sent = [], 0
    for para, ptext in _paragraphs(text or ""):
        for s in sentences(ptext):
            s = s.rstrip(".").strip()
            items = _list_items(s)
            if not items:
                units.append(_unit(sent, para, [], "", s))
            lead = s[:items[0].start()].strip() if items else ""
            for i, it in enumerate(items):
                end = items[i + 1].start() if i + 1 < len(items) else len(s)
                body = s[it.end():end].strip().rstrip(";,").strip()
                subs = _list_items(body, parent=it.group(1))
                if not subs:
                    units.append(_unit(sent, para, [it.group(1)], lead, body))
                    continue
                sublead = f"{lead} {body[:subs[0].start()].strip()}".strip()
                for k, sb in enumerate(subs):
                    send = subs[k + 1].start() if k + 1 < len(subs) else len(body)
                    units.append(_unit(sent, para, [it.group(1), sb.group(1)], sublead,
                                       body[sb.end():send].strip().rstrip(";,").strip()))
            sent += 1
    return units


# ---------------------------------------------------------- szereptartományok

def _mask(text, junction):
    # zárójeles és "– … –" betoldás: a benne álló fogalom egyik szerephez sem tartozik;
    # a pár nélküli gondolatjel tagmondathatár
    parens = _paren_ranges(text)
    ranges, loose = list(parens), []
    segs = [(0, junction - 1), (junction, len(text))] if junction else [(0, len(text))]
    for lo, hi in segs:
        dashes = [m for m in _DASH_RE.finditer(text, lo, hi) if not _inside(m.start() + 1, parens)]
        for i in range(0, len(dashes) - 1, 2):
            ranges.append((dashes[i].start(), dashes[i + 1].end()))
        if len(dashes) % 2:
            loose.append((dashes[-1].start(), dashes[-1].end()))
    return sorted(ranges), loose

def _skip_colon(text, pos):
    m = _COLON_RE.match(text, pos)
    return m.end() if m else pos


class _Unit:
    def __init__(self, u, matcher):
        self.u = u
        t = self.text = u["text"]
        self.junction = u["junction"]
        self.masked, loose = _mask(t, self.junction)
        # a lead záró kettőspontja a felsorolást vezeti be, nem tagmondathatár
        lead = t[:self.junction - 1].rstrip() if self.junction else ""
        colon = len(lead) - 1 if lead.endswith(":") else None
        self.bounds = sorted([(m.start(), m.end()) for m in _BOUND_RE.finditer(t)
                              if m.start() != colon and not self.is_masked(m.start(), m.end())] + loose)
        self.matches = [(s, e, k) for s, e, k in matcher.find_spans(t)
                        if not k.startswith("act:") and not self.is_masked(s, e)]
        self.toks = [(m.start(), m.end(), m.group(0)) for m in lx.TOKEN_RE.finditer(t)
                     if not self.is_masked(m.start(), m.end())]

    def is_masked(self, s, e):
        return any(rs < e and s < re_ for rs, re_ in self.masked)

    def left_start(self, pos):
        seg = self.junction if self.junction and pos >= self.junction else 0
        return max([e for _s, e in self.bounds if e <= pos] + [seg])

    def right_end(self, pos):
        return min([s for s, _e in self.bounds if s >= pos] + [len(self.text)])

    def tokens_in(self, lo, hi):
        return [t for t in self.toks if lo <= t[0] and t[1] <= hi]

    def prev_word(self, pos, lo):
        prev = [t for t in self.toks if t[1] <= pos and t[0] >= lo]
        return prev[-1][2].casefold() if prev else ""

    def role(self, ranges):
        # pontosan egy fogalom a tartomány(ok)ban; a beágyazott találat ("postai szolgáltatás" az
        # "egyetemes postai szolgáltatás"-ban) nem versenyez
        toks = [t for lo, hi in ranges for t in self.tokens_in(lo, hi)]
        if not toks:
            return None, "empty_span"
        if len(toks) > MAX_ROLE_TOKENS:
            return None, "too_long"
        ms = [m for m in self.matches if any(lo <= m[0] and m[1] <= hi for lo, hi in ranges)]
        top = [m for m in ms if not any(o != m and o[0] <= m[0] and m[1] <= o[1] for o in ms)]
        keys = sorted({k for _s, _e, k in top})
        if not keys:
            return None, "no_concept"
        if len(keys) > 1:
            return None, "multi_concept"
        if not any(self.is_head(m[1], hi) for m in top for lo, hi in ranges if lo <= m[0] and m[1] <= hi):
            return None, "not_head"
        return (keys[0], min(m[0] for m in top), max(m[1] for m in top)), None

    def is_head(self, end, hi):
        # a fogalom a szerep főnévi szerkezetének feje: utána a tartományban nincs további szerkezeti tag
        nxt = [t for t in self.toks if t[0] >= end and t[1] <= hi][:1]
        return not nxt or nxt[0][2].casefold() in _HEAD_CLOSERS

    def ending_at(self, pos, lo):
        # a pos előtti utolsó szóval végződő leghosszabb fogalom ("az adó alapja", "Y-nak minősül")
        prev = [t for t in self.toks if t[1] <= pos and t[0] >= lo]
        if not prev:
            return None, "empty_span"
        end = prev[-1][1]
        ms = sorted(m for m in self.matches if m[1] == end and m[0] >= lo)
        if not ms:
            return None, "no_concept"
        return (ms[0][2], ms[0][0], ms[0][1]), None

    # --- minták: (status, role, type, src, dst, pattern, lo, hi)
    def _out(self, pattern, etype, src, dst, t0, t1):
        if src[0] == dst[0]:
            return ("same_concept", None, etype, None, None, pattern, t0, t1)
        return ("ok", None, etype, src[0], dst[0], pattern,
                min(t0, src[1], dst[1]), max(t1, src[2], dst[2]))

    @staticmethod
    def _rej(reason, role, etype, pattern, t0, t1):
        return (reason, role, etype, None, None, pattern, t0, t1)

    def exempts(self, m):
        t0, t1 = m.span()
        cs = self.left_start(t0)
        if self.prev_word(t0, cs) in _NEG:
            return self._rej("negation", None, "EXEMPTS", "exempts", t0, t1)
        y, why = self.role([m.span("y")])
        if not y:
            return self._rej(why, "dst", "EXEMPTS", "exempts", t0, t1)
        if self.tokens_in(cs, t0):                       # "X mentes az adó alól"
            x, why = self.role([(cs, t0)])
        else:                                            # "Mentes az adó alól[:] X"
            rs = _skip_colon(self.text, t1)
            x, why = self.role([(rs, self.right_end(rs))])
        if not x:
            return self._rej(why, "src", "EXEMPTS", "exempts", t0, t1)
        return self._out("exempts", "EXEMPTS", x, y, t0, t1)

    def determined_by(self, m):
        t0, t1 = m.span()
        x, why = self.ending_at(t1, self.left_start(t0))
        if not x:
            return self._rej(why, "src", "DETERMINED_BY", "determined_by", t0, t1)
        ce = self.right_end(t1)
        first = self.tokens_in(t1, ce)[:1]
        if not first or first[0][2].casefold() not in _ARTICLES:
            # "az adó alapja nem tartalmazza …", "az adó alapja után …": nem névszói állítmány
            return self._rej("not_nominal", "dst", "DETERMINED_BY", "determined_by", t0, t1)
        y, why = self.role([(t1, ce)])
        if not y:
            return self._rej(why, "dst", "DETERMINED_BY", "determined_by", t0, t1)
        return self._out("determined_by", "DETERMINED_BY", x, y, t0, t1)

    def obligation(self, m):
        t0, t1 = m.span()
        cs = self.left_start(t0)
        if self.prev_word(t0, cs) in _NEG:
            return self._rej("negation", None, "OBLIGATION_OF", "obligation", t0, t1)
        x, why = self.role([(cs, t0)])                   # a kötelezett
        if not x:
            return self._rej(why, "dst", "OBLIGATION_OF", "obligation", t0, t1)
        rs = _skip_colon(self.text, t1)
        y, why = self.role([(rs, self.right_end(rs))])   # a kötelezettség tárgya
        if not y:
            return self._rej(why, "src", "OBLIGATION_OF", "obligation", t0, t1)
        return self._out("obligation", "OBLIGATION_OF", y, x, t0, t1)

    def qualifies(self, m):
        t0, t1 = m.span()
        cs = self.left_start(t0)
        rs = _skip_colon(self.text, t1)
        ce = self.right_end(rs)
        neg = self.prev_word(t0, cs) in _NEG
        before = [t for t in self.toks if t[1] <= t0 and t[0] >= cs]
        if before and _DATIVE_RE.search(before[-1][2].casefold()):     # "X Y-nak minősül"
            y, why = self.ending_at(t0, cs)
            if y:
                neg = neg or self.prev_word(y[1], cs) in _NEG
                x_ranges = [(cs, y[1]), (rs, ce)]
        else:                                                         # "minősül Y-nak X"
            dat = [t for t in self.tokens_in(rs, ce) if _DATIVE_RE.search(t[2].casefold())][:1]
            if not dat:
                return self._rej("no_role", "dst", "EXCLUDES" if neg else "SUBTYPE_OF",
                                 "not_subtype" if neg else "subtype", t0, t1)
            y, why = self.ending_at(dat[0][1], rs)
            if y:
                x_ranges = [(cs, t0), (y[2], ce)]       # a minősül és Y közti szavak Y bővítményei
        etype, pattern = ("EXCLUDES", "not_subtype") if neg else ("SUBTYPE_OF", "subtype")
        if not y:
            return self._rej(why, "dst", etype, pattern, t0, t1)
        # a tagadás csak közvetlenül az ige vagy Y előtt egyértelmű; máshol ("nem pénzben megszerzett
        # bevételnek minősül") megfordíthatná a típust
        if not neg and any(t[2].casefold() in _NEG for t in self.tokens_in(cs, ce)):
            return self._rej("negation_unclear", None, etype, pattern, t0, t1)
        x, why = self.role(x_ranges)
        if not x:
            return self._rej(why, "src", etype, pattern, t0, t1)
        return self._out(pattern, etype, y, x, t0, t1) if neg else self._out(pattern, etype, x, y, t0, t1)

    def excepts(self, m):
        t0, t1 = m.span()
        if _COND_RE.match(self.text, t1):
            return self._rej("condition", None, "EXCLUDES", "except", t0, t1)
        y, why = self.ending_at(t0, self.left_start(t0))
        if not y:
            return self._rej(why, "src", "EXCLUDES", "except", t0, t1)
        x, why = self.role([(t1, self.right_end(t1))])
        if not x:
            return self._rej(why, "dst", "EXCLUDES", "except", t0, t1)
        return self._out("except", "EXCLUDES", y, x, t0, t1)


# minta-család → (metódus, trigger); a qualifies a tagadástól függően subtype / not_subtype
PATTERNS = (
    ("exempts", re.compile(r"\b[Mm]entes(?:ek)?\s+(?:az?\s+)?(?P<y>[^,;:()–]{1,60}?)\s+alól\b")),
    ("determined_by", re.compile(r"(?<!\w)\w*alapja\b")),
    ("obligation", re.compile(r"\b[Kk]öteles(?:ek)?\b")),
    ("qualifies", re.compile(r"\b[Mm]inősül(?:nek)?\b")),
    ("excepts", re.compile(r",\s+kivéve\b")),
)


def _window(text, lo, hi, limit):
    if len(text) <= limit:
        return text
    pad = max(0, (limit - (hi - lo)) // 2)
    a = max(0, lo - pad)
    b = min(len(text), a + limit)
    a = max(0, b - limit)
    s = text[a:b]
    if a > 0:
        s = "…" + s[1:]
    if b < len(text):
        s = s[:-1] + "…"
    return s


def extract(text, matcher, evidence_chars=EVIDENCE_CHARS, methods=None):
    """Egy szakasz szövegéből a mintaalapú kapcsolatok és az eldobott jelöltek, szövegsorrendben.

    methods: a futó minta-családok; alapértelmezés: a PATTERNS a DROPPED_PATTERNS nélkül.
    Vissza: események listája, mindegyik {"pattern", "type", "status", "role", "src", "dst",
    "sent", "path", "evidence"}; status = "ok" vagy az eldobás oka (REASONS).
    Az "ok" események (sent, type, src, dst) szerint egyediek.
    """
    active = [(m, rx) for m, rx in PATTERNS
              if (m in methods if methods is not None else m not in DROPPED_PATTERNS)]
    events, seen_trig, seen_rel = [], set(), set()
    for u in split_units(text):
        unit = _Unit(u, matcher)
        for method, rx in active:
            for m in rx.finditer(unit.text):
                t0, t1 = m.span()
                if unit.is_masked(t0, t1):
                    continue
                # a bevezető mondatrész mintája pontonként ismétlődik; csak akkor számít újra,
                # ha a szerepe a pontba is átnyúlik (a szöveg a tagmondat végéig eltér)
                ce = unit.right_end(_skip_colon(unit.text, t1))
                tk = (u["sent"], method, t0, unit.text[:max(ce, t1)])
                if tk in seen_trig:
                    continue
                seen_trig.add(tk)
                status, role, etype, src, dst, pattern, lo, hi = getattr(unit, method)(m)
                if status == "ok":
                    rk = (u["sent"], etype, src, dst)
                    if rk in seen_rel:
                        continue
                    seen_rel.add(rk)
                events.append({"pattern": pattern, "type": etype, "status": status, "role": role,
                               "src": src, "dst": dst, "sent": u["sent"], "path": u["path"],
                               "evidence": _window(unit.text, lo, hi, evidence_chars)})
    return events


def summarize(events):
    """Mintánként: illeszkedő mondatok, "ok" jelöltek, egyedi élek, eldobott jelöltek okonként.

    events: az extract() eseményei "topic" és "section_number" kulccsal kiegészítve.
    Egyedi él = (src, dst, type, forrásszakasz), ahogy a kg_build az élt kulcsolja.
    """
    out = {}
    for ev in events:
        p = out.setdefault(ev["pattern"], {"type": ev["type"], "sentences": set(), "ok": 0,
                                           "edges": set(), "rejected": {}})
        p["sentences"].add((ev["topic"], ev["section_number"], ev["sent"]))
        if ev["status"] == "ok":
            p["ok"] += 1
            p["edges"].add((ev["src"], ev["dst"], ev["type"], ev["topic"], ev["section_number"]))
        else:
            p["rejected"][ev["status"]] = p["rejected"].get(ev["status"], 0) + 1
    return {name: {"type": p["type"], "sentences": len(p["sentences"]), "ok": p["ok"],
                   "edges": len(p["edges"]), "rejected": dict(sorted(p["rejected"].items()))}
            for name, p in sorted(out.items())}


# ---------------------------------------------------------------- önteszt

def _self_test():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'OK ' if cond else 'HIBA'} {name}")
        ok &= bool(cond)

    sents = sentences("Az adó a 85. § (3) bekezdése szerint a XIII. Fejezet és a 153/C. § alapján a Vám tv. "
                      "Szabályai szerint jár. A második mondat 2024. január 1. Napján indul. Harmadik.")
    check("mondatbontás: §, római szám, /C, tv., dátum", len(sents) == 3 and sents[2] == "Harmadik.")

    units = split_units("(1) Mentes az adó alól: a) az egyetemes postai szolgáltatás nyújtása; b) a temetkezési "
                        "szolgáltatás, kivéve a sírkő értékesítését. (2) Az (1) bekezdés a) pontja szerinti "
                        "szolgáltatás a 85. § (3) bekezdése alapján is mentes. Az adóalany köteles számlát kibocsátani.")
    check("egységek: bekezdés, pont, öröklött lead",
          [u["path"] for u in units] == ["(1) a)", "(1) b)", "(2)", "(2)"]
          and units[1]["text"].startswith("Mentes az adó alól: a temetkezési")
          and units[2]["text"].endswith("is mentes"))
    sub = split_units("Adóalany: a) aki X: aa) az első, ab) a második; b) más.")
    check("egységek: alpont", [u["path"] for u in sub] == ["a) aa)", "a) ab)", "b)"]
          and sub[0]["lead"] == "Adóalany: aki X:")

    mt = lx.ConceptMatcher([
        ("adó", "adó"), ("eps", "egyetemes postai szolgáltatás"), ("ps", "postai szolgáltatás"),
        ("tsz", "temetkezési szolgáltatás"), ("sir", "sírkő"), ("aa", "adóalany"), ("szla", "számla"),
        ("aal", "adó alapja"), ("ell", "ellenérték"), ("szny", "szolgáltatásnyújtás"),
        ("ib", "ingatlan bérbeadása"), ("ing", "ingatlan"), ("bev", "bevétel"), ("utv", "utalvány"),
        ("kk", "kamatkedvezmény"), ("act:vam", "Vám tv.")])

    every = [m for m, _rx in PATTERNS]

    def rels(text, methods=None):
        return [(e["src"], e["type"], e["dst"]) for e in extract(text, mt, methods=methods) if e["status"] == "ok"]

    def reasons(text, methods=None):
        return [(e["pattern"], e["status"]) for e in extract(text, mt, methods=methods) if e["status"] != "ok"]

    text = ("(1) Mentes az adó alól: a) az egyetemes postai szolgáltatás nyújtása; b) a temetkezési "
            "szolgáltatás, kivéve a sírkő értékesítését.")
    check("exempts: felsorolás, a fej a fogalom", rels(text) == [("tsz", "EXEMPTS", "adó")])
    check("fej-szabály: a fogalom csak jelző (nyújtása, értékesítését)",
          reasons(text) == [("exempts", "not_head"), ("except", "not_head")])
    check("except: Y, kivéve X", rels("A temetkezési szolgáltatás, kivéve a sírkő, mentes az adó alól.")
          == [("tsz", "EXCLUDES", "sir")])
    check("fej-szabály: lezáró szó után fej marad",
          rels("Mentes az adó alól: a) az utalvány abban az esetben, ha a sírkő …; b) a kamatkedvezmény is.")
          == [("utv", "EXEMPTS", "adó"), ("kk", "EXEMPTS", "adó")])
    check("fej-szabály: határozós szerkezet nem fej",
          reasons("Az adóalany részére történő értékesítés mentes az adó alól.") == [("exempts", "not_head")])
    check("exempts: X mentes az adó alól", rels("Az utalvány mentes az adó alól.") == [("utv", "EXEMPTS", "adó")])
    check("exempts: tagadás", reasons("Az utalvány nem mentes az adó alól.") == [("exempts", "negation")])
    check("exempts: versengő fogalmak",
          reasons("Mentes az adó alól a sírkő és az utalvány értékesítése.") == [("exempts", "multi_concept")])

    check("v2: a determined_by és az obligation alapból nem fut",
          extract("Az adóalany köteles számlát kibocsátani. Az adó alapja az ellenérték.", mt) == [])
    check("determined_by (csak kérésre): betoldás átugrása",
          rels("Termék értékesítése esetében az adó alapja – ha e törvény másként nem rendelkezik – a pénzben "
               "kifejezett ellenérték, amelyet a jogosult kap.", every) == [("aal", "DETERMINED_BY", "ell")])
    check("determined_by (csak kérésre): nem névszói állítmány",
          reasons("Az adó alapja nem tartalmazza az adót.", every) == [("determined_by", "not_nominal")])
    check("obligation (csak kérésre): a tárgy cselekvés, a fogalom nem fej",
          reasons("Az adóalany köteles számlát kibocsátani.", every) == [("obligation", "not_head")])
    check("obligation (csak kérésre): tagadás",
          reasons("Az adóalany nem köteles számlát kibocsátani.", every) == [("obligation", "negation")])
    lead_only = extract("Az adóalany köteles számlát kibocsátani, ha: a) az első; b) a második.", mt, methods=every)
    check("a lead-minta egyszer számít", len(lead_only) == 1)

    check("subtype: X Y-nak minősül",
          rels("Az ingatlan bérbeadása szolgáltatásnyújtásnak minősül.") == [("ib", "SUBTYPE_OF", "szny")])
    check("not_subtype: nem minősül Y-nak X",
          rels("Nem minősül szolgáltatásnyújtásnak az ingatlan bérbeadása.") == [("szny", "EXCLUDES", "ib")])
    check("subtype: felsorolás, Y a lead-ben",
          rels("Bevételnek minősül különösen a) az utalvány; b) a kamatkedvezmény.")
          == [("utv", "SUBTYPE_OF", "bev"), ("kk", "SUBTYPE_OF", "bev")])
    check("subtype: nem egyértelmű tagadás",
          reasons("Nem pénzben megszerzett bevételnek minősül az utalvány.") == [("subtype", "negation_unclear")])
    check("subtype: definíciós szerkezet nem él",
          rels("Adóalanynak az minősül, aki gazdasági tevékenységet folytat.") == [])

    check("except: kivéve, ha = feltétel",
          reasons("Az utalvány mentes az adó alól, kivéve, ha az adóalany kéri.") == [("except", "condition")])
    check("külső jogszabály nem fogalom", rels("A Vám tv. szerinti utalvány mentes az adó alól.")
          == [("utv", "EXEMPTS", "adó")])

    try:
        import kg_relations
        check("RELATION_EDGE_TYPES = kg_relations zárt szókincse",
              RELATION_EDGE_TYPES == {t.upper() for t in kg_relations.RELATION_TYPES})
    except ImportError as exc:
        print(f"  --  kg_relations nem importálható ({exc}), a szókincs-egyezés nem ellenőrzött")

    print("kg_patterns önteszt:", "OK" if ok else "HIBA")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
