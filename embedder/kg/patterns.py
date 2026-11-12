# Mintaalapú fogalom–fogalom kapcsolatok a tudásgráfhoz
# A jogszabályszöveg formulás: a mondatszerkezet adja a kapcsolat típusát és irányát.
# A minta szövegtartományokat jelöl ki, a fogalmat a meglévő ConceptMatcher csak a tartományon belül keresi.
#
# Minták és irányok:
#   exempts        "X mentes az Y alól" / "Mentes az Y alól X"   → X -EXEMPTS-> Y
#   subtype        "X Y-nak minősül" / "Y-nak minősül X"          → X -SUBTYPE_OF> Y
#   not_subtype    "X nem minősül Y-nak" / "nem minősül Y-nak X"  → Y -EXCLUDES-> X
#   except         "Y, kivéve X"                                  → Y -EXCLUDES-> X
# Az EXCLUDES iránya egységes: a forrás a tágabb kör, a cél nem tartozik alá.
# Fej-szabály: a szerepbe csak a szerep főnévi szerkezetének feje kerülhet

import re

from kg import lexicon as lx

PATTERN_VERSION = "kgpat-v2"

# a típusos fogalom–fogalom élek típusai
RELATION_EDGE_TYPES = frozenset({"EXEMPTS", "SUBTYPE_OF", "EXCLUDES"})

MAX_ROLE_TOKENS = 12             # ennél hosszabb szereptartomány nem lesz él
EVIDENCE_CHARS = 320             # idézethossz

_NEG = {"nem", "sem"}
_DATIVE_RE = re.compile(r"(?:nak|nek)$")
# a fogalom utáni szó, amely a főnévi szerkezetet lezárja
# minden más szó azt jelzi, hogy a fogalom nem a fej
_HEAD_CLOSERS = {"és", "vagy", "illetve", "ill", "valamint", "továbbá", "sem", "is", "pedig", "egyaránt",
                 "abban", "akkor", "ha", "amennyiben", "feltéve", "kivéve", "azzal",
                 "aki", "akinek", "akik", "ami", "amit", "amely", "amelyet", "amelynek", "amelyek", "amelyre"}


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
    """A legkülső zárójelpárok tartományai ``(kezdet, vég)`` alakban."""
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
        out.append((start, len(text)))       # lezáratlan zárójel a végéig maszk
    return out

def _inside(pos, ranges):
    """Igaz, ha a pozíció valamelyik tartományba esik."""
    return any(s <= pos < e for s, e in ranges)

def _paragraphs(text):
    """A szöveg bekezdései ``(bekezdésjel, szöveg)`` párokként; jel nélküli szövegnél egyetlen pár."""
    marks = list(_PARA_RE.finditer(text))
    if not marks:
        return [("", text)]
    out = [("", text[:marks[0].start()])] if marks[0].start() > 0 else []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group(0).strip(), text[m.end():end]))
    return out

def sentences(text):
    """A bekezdés mondatai; zárójelen belül, sorszám, római szám, monogram és rövidítés után nem vág."""
    parens = _paren_ranges(text)
    out, start = [], 0
    for m in _SENT_RE.finditer(text):
        if _inside(m.start(), parens):
            continue
        w = re.search(r"(\S*)$", text[start:m.start()]).group(1)
        if (w[-1:].isdigit() or _ROMAN_RE.fullmatch(w) or (len(w) == 1 and w.isupper()) or w.casefold() in _NO_SPLIT_ABBR or re.search(r"/[A-Z]+$", w)):
            continue
        out.append(text[start:m.start() + 1])
        start = m.end()
    out.append(text[start:])
    return [s.strip() for s in out if s.strip()]

def _list_items(text, parent=None):
    """A felsorolás pontjainak illeszkedései (``a)``, ``b)``, … vagy ``parent`` alatt ``aa)``, ``ab)``, …), sorrendben."""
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
    """Egy elemzési egység: mondatsorszám, útvonal (pl. ``(2) a)``), bevezető szöveg, törzs és a kettő illesztési helye."""
    return {"sent": sent, "path": " ".join([para] + [f"{x})" for x in letters]).strip(),
            "lead": lead, "body": body, "text": f"{lead} {body}" if lead else body,
            "junction": len(lead) + 1 if lead else 0}

def split_units(text):
    """A szakasz elemzési egységei: bekezdés, mondat, pont és alpont szerint; a pontok elé a bevezető szöveg kerül."""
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
                    units.append(_unit(sent, para, [it.group(1), sb.group(1)], sublead, body[sb.end():send].strip().rstrip(";,").strip()))
            sent += 1
    return units

def _mask(text, junction):
    """A mintakeresésből kizárt tartományok: zárójelek és gondolatjelek közti betoldások.

    Visszatérés: ``(kizárt tartományok, a páratlan gondolatjelek mint tagmondathatárok)``.
    """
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
    """Átlépi a ``pos`` utáni kettőspontot, ha van."""
    m = _COLON_RE.match(text, pos)
    return m.end() if m else pos

class _Unit:
    """Egy elemzési egység a mintákhoz: szöveg, kizárt tartományok, tagmondathatárok, szavak és fogalmak.

    A ``exempts``, ``qualifies`` és ``excepts`` metódus egy minta-illeszkedésből élt vagy elutasítási okot ad.
    """
    def __init__(self, u, matcher):
        """Előkészíti az egységet: kizárt tartományok, tagmondathatárok, szavak és a talált fogalmak."""
        self.u = u
        t = self.text = u["text"]
        self.junction = u["junction"]
        self.masked, loose = _mask(t, self.junction)
        lead = t[:self.junction - 1].rstrip() if self.junction else ""
        colon = len(lead) - 1 if lead.endswith(":") else None
        self.bounds = sorted([(m.start(), m.end()) for m in _BOUND_RE.finditer(t) if m.start() != colon and not self.is_masked(m.start(), m.end())] + loose)
        self.matches = [(s, e, k) for s, e, k in matcher.find_spans(t) if not k.startswith("act:") and not self.is_masked(s, e)]
        self.toks = [(m.start(), m.end(), m.group(0)) for m in lx.TOKEN_RE.finditer(t) if not self.is_masked(m.start(), m.end())]

    def is_masked(self, s, e):
        """Igaz, ha a tartomány kizárt részbe (zárójel, betoldás) lóg."""
        return any(rs < e and s < re_ for rs, re_ in self.masked)

    def left_start(self, pos):
        """A ``pos`` előtti legközelebbi tagmondathatár vége (a tagmondat eleje)."""
        seg = self.junction if self.junction and pos >= self.junction else 0
        return max([e for _s, e in self.bounds if e <= pos] + [seg])

    def right_end(self, pos):
        """A ``pos`` utáni legközelebbi tagmondathatár eleje (a tagmondat vége)."""
        return min([s for s, _e in self.bounds if s >= pos] + [len(self.text)])

    def tokens_in(self, lo, hi):
        """A ``lo``–``hi`` tartományba eső szavak."""
        return [t for t in self.toks if lo <= t[0] and t[1] <= hi]

    def prev_word(self, pos, lo):
        """A ``pos`` előtti utolsó szó kisbetűvel, ``lo``-n belül; ha nincs, üres."""
        prev = [t for t in self.toks if t[1] <= pos and t[0] >= lo]
        return prev[-1][2].casefold() if prev else ""

    def role(self, ranges):
        """A szereptartományok fogalma: a legkülső illeszkedés, amely a főnévi szerkezet feje.

        Visszatérés: ``(fogalom, None)`` vagy ``(None, ok)``, pl. ``empty_span``, ``too_long``, ``no_concept``.
        """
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
        """Igaz, ha a fogalom után nincs szó, vagy a következő szó lezárja a főnévi szerkezetet."""
        nxt = [t for t in self.toks if t[0] >= end and t[1] <= hi][:1]
        return not nxt or nxt[0][2].casefold() in _HEAD_CLOSERS

    def ending_at(self, pos, lo):
        """A ``pos`` előtt végződő fogalom (``lo``-n belül); visszatérés: ``(fogalom, None)`` vagy ``(None, ok)``."""
        prev = [t for t in self.toks if t[1] <= pos and t[0] >= lo]
        if not prev:
            return None, "empty_span"
        end = prev[-1][1]
        ms = sorted(m for m in self.matches if m[1] == end and m[0] >= lo)
        if not ms:
            return None, "no_concept"
        return (ms[0][2], ms[0][0], ms[0][1]), None

    def _out(self, pattern, etype, src, dst, t0, t1):
        """Sikeres esemény ``(státusz, szerep, éltípus, forrás, cél, minta, kezdet, vég)`` alakban; azonos forrás és cél esetén ``same_concept``."""
        if src[0] == dst[0]:
            return ("same_concept", None, etype, None, None, pattern, t0, t1)
        return ("ok", None, etype, src[0], dst[0], pattern, min(t0, src[1], dst[1]), max(t1, src[2], dst[2]))

    @staticmethod
    def _rej(reason, role, etype, pattern, t0, t1):
        """Elutasított esemény ``(státusz, szerep, éltípus, forrás, cél, minta, kezdet, vég)`` alakban, az okkal."""
        return (reason, role, etype, None, None, pattern, t0, t1)

    def exempts(self, m):
        """Az „X mentes az Y alól” minta: ``X -EXEMPTS-> Y``; tagadásnál elutasít."""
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

    def qualifies(self, m):
        """A „X Y-nak minősül” minta: ``X -SUBTYPE_OF-> Y``; tagadva („nem minősül”) ``Y -EXCLUDES-> X``.

        Elutasít, ha a tagadás helye nem egyértelmű, vagy valamelyik szerep nem fogalom.
        """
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
                return self._rej("no_role", "dst", "EXCLUDES" if neg else "SUBTYPE_OF", "not_subtype" if neg else "subtype", t0, t1)
            y, why = self.ending_at(dat[0][1], rs)
            if y:
                x_ranges = [(cs, t0), (y[2], ce)]       # a minősül és Y közti szavak Y bővítményei
        etype, pattern = ("EXCLUDES", "not_subtype") if neg else ("SUBTYPE_OF", "subtype")
        if not y:
            return self._rej(why, "dst", etype, pattern, t0, t1)
        # a tagadás csak közvetlenül az ige vagy Y előtt egyértelmű, máshol megfordíthatná a típust
        if not neg and any(t[2].casefold() in _NEG for t in self.tokens_in(cs, ce)):
            return self._rej("negation_unclear", None, etype, pattern, t0, t1)
        x, why = self.role(x_ranges)
        if not x:
            return self._rej(why, "src", etype, pattern, t0, t1)
        return self._out(pattern, etype, y, x, t0, t1) if neg else self._out(pattern, etype, x, y, t0, t1)

    def excepts(self, m):
        """Az „Y, kivéve X” minta: ``Y -EXCLUDES-> X``; feltételes kivételnél („kivéve, ha”) elutasít."""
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


PATTERNS = (
    ("exempts", re.compile(r"\b[Mm]entes(?:ek)?\s+(?:az?\s+)?(?P<y>[^,;:()–]{1,60}?)\s+alól\b")),
    ("qualifies", re.compile(r"\b[Mm]inősül(?:nek)?\b")),
    ("excepts", re.compile(r",\s+kivéve\b")),
)


def _window(text, lo, hi, limit):
    """Legfeljebb ``limit`` karakteres idézet a ``lo``–``hi`` hely körül, a levágott végeken „…”-vel."""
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


def extract(text, matcher, evidence_chars=EVIDENCE_CHARS):
    """A szakasz mintaalapú fogalom–fogalom eseményei: elfogadott élek és elutasítások az okkal.

    Egy kiváltó helyet és egy ``(mondat, típus, forrás, cél)`` kapcsolatot csak egyszer vesz fel. Az esemény
    mintája, típusa, státusza, végpontjai és idézete a vak mintás ellenőrzéshez is kell.
    """
    events, seen_trig, seen_rel = [], set(), set()
    for u in split_units(text):
        unit = _Unit(u, matcher)
        for method, rx in PATTERNS:
            for m in rx.finditer(unit.text):
                t0, t1 = m.span()
                if unit.is_masked(t0, t1):
                    continue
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
    """Mintánkénti összesítés: érintett mondatok, elfogadott élek és az elutasítások okonként."""
    out = {}
    for ev in events:
        p = out.setdefault(ev["pattern"], {"type": ev["type"], "sentences": set(), "ok": 0, "edges": set(), "rejected": {}})
        p["sentences"].add((ev["topic"], ev["section_number"], ev["sent"]))
        if ev["status"] == "ok":
            p["ok"] += 1
            p["edges"].add((ev["src"], ev["dst"], ev["type"], ev["topic"], ev["section_number"]))
        else:
            p["rejected"][ev["status"]] = p["rejected"].get(ev["status"], 0) + 1
    return {name: {"type": p["type"], "sentences": len(p["sentences"]), "ok": p["ok"],
                   "edges": len(p["edges"]), "rejected": dict(sorted(p["rejected"].items()))}
            for name, p in sorted(out.items())}
