# Determinisztikus fogalom-kinyerés a tudásgráfho

import re
import math
from functools import lru_cache
from collections import Counter, defaultdict

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("hungarian")

LETTERS = "A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű"
TOKEN_RE = re.compile(rf"[0-9{LETTERS}]+(?:-[0-9{LETTERS}]+)*")

# szakaszcímek, amelyek nem fogalmak
GENERIC_TITLES = {
    "általános szabály", "általános szabályok", "különös szabály", "különös szabályok",
    "bevezető rendelkezés", "bevezető rendelkezések", "fogalommeghatározások",
    "értelmező rendelkezések", "értelmező rendelkezés", "átmeneti rendelkezések",
    "átmeneti rendelkezés", "hatálybalépés", "felhatalmazás", "felhatalmazó rendelkezések",
    "záró rendelkezések", "kivételek", "kivétel", "eljárási szabályok", "egyéb rendelkezések",
    "módosító rendelkezések", "az európai unió jogának való megfelelés",
    "felhatalmazások", "jogharmonizációs záradék", "fogalommeghatározás",
    "alkalmazási hatály", "megjelenési forma", "hatályba léptető és átmeneti rendelkezések",
    "hatályba léptető rendelkezések", "záró és átmeneti rendelkezések", "szabályok",
}

SCOPE_WORDS = {"törvény": "law", "rész": "part", "fejezet": "chapter", "cím": "title", "alcím": "title", "§": "section", "bekezdés": "paragraph",}

def tokens(text):
    """A szöveg szavai (betűsorozatai) a ``TOKEN_RE`` szerint."""
    return TOKEN_RE.findall(text or "")

@lru_cache(maxsize=200_000)
def stem(word):
    """Egy szó kisbetűs szótöve (magyar Snowball-szótövező)."""
    return _STEMMER.stemWord(word.casefold())

def term_stems(label):
    """Egy kifejezés szavainak szótövei, sorrendben."""
    return tuple(stem(t) for t in tokens(label))

def normalize_label(label):
    """Címke egységesítése: a szóközök összevonva, a szélső írásjelek levágva."""
    return re.sub(r"\s+", " ", (label or "")).strip(" ,;:.-–")

def concept_key(topic, label):
    """Fogalom-csomópont kulcsa ``concept:<téma>:<szótövek>`` alakban; tő-alapú, így pl. „adóalanyok” és „adóalany” egy csomópont."""
    return f"concept:{topic}:{' '.join(term_stems(label))}"

def section_sort_key(section_number):
    """Rendezési kulcs a szakaszszámhoz (``188/A. §`` -> ``(188, 'A')``); szám nélkül a sor végére kerül."""
    m = re.match(r"\s*(\d+)(?:/([A-Z]+))?", section_number or "")
    if not m:
        return (10**6, section_number or "")
    return (int(m.group(1)), m.group(2) or "")


_SUSPENDED_RE = re.compile(r"-\s")       # "adó- és": a kötőjel után szóköz -> nem összetett szó

class ConceptMatcher:
    """Fogalmak felismerése szövegben, szótő-egyezéssel.

    Többszavas fogalomnál minden szónak egyeznie kell, az utolsó szó toldalékos alakja is elfogadott
    (legalább ``MIN_PREFIX`` hosszú tő, legfeljebb ``MAX_EXTRA`` többletkarakter). A hosszabb fogalom előnyt kap.
    """

    MIN_PREFIX = 5
    MAX_EXTRA = 3

    def __init__(self, concepts, case_sensitive=()):
        """Indexet épít a fogalmakból (``(kulcs, címke)`` párok) az első szótő eleje szerint.

        ``case_sensitive``: a tulajdonnév-jellegű egyszavas fogalmak kulcsai (pl. „Közösség” = EU); ezek csak nagy
        kezdőbetűvel illeszkednek.
        """
        # case_sensitive: tulajdonnév-jellegű egyszavas fogalmak kulcsai ("Közösség" = EU),
        self._index = defaultdict(list)
        self._case_sensitive = set(case_sensitive)
        self._labels = {}
        for key, label in concepts:
            self._labels[key] = label
            stems = term_stems(label)
            if not stems or not any(len(s) > 1 for s in stems):
                continue
            self._index[stems[0][:4]].append((stems, key))
        for lst in self._index.values():
            lst.sort(key=lambda x: (-len(x[0]), x[1]))

    @classmethod
    def _word_ok(cls, tok, term, last):
        """Egy szövegbeli szótő illeszkedik-e a fogalom szótövére (az utolsó szónál toldalékkal is)."""
        if tok == term:
            return True
        return (last and len(term) >= cls.MIN_PREFIX and tok.startswith(term) and len(tok) - len(term) <= cls.MAX_EXTRA)

    def find(self, text, strict_case=True):
        """A szövegben talált fogalmak előfordulásszáma: ``Counter({kulcs: db})``."""
        return Counter(key for _s, _e, key in self.find_spans(text, strict_case))

    def find_spans(self, text, strict_case=True):
        """A szövegben talált fogalmak helye: ``(kezdet, vég, kulcs)`` hármasok.

        ``strict_case``: a kis kezdőbetűs alak nem illeszkedik a tulajdonnév-jellegű fogalomra (kivéve az -i képzős
        melléknevet). A „adó- és” típusú függő kötőjeles szó nem kezdet.
        """
        text = text or ""
        ms = list(TOKEN_RE.finditer(text))
        raw = [m.group(0) for m in ms]
        toks = [stem(t) for t in raw]
        suspended = {i for i, m in enumerate(ms) if _SUSPENDED_RE.match(text, m.end())}
        out = []
        for i, tok in enumerate(toks):
            for stems, key in self._index.get(tok[:4], ()):
                n = len(stems)
                if i + n > len(toks) or (i + n - 1) in suspended:
                    continue
                if (strict_case and key in self._case_sensitive and not raw[i][:1].isupper() and not _i_adjective(raw[i], stems[0], self._labels[key])):
                    continue
                if all(self._word_ok(toks[i + j], stems[j], j == n - 1) for j in range(n)):
                    out.append((ms[i].start(), ms[i + n - 1].end(), key))
        return out

PROPER_MIN_SHARE = 0.5           # mondat belsejében többségében nagybetűs ...
PROPER_MIN_COUNT = 5             # ... legalább ennyi előfordulásból

_MID_SENTENCE_RE = re.compile(rf"[{LETTERS},]\s+$")

def _i_adjective(word, term, label):
    """Igaz, ha a szó a tulajdonnévből -i képzővel alkotott, kisbetűs melléknév (pl. „közösségi”)."""
    return label.casefold() == term and word.casefold().startswith(term + "i")

def proper_noun_concepts(concepts, texts):
    """A tulajdonnév-jellegű egyszavas fogalmak: mondat belsejében többségében nagybetűsek.

    Legalább ``PROPER_MIN_COUNT`` előfordulás és ``PROPER_MIN_SHARE`` nagybetűs arány kell.
    Visszatérés: ``{kulcs: (nagybetűs, összes)}``.
    """
    single = {}
    for key, label in concepts:
        st = term_stems(label)
        if len(st) == 1 and label[:1].isupper():
            single.setdefault(st[0][:4], []).append((st[0], key, label))
    counts = defaultdict(lambda: [0, 0])
    for text in texts:
        text = text or ""
        for m in TOKEN_RE.finditer(text):
            cands = single.get(stem(m.group(0))[:4])
            if not cands or not _MID_SENTENCE_RE.search(text[max(0, m.start() - 40):m.start()]):
                continue
            tok = stem(m.group(0))
            for term, key, label in cands:
                if not ConceptMatcher._word_ok(tok, term, True):
                    continue
                upper = m.group(0)[:1].isupper()
                if not upper and _i_adjective(m.group(0), term, label):
                    continue                 # a kisbetűs -i képzős alak nem számít
                counts[key][0] += upper
                counts[key][1] += 1
    return {k: (u, n) for k, (u, n) in counts.items() if n >= PROPER_MIN_COUNT and u / n >= PROPER_MIN_SHARE}

_NUM_START_RE = re.compile(r"(?:(?<=[\s;.,])|^)(\d{1,3})(?:/([A-Z]))?\.")
# a fogalom nem nyúlhat át a következő sorszámon
_NUM_TERM_RE = re.compile(rf"\s*(?:[a-z]\)\s*)?([{LETTERS}(](?:(?!\.\s*\d)[^:;§\n]){{0,110}}?):\s")

def _plausible_term(term):
    """Lehet-e a szöveg fogalom: 1–12 szó, nincs benne § és évszám."""
    words = term.split()
    return 1 <= len(words) <= 12 and "§" not in term and not re.search(r"\d{4}", term)

def extract_numbered_definitions(text):
    """A számozott értelmező rendelkezések („1. adóalany: …”) fogalmai.

    A sorszámnak növekednie kell, és nem ugorhat ötnél többet. Visszatérés: ``number``, ``term``, ``definition``
    és ``start`` kulcsú szótárak listája.
    """
    accepted = []
    last = (0, "")
    for start in _NUM_START_RE.finditer(text):
        num = (int(start.group(1)), start.group(2) or "")
        if num <= last or num[0] > last[0] + 5:
            continue
        m = _NUM_TERM_RE.match(text, start.end())
        if not m:
            continue
        term = normalize_label(m.group(1))
        if not _plausible_term(term):
            continue
        accepted.append((start.start(), m.end(), num, term))
        last = num

    defs = []
    for i, (start, body_start, num, term) in enumerate(accepted):
        end = accepted[i + 1][0] if i + 1 < len(accepted) else len(text)
        body = text[body_start:end].strip().rstrip(";").strip()
        number = f"{num[0]}" + (f"/{num[1]}" if num[1] else "")
        defs.append({"number": number, "term": term, "definition": body, "start": start})
    return defs

def is_definition_section(text):
    """Igaz, ha a szakasz értelmező rendelkezés („alkalmazásában”, legalább 5 számozott fogalom)."""
    head = (text or "")[:300]
    return "alkalmazásában" in head and len(extract_numbered_definitions(text)) >= 5

_SCOPED_RE = re.compile(r"\b[Ee] (törvény|rész|fejezet|alcím|cím|§|bekezdés)(?:[^.:;()]{0,40}?)? alkalmazásában\s*:?\s*")
_LIST_ITEM_RE = re.compile(rf"(?:(?<=[\s;,])|^)([a-z]{{1,2}})\)\s*([{LETTERS}][^:;()§]{{1,90}}?):\s")
_SINGLE_TERM_RE = re.compile(rf"^([{LETTERS}][^:;.()§]{{1,90}}?):\s")
_PARA_RE = re.compile(r"\(\d+[a-z]?\)\s")

def extract_scoped_definitions(text):
    """A hatókörhöz kötött fogalom-meghatározások („E § alkalmazásában a) …”).

    Visszatérés: ``scope``, ``term`` és ``definition`` kulcsú szótárak listája; a hatókör pl. ``section``,
    ``paragraph`` vagy ``law``.
    """
    out = []

    def emit(scope, term, body):
        """Felvesz egy meghatározást, ha a fogalom nem „a továbbiakban”- vagy „következő”-típusú."""
        term = normalize_label(re.sub(r"\s+különösen$", "", term))
        low = term.casefold()
        if not (low.startswith("a továbbiakban") or "következő" in low or len(term) < 2):
            out.append({"scope": scope, "term": term, "definition": body.strip().rstrip(";,").strip()})

    for m in _SCOPED_RE.finditer(text):
        scope = SCOPE_WORDS.get(m.group(1), "other")
        rest = text[m.end():m.end() + 6000]
        items = []
        expected = "a"
        for it in _LIST_ITEM_RE.finditer(rest):
            letter = it.group(1)
            if letter != expected:
                if items:
                    break
                continue
            if not items and it.start() > 5:
                break
            items.append(it)
            expected = chr(ord(letter[-1]) + 1)
        if items:
            for i, it in enumerate(items):
                end = items[i + 1].start() if i + 1 < len(items) else _next_para(rest, it.end())
                emit(scope, it.group(2), rest[it.end():end])
            continue
        single = _SINGLE_TERM_RE.match(rest)
        if single and len(single.group(1).split()) <= 8:
            emit(scope, single.group(1), rest[single.end():_next_para(rest, single.end())])
    return out

def _next_para(text, start, limit=2000):
    """A következő bekezdés kezdete ``start`` után, legfeljebb ``limit`` karakterre."""
    p = _PARA_RE.search(text, start)
    end = p.start() if p else len(text)
    return min(end, start + limit)

_ABBR_RE = re.compile(
    r"\((?:(?:[Ee] (törvény|fejezet|alcím|cím|§|bekezdés)) alkalmazásában\s*"
    r"(?:–[^()]{0,40}–\s*)?)?(?:a továbbiakban(?: együtt)?)?:\s*([^()]{1,80}?)\)"
)
_EXTERNAL_RE = re.compile(r"(\btv\.|törvény|irányelv|rendelet|[Kk]ódex|\bvhr\.)\s*$|^Mód\d*\.?\s*(törvény)?$")
_ACT_ABBR_RE = re.compile(rf"^[A-ZÁÉÍÓÖŐÚÜŰ][{LETTERS}]{{1,14}}\.(?:\s[{LETTERS}]{{1,6}}\.)?$")

def classify_abbreviation(term):
    """Egy rövidítés típusa: ``external_act`` (jogszabály), különben ``concept``."""
    if _EXTERNAL_RE.search(term) or _ACT_ABBR_RE.match(term):
        return "external_act"
    return "concept"

def extract_abbreviations(text):
    """A „(a továbbiakban: …)” és „(e törvény alkalmazásában: …)” rövidítések: kifejezés és típus."""
    out = []
    for m in _ABBR_RE.finditer(text):
        whole = m.group(0)
        if "továbbiakban" not in whole and "alkalmazásában" not in whole:
            continue
        term = re.sub(r"\s+", " ", m.group(2)).strip(" ,;:")
        if not term or len(term.split()) > 8 or re.search(r"\d+\.\s*§", term):
            continue
        scope = SCOPE_WORDS.get(m.group(1), "law") if m.group(1) else "law"
        antecedent = text[max(0, m.start() - 160):m.start()].strip()
        antecedent = re.split(r"[.;]\s", antecedent)[-1]
        out.append({"term": term, "scope": scope, "antecedent": antecedent, "kind": classify_abbreviation(term)})
    return out

def propagate_titles(sections):
    """A szakaszcímek továbböröklése a fejezeten belül a cím nélküli szakaszokra.

    Visszatérés: ``{szakasz: (cím, örökölt-e) | None}``; az általános és a csonkolt (kisbetűs) cím nem fogalom.
    """
    out = {}
    current, current_chapter = None, object()
    for num, chapter, title in sorted(sections, key=lambda s: section_sort_key(s[0])):
        if chapter != current_chapter:
            current, current_chapter = None, chapter
        if title:
            t = normalize_label(title)
            # kisbetűs cím = a parser által csonkolt többsoros alcím ("esetében"): nem fogalom
            broken = not t[:1].isupper()
            current = None if broken or t.casefold() in GENERIC_TITLES else t
            out[num] = (current, False) if current else None
        else:
            out[num] = (current, True) if current else None
    return out

_AMOUNT_RE = re.compile(r"(?<![\d/])(\d{1,3}(?:[  .]\d{3})+|\d+)(?:,(\d+))?\s*(millió\s*|ezer\s*)?(forint[a-záéíóöőúüű]*|Ft)(?![a-záéíóöőúüű])")
_PERCENT_RE = re.compile(r"(?<![\d/])(\d{1,3})(?:,(\d+))?\s*(%|százalék)")

# időtartam: "15 napon belül", "6 hónapos" a sorszámos dátum
_DURATION_RE = re.compile(r"(?<![\d/.,])(\d{1,4})\s*(?:naptári\s+|munka)?(nap|hónap)(?:on|os|ig|pal|ot|ra|nál|ja|i)?(?![a-záéíóöőúüű])")
_DURATION_KIND = {"nap": "days", "hónap": "months"}

_AMOUNT_MULT = {"millió": 1_000_000, "ezer": 1000}

def _sentence(text, start, end, limit=320):
    """A ``start``–``end`` helyet tartalmazó mondat, legfeljebb ``limit`` karakter (hosszabbnál a hely körüli ablak)."""
    left = max(text.rfind(". ", 0, start), text.rfind("; ", 0, start))
    a = left + 2 if left >= 0 else 0
    right_c = [p for p in (text.find(". ", end), text.find("; ", end)) if p != -1]
    b = min(right_c) + 1 if right_c else len(text)
    if len(text[a:b].strip()) <= limit:
        return text[a:b].strip()
    mid, half = (start + end) // 2, (limit - 2) // 2
    lo, hi = max(a, mid - half), min(b, mid + half)
    if lo > a and text[lo - 1].isalnum():
        sp = text.find(" ", lo, start)
        lo = sp + 1 if sp != -1 else lo
    if hi < b and text[hi].isalnum():
        sp = text.rfind(" ", end, hi)
        hi = sp if sp != -1 else hi
    return ("…" if lo > a else "") + text[lo:hi].strip() + ("…" if hi < b else "")

def extract_amounts(text):
    """A számszerű tények: forintösszeg, százalék, időtartam (nap, hónap), a tartalmazó mondattal.

    Visszatérés: ``kind``, ``value``, ``label`` és ``sentence`` kulcsú szótárak listája; a 100 Ft alatti összeg
    és a 100% feletti érték kimarad.
    """
    out = []
    for m in _AMOUNT_RE.finditer(text):
        whole = re.sub(r"[\s.]", "", m.group(1))
        value = round(float(f"{whole}.{m.group(2) or 0}") * _AMOUNT_MULT.get((m.group(3) or "").strip(), 1), 2)
        value = int(value) if value.is_integer() else value
        if value < 100:
            continue
        label = f"{value:,}".replace(",", " ").replace(".", ",") + " Ft"
        out.append({"kind": "huf", "value": value, "label": label, "sentence": _sentence(text, m.start(), m.end())})
    for m in _PERCENT_RE.finditer(text):
        val = float(f"{m.group(1)}.{m.group(2) or 0}")
        if val > 100:
            continue
        label = (f"{val:g}".replace(".", ",")) + "%"
        out.append({"kind": "percent", "value": val, "label": label, "sentence": _sentence(text, m.start(), m.end())})
    for m in _DURATION_RE.finditer(text):
        if int(m.group(1)):
            out.append({"kind": _DURATION_KIND[m.group(2)], "value": int(m.group(1)), "label": f"{int(m.group(1))} {m.group(2)}",
                        "sentence": _sentence(text, m.start(), m.end())})
    return out

HUB_MAX_DF_RATIO = 0.10

def is_hub(df, n_sections):
    """Igaz, ha a fogalom a szakaszok több mint ``HUB_MAX_DF_RATIO`` hányadában szerepel (túl általános)."""
    return df > HUB_MAX_DF_RATIO * max(1, n_sections)

def idf(df, n_docs):
    """Simított inverz dokumentumgyakoriság: ``log((1 + n) / (1 + df)) + 1``."""
    return math.log((1 + n_docs) / (1 + df)) + 1.0

def key_topic(key):
    """A csomópontkulcs törvénye: ``concept:AFA:…``, ``section:AFA:188. §``, ``law:AFA`` -> ``AFA``."""
    return key.split(":")[1]

def is_law_wide(props):
    """Igaz, ha a fogalom hatóköre szélesebb egy szakasznál vagy bekezdésnél."""
    return any(s not in ("section", "paragraph") for s in props.get("scopes", []))

def law_wide_concepts(nodes, topic):
    """Egy törvény teljes törvényre érvényes fogalmai: ``(kulcs, címke)`` párok."""
    return [(k, n["label"]) for k, n in nodes.items() if n["type"] == "concept" and k.startswith(f"concept:{topic}:") and is_law_wide(n["props"])]

def matcher_from_nodes(items, nodes):
    """``ConceptMatcher`` a megadott fogalmakra, a csomópontok ``case_sensitive`` jelölésével."""
    return ConceptMatcher(items, {k for k, _ in items if nodes[k]["props"].get("case_sensitive")})



# a CITES él célegységei: a forrásszakasz szövegében a célszakaszra mutató hivatkozások bekezdése és pontja
_CITE_FOOTNOTE_BLOCK = re.compile(r"\s\d+A\s+(?=.{0,80}(?:\d{4}\.\s*évi|\d{4}\s*:|törvénnyel|törvény\b))")
_CITE_FOOTNOTE_PAREN = re.compile(r"(\(\d+\))\d+")
# a nagybetűs rövidített törvénynév külső jogszabály
_CITE_EXTERNAL = re.compile(r"\d{4}\s*:\s*[IVXLCDM]+|\d{4}\.\s*évi|Vámkódex|\bcikk\b|(?-i:\b[A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]{1,4}\.\s*\d)", re.IGNORECASE)
_CITE_CROSS = [(re.compile(r"\báfa\s+tv\.?", re.I), "AFA"), (re.compile(r"általános\s+forgalmi\s+adó", re.I), "AFA"),
               (re.compile(r"\bszja\s+tv\.?", re.I), "SZJA"), (re.compile(r"személyi\s+jövedelemadó", re.I), "SZJA")]
_CITE_SEP = r"\s*(?:,|és|vagy|illetve|[–-])\s*"
_CITE_TAIL = re.compile(
    rf"\s*(?:(?P<paras>\(\d+[a-z]?\)(?:{_CITE_SEP}\(\d+[a-z]?\))*)\s*bekezdés\w*)?"
    rf"\s*(?:(?P<pts>[a-z]{{1,2}}\)(?:{_CITE_SEP}[a-z]{{1,2}}\))*)\s*pont\w*)?"
    rf"\s*(?:(?P<subs>[a-z]{{2}}\)(?:{_CITE_SEP}[a-z]{{2}}\))*)\s*alpont\w*)?")

def _cite_items(group, pattern):
    """Egy hivatkozáscsoport elemei, a tartományt kibontva: ``(1) és (3)`` -> ``1, 3``; ``a)–c)`` -> ``a, b, c``."""
    items = re.findall(pattern, group or "")
    out = []
    for i, it in enumerate(items):
        out.append(it)
        if i + 1 < len(items) and len(it) == 1 and len(items[i + 1]) == 1 and re.search(rf"{re.escape(it)}\)\s*[–-]\s*{re.escape(items[i + 1])}\)", group):
            out += [chr(c) for c in range(ord(it) + 1, ord(items[i + 1]))]
    return out

def citation_targets(text, dst_section_number, src_topic, dst_topic):
    """A célszakasz hivatkozott egységei a forrásszakasz szövegében, előfordulási sorrendben, ismétlés nélkül.

    Visszatérés: pl. ``["(2)", "(3) a)"]``; külső jogszabályra és más törvényre mutató említés nem számít.
    """
    m = _CITE_FOOTNOTE_BLOCK.search(text or "")
    text = _CITE_FOOTNOTE_PAREN.sub(r"\1", (text or "")[:m.start()] if m else (text or ""))
    num = dst_section_number.replace(". §", "").strip()
    out = []
    for hit in re.finditer(rf"(?<![\d/])(?<![\d][–-]){re.escape(num)}\.\s*§", text):
        window = text[max(0, hit.start() - 40):hit.start()]
        if _CITE_EXTERNAL.search(window) or re.search(r"\d\s*[–-]\s*$", window):
            continue
        cross, pat = next(((t, p.pattern) for p, t in _CITE_CROSS if p.search(window)), (None, ""))
        # a törvény magára "e törvény"-ként hivatkozik: a saját rövidítése
        if cross == src_topic and "tv" in pat:
            continue
        ref_topic = cross or src_topic
        if ref_topic != dst_topic:
            continue
        tail = _CITE_TAIL.match(text, hit.end())
        paras = _cite_items(tail.group("paras"), r"\((\d+[a-z]?)\)")
        pts = _cite_items(tail.group("subs"), r"([a-z]{2})\)") or _cite_items(tail.group("pts"), r"([a-z]{1,2})\)")
        units = ([f"({p}) {x})" for p in paras for x in pts] if paras and pts else [f"({p})" for p in paras] if paras else [f"{x})" for x in pts])
        out += [u for u in units if u not in out]
    return out
