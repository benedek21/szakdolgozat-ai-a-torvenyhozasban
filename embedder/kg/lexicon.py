# Determinisztikus fogalom-kinyerés a tudásgráfhoz: definíciók, rövidítések,
# szakaszcímek, összegek és fogalom-említések. DB- és modellfüggetlen.

import re
import math
from functools import lru_cache
from collections import Counter, defaultdict

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("hungarian")

LETTERS = "A-Za-zÁÉÍÓÖŐÚÜŰáéíóöőúüű"
TOKEN_RE = re.compile(rf"[0-9{LETTERS}]+(?:-[0-9{LETTERS}]+)*")

# szakaszcímek, amelyek nem fogalmak (de új alcímet nyitnak)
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

SCOPE_WORDS = {
    "törvény": "law", "rész": "part", "fejezet": "chapter", "cím": "title",
    "alcím": "title", "§": "section", "bekezdés": "paragraph",
}


# ---------------------------------------------------------------- tokenizálás

def tokens(text):
    return TOKEN_RE.findall(text or "")

@lru_cache(maxsize=200_000)
def stem(word):
    return _STEMMER.stemWord(word.casefold())

def term_stems(label):
    return tuple(stem(t) for t in tokens(label))

def normalize_label(label):
    label = re.sub(r"\s+", " ", (label or "")).strip(" ,;:.-–")
    return label

def concept_key(topic, label):
    # a kulcs tő-alapú, így a "adóalanyok" és az "adóalany" egy csomópont
    return f"concept:{topic}:{' '.join(term_stems(label))}"

def section_sort_key(section_number):
    m = re.match(r"\s*(\d+)(?:/([A-Z]+))?", section_number or "")
    if not m:
        return (10**6, section_number or "")
    return (int(m.group(1)), m.group(2) or "")


# ------------------------------------------------------------ fogalom-említés

_SUSPENDED_RE = re.compile(r"-\s")       # "adó- és": a kötőjel után szóköz, nem összetett szó

class ConceptMatcher:
    """Tő-alapú, többszavas fogalom-felismerő.

    A nem utolsó szavaknak tőre pontosan kell egyezniük; az utolsó szónál a
    toldalékos alak is elfogadott, ha a fogalom töve legalább 5 karakter és a
    szöveg-tő legfeljebb 3 karakterrel hosszabb (snowball-inkonzisztencia ellen).
    """

    MIN_PREFIX = 5
    MAX_EXTRA = 3

    def __init__(self, concepts, case_sensitive=()):
        # case_sensitive: tulajdonnév-jellegű egyszavas fogalmak kulcsai ("Közösség" = EU),
        # ezek a szövegben csak nagy kezdőbetűvel illeszkednek ("tulajdonostársak közössége" nem)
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
        if tok == term:
            return True
        return (last and len(term) >= cls.MIN_PREFIX and tok.startswith(term)
                and len(tok) - len(term) <= cls.MAX_EXTRA)

    def find(self, text, strict_case=True):
        # strict_case=False a felhasználói kérdéshez: ott a kisbetűs "közösség" is az EU-t jelenti
        return Counter(key for _s, _e, key in self.find_spans(text, strict_case))

    def find_spans(self, text, strict_case=True):
        """Mint a find(), de pozícióval: [(kezdő karakter, záró karakter, kulcs)] szövegsorrendben.

        Az egymásba ágyazott találatok ("alanyi adómentesség" és "adómentesség") mind szerepelnek;
        a feloldás a hívó dolga. A felfüggesztett összetétel előtagja ("adó- és vámhatóság",
        "termék- és szolgáltatásnyújtás") nem zárhat találatot: az "adó-" itt a "vámhatóság" része.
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
                if (strict_case and key in self._case_sensitive and not raw[i][:1].isupper()
                        and not _i_adjective(raw[i], stems[0], self._labels[key])):
                    continue
                if all(self._word_ok(toks[i + j], stems[j], j == n - 1) for j in range(n)):
                    out.append((ms[i].start(), ms[i + n - 1].end(), key))
        return out


# Az arány a korpuszban kétcsúcsú: a köznévi fogalmak 0–11%, a tulajdonnevek 86–100% (a "Közösség"
# a köznévi "együttműködő közösség", "közössége" alakok miatt nem 100%). A határ a kettő között: többség.
PROPER_MIN_SHARE = 0.5           # mondat belsejében többségében nagybetűs ...
PROPER_MIN_COUNT = 5             # ... legalább ennyi előfordulásból

_MID_SENTENCE_RE = re.compile(rf"[{LETTERS},]\s+$")

def _i_adjective(word, term, label):
    # a tulajdonnévből -i képzővel alkotott melléknevet a helyesírás kisbetűvel írja
    # ("Közösség" → "közösségi adószám"); csak ha a tő nem csonkolja a címkét ("személygépkocsi" → "…kocs")
    return label.casefold() == term and word.casefold().startswith(term + "i")

def proper_noun_concepts(concepts, texts):
    """Az egyszavas fogalmak közül azok, amelyeket a korpusz mondat belsejében is nagybetűvel ír.

    A szakaszcímből jövő "Adóalany" címke nagybetűs, de a szövegben "adóalany": ez nem tulajdonnév.
    A "Közösség" (EU) a szövegben is nagybetűs: ennek a kisbetűs alakja ("közössége") más jelentés.
    Vissza: {key: (nagybetűs, összes)} a küszöböt teljesítő fogalmakra.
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
                    continue                 # a kisbetűs -i képzős alak nem dönt
                counts[key][0] += upper
                counts[key][1] += 1
    return {k: (u, n) for k, (u, n) in counts.items()
            if n >= PROPER_MIN_COUNT and u / n >= PROPER_MIN_SHARE}


# ----------------------------------------------------- definíciók (számozott)

_NUM_START_RE = re.compile(r"(?:(?<=[\s;.,])|^)(\d{1,3})(?:/([A-Z]))?\.")
# a fogalom nem nyúlhat át a következő sorszámon ("... támogatás. 41.Mezőgazdasági ...")
_NUM_TERM_RE = re.compile(
    rf"\s*(?:[a-z]\)\s*)?([{LETTERS}(](?:(?!\.\s*\d)[^:;§\n]){{0,110}}?):\s"
)

def _plausible_term(term):
    words = term.split()
    return 1 <= len(words) <= 12 and "§" not in term and not re.search(r"\d{4}", term)

def extract_numbered_definitions(text):
    """Értelmező rendelkezés: "1. adóbiztosíték: ...; 2. állandó telephely: ...".

    Csak monoton növekvő sorszámú találatot fogad el, így a definíciók
    belsejében álló számok nem nyitnak új fogalmat. A "start" a sorszám kezdete.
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
    head = (text or "")[:300]
    return "alkalmazásában" in head and len(extract_numbered_definitions(text)) >= 5


# ----------------------------------------------- definíciók (hatókörrel)

_SCOPED_RE = re.compile(
    r"\b[Ee] (törvény|rész|fejezet|alcím|cím|§|bekezdés)(?:[^.:;()]{0,40}?)? alkalmazásában\s*:?\s*"
)
_LIST_ITEM_RE = re.compile(rf"(?:(?<=[\s;,])|^)([a-z]{{1,2}})\)\s*([{LETTERS}][^:;()§]{{1,90}}?):\s")
_SINGLE_TERM_RE = re.compile(rf"^([{LETTERS}][^:;.()§]{{1,90}}?):\s")
_PARA_RE = re.compile(r"\(\d+[a-z]?\)\s")

def extract_scoped_definitions(text):
    """"E fejezet alkalmazásában a) X: ...; b) Y: ..." és "E § alkalmazásában X: ..."."""
    out = []

    def emit(scope, term, body):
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
    p = _PARA_RE.search(text, start)
    end = p.start() if p else len(text)
    return min(end, start + limit)


# ------------------------------------------------------------ rövidítések

_ABBR_RE = re.compile(
    r"\((?:(?:[Ee] (törvény|fejezet|alcím|cím|§|bekezdés)) alkalmazásában\s*"
    r"(?:–[^()]{0,40}–\s*)?)?(?:a továbbiakban(?: együtt)?)?:\s*([^()]{1,80}?)\)"
)
_EXTERNAL_RE = re.compile(
    r"(\btv\.|törvény|irányelv|rendelet|[Kk]ódex|\bvhr\.)\s*$|^Mód\d*\.?\s*(törvény)?$"
)
_ACT_ABBR_RE = re.compile(rf"^[A-ZÁÉÍÓÖŐÚÜŰ][{LETTERS}]{{1,14}}\.(?:\s[{LETTERS}]{{1,6}}\.)?$")

def classify_abbreviation(term):
    if _EXTERNAL_RE.search(term) or _ACT_ABBR_RE.match(term):
        return "external_act"
    return "concept"

def extract_abbreviations(text):
    """"(a továbbiakban: adó)", "(e § alkalmazásában a továbbiakban együtt: hitel)"."""
    out = []
    for m in _ABBR_RE.finditer(text):
        whole = m.group(0)
        if "továbbiakban" not in whole and "alkalmazásában" not in whole:
            continue
        # a záró pontot megtartjuk: a "Vám tv." pontja a jogszabály-rövidítés jele
        term = re.sub(r"\s+", " ", m.group(2)).strip(" ,;:")
        if not term or len(term.split()) > 8 or re.search(r"\d+\.\s*§", term):
            continue
        scope = SCOPE_WORDS.get(m.group(1), "law") if m.group(1) else "law"
        antecedent = text[max(0, m.start() - 160):m.start()].strip()
        antecedent = re.split(r"[.;]\s", antecedent)[-1]
        out.append({"term": term, "scope": scope, "antecedent": antecedent,
                    "kind": classify_abbreviation(term)})
    return out


# --------------------------------------------------------------- szakaszcímek

def propagate_titles(sections):
    """A § feletti alcím a következő alcímig vagy fejezetváltásig érvényes.

    sections: [(section_number, chapter, section_title)] tetszőleges sorrendben.
    Vissza: {section_number: (title, inherited)}; generikus címnél None.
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


# ------------------------------------------------------------------ összegek

_AMOUNT_RE = re.compile(
    r"(?<![\d/])(\d{1,3}(?:[  .]\d{3})+|\d+)(?:,(\d+))?\s*(millió\s*|ezer\s*)?(forint[a-záéíóöőúüű]*|Ft)(?![a-záéíóöőúüű])"
)
_PERCENT_RE = re.compile(r"(?<![\d/])(\d{1,3})(?:,(\d+))?\s*(%|százalék)")

_AMOUNT_MULT = {"millió": 1_000_000, "ezer": 1000}

def _sentence(text, start, end, limit=320):
    left = max(text.rfind(". ", 0, start), text.rfind("; ", 0, start))
    right_c = [p for p in (text.find(". ", end), text.find("; ", end)) if p != -1]
    right = min(right_c) if right_c else len(text)
    s = text[left + 2 if left >= 0 else 0:right + 1].strip()
    if len(s) > limit:
        mid = (start + end) // 2 - (left + 2 if left >= 0 else 0)
        s = s[max(0, mid - limit // 2):mid + limit // 2].strip()
    return s

def extract_amounts(text):
    out = []
    for m in _AMOUNT_RE.finditer(text):
        whole = re.sub(r"[\s.]", "", m.group(1))
        value = round(float(f"{whole}.{m.group(2) or 0}") * _AMOUNT_MULT.get((m.group(3) or "").strip(), 1), 2)
        value = int(value) if value.is_integer() else value
        if value < 100:
            continue
        label = f"{value:,}".replace(",", " ").replace(".", ",") + " Ft"
        out.append({"kind": "huf", "value": value, "label": label,
                    "sentence": _sentence(text, m.start(), m.end())})
    for m in _PERCENT_RE.finditer(text):
        val = float(f"{m.group(1)}.{m.group(2) or 0}")
        if val > 100:
            continue
        label = (f"{val:g}".replace(".", ",")) + "%"
        out.append({"kind": "percent", "value": val, "label": label,
                    "sentence": _sentence(text, m.start(), m.end())})
    return out


# ------------------------------------------------------------------ idf

# hub-fogalom: a törvény szakaszainak ennél nagyobb részében említett ("adó", "Adóalany"); egy helyen
# definiálva (is_hub), a kg.search (említés-jelölt) és a kg.cooccur (hub-kizárás) is ezt használja
HUB_MAX_DF_RATIO = 0.10

def is_hub(df, n_sections):
    return df > HUB_MAX_DF_RATIO * max(1, n_sections)

def idf(df, n_docs):
    return math.log((1 + n_docs) / (1 + df)) + 1.0


# ------------------------------------------------- csomópontkulcs, illesztő

def key_topic(key):
    # "concept:AFA:…", "section:AFA:188. §", "law:AFA" -> "AFA"
    return key.split(":")[1]

def is_law_wide(props):
    # a "(e § alkalmazásában a továbbiakban: vagyon)" típusú fogalom csak a saját szakaszában él,
    # törvényszintű említés-keresésbe nem kerülhet
    return any(s not in ("section", "paragraph") for s in props.get("scopes", []))

def law_wide_concepts(nodes, topic):
    """[(kulcs, címke)] a téma törvényszintű fogalmaira; nodes: {kulcs: {"type", "label", "props"}}."""
    return [(k, n["label"]) for k, n in nodes.items()
            if n["type"] == "concept" and k.startswith(f"concept:{topic}:") and is_law_wide(n["props"])]

def matcher_from_nodes(items, nodes):
    # a tulajdonnév-jelölést (case_sensitive) a csomópont hordozza, így a build és a kg.search ugyanazt az
    # illesztőt építi fel; a ConceptMatcher indexe rendezett, az items sorrendje nem számít
    return ConceptMatcher(items, {k for k, _ in items if nodes[k]["props"].get("case_sensitive")})
