# Együttes előfordulási fogalom–fogalom élek a tudásgráfhoz (LLM nélkül), a Microsoft GraphRAG
# Fast útjának (extract_graph_nlp → build_noun_graph → prune_graph) megfelelője.
# Az él típus és irány nélküli (RELATED): csak azt állítja, hogy a két fogalom ugyanabban az
# elemzési egységben (mondat, ill. bevezető rész + felsorolási pont; az értelmező rendelkezésben
# előbb számozott definíciónként vágva) szerepel, és ezt az idézett
# egység szó szerint igazolja. Új csomópont nem keletkezik.
#
# Súly: a Microsoft-féle PMI-változat (graphrag/graphs/edge_weights.py, calculate_pmi_edge_weights):
#   pmi(x,y) = p(x,y) · log2( p(x,y) / (p(x)·p(y)) ),  p(x,y) = count(x,y) / Σcount,  p(x) = freq(x) / Σfreq
# a teljes jelöltgráfon (mindkét törvény együtt, a szűrők előtt), ahogy az MS is egy gráfon számol.
# Szűrők, ebben a sorrendben:
#   1. count ≥ MIN_COUNT;  2. pmi > 0;
#   3. hub-kizárás: bármelyik végpont df / szakaszszám > HUB_MAX_DF_RATIO (MS remove_ego_nodes);
#   4. PMI < a megmaradt élek MIN_EDGE_WEIGHT_PCT-edik percentilise → kiesik (MS min_edge_weight_pct,
#      np.percentile lineáris interpolációval, a küszöbbel egyenlő él marad).

import math
from collections import Counter, defaultdict

from kg import lexicon as lx
from kg import patterns as kp

COOC_VERSION = "kgcooc-v1"

MIN_COUNT = 2
HUB_MAX_DF_RATIO = lx.HUB_MAX_DF_RATIO
MIN_EDGE_WEIGHT_PCT = 40
EVIDENCE_CHARS = kp.EVIDENCE_CHARS
MAX_EVIDENCE_MORE = 2

FILTERS = ("min_count", "pmi_positive", "hub", "weight_pct")


def params():
    return {"version": COOC_VERSION, "min_count": MIN_COUNT, "hub_max_df_ratio": HUB_MAX_DF_RATIO,
            "min_edge_weight_pct": MIN_EDGE_WEIGHT_PCT, "pmi": "ms_calculate_pmi_edge_weights"}


# ------------------------------------------------------------ egységenkénti fogalmak

def matcher_for(nodes, topic):
    """Az egységbontás illesztője: a téma törvényszintű fogalmai és minden külső jogszabály (ezek csak a
    beágyazás-szűréshez kellenek). A kg.build ezt használja, így a RELATED élek egységei a DB-ből
    betöltött csomópontokból újra előállnak."""
    items = lx.law_wide_concepts(nodes, topic)
    items += [(k, n["label"]) for k, n in nodes.items() if n["type"] == "external_act"]
    return lx.matcher_from_nodes(items, nodes)


def unit_concepts(text, matcher):
    """Egység szövege → {kulcs: (kezdő, záró)} az első nem beágyazott előfordulással.

    Beágyazott az előfordulás, ha egy másik, hosszabb illesztett tartomány tartalmazza (az
    "adómentesség" az "alanyi adómentesség"-ben, a fogalom egy külső jogszabály nevében).
    A fogalom csak akkor esik ki, ha minden előfordulása beágyazott. Az act: kulcsok tartományként
    számítanak, de végpontként kimaradnak.
    """
    spans = matcher.find_spans(text, strict_case=True)
    out = {}
    for s, e, k in spans:
        if k.startswith("act:") or k in out:
            continue
        if any(o_s <= s and e <= o_e and (o_e - o_s) > (e - s) for o_s, o_e, _k in spans):
            continue
        out[k] = (s, e)
    return dict(sorted(out.items()))


def units(text):
    """A szakasz elemzési egységei: kp.split_units, de az értelmező rendelkezést előbb a számozott
    definíciók határán vágja ("…tartózkodik. 3.Külföldi …" a mondatbontásnak nem mondatvég, így a
    teljes definíciós szakasz néhány több tízezer karakteres egységgé állna össze). A path elejére a
    definíció sorszáma kerül.
    """
    text = text or ""
    if not lx.is_definition_section(text):
        return kp.split_units(text)
    defs = lx.extract_numbered_definitions(text)
    blocks = [("", text[:defs[0]["start"]])] + [
        (f"{d['number']}.", text[d["start"]:defs[i + 1]["start"] if i + 1 < len(defs) else len(text)])
        for i, d in enumerate(defs)]
    out = []
    for number, block in blocks:
        for u in kp.split_units(block):
            out.append(dict(u, path=f"{number} {u['path']}".strip()))
    return out


# ---------------------------------------------------------------- PMI, percentilis

def pmi_weights(freq, count):
    """MS calculate_pmi_edge_weights: {(x, y): pmi} a teljes jelöltgráfon."""
    total_freq = sum(freq.values())
    total_count = sum(count.values())
    out = {}
    for (x, y), c in sorted(count.items()):
        pxy = c / total_count
        out[(x, y)] = pxy * math.log2(pxy / ((freq[x] / total_freq) * (freq[y] / total_freq)))
    return out


def percentile(values, pct):
    """= np.percentile(values, pct) (lineáris interpoláció)."""
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * pct / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


# ---------------------------------------------------------------- idézet

def evidence_text(text, a, b, limit=EVIDENCE_CHARS):
    """Az egység szövege, ha hosszabb a limitnél, a két fogalom köré vágva; ha a kettő messzebb van
    egymástól, mint a limit, két szó szerinti ablak "…"-tel összefűzve."""
    lo, hi = min(a[0], b[0]), max(a[1], b[1])
    if len(text) <= limit or hi - lo <= limit:
        return kp._window(text, lo, hi, limit)
    first, second = sorted([a, b])
    half = (limit - 3) // 2
    return (kp._window(text[:second[0]], first[0], first[1], half).rstrip("…") + " … "
            + kp._window(text[first[1]:], second[0] - first[1], second[1] - first[1], half).lstrip("…"))


# ---------------------------------------------------------------- fő függvény

def _ordered(sections):
    # törvény, szakasz-sorrend, majd a bemeneti sorrend; így a bemenet permutációja nem számít
    idx = sorted(range(len(sections)), key=lambda i: (
        sections[i]["topic"], lx.section_sort_key(sections[i]["section_number"]),
        sections[i]["section_number"], sections[i].get("content") or ""))
    return [sections[i] for i in idx]


def extract(sections, matchers, df, n_sections, evidence_chars=EVIDENCE_CHARS):
    """Együttes előfordulási élek és szűrési riport.

    sections: [{"topic", "section_number", "content", ("law_id")}]; matchers: {topic: ConceptMatcher};
    df: {fogalomkulcs: hány szakasz említi} (a kg.build _mentions lépése szerint);
    n_sections: {topic: szakaszszám}.
    Vissza: (élek (src, dst) szerint rendezve, riport). Él: {"src", "dst", "topic", "law_id",
    "section_number", "path", "count", "pmi", "evidence", "sections", "evidence_more"}.
    """
    freq, count = Counter(), Counter()
    occ = defaultdict(list)          # (x, y) -> [(section, law_id, path, text, span_x, span_y)], ≤ 1 + MORE
    secs_of = defaultdict(set)
    n_units = 0
    for s in _ordered(sections):
        matcher = matchers[s["topic"]]
        for u in units(s.get("content")):
            n_units += 1
            found = unit_concepts(u["text"], matcher)
            keys = [k for k in found if lx.key_topic(k) == s["topic"]]
            freq.update(keys)
            for i, x in enumerate(keys):
                for y in keys[i + 1:]:
                    count[(x, y)] += 1
                    secs_of[(x, y)].add(s["section_number"])
                    if len(occ[(x, y)]) <= MAX_EVIDENCE_MORE:
                        occ[(x, y)].append((s["section_number"], s.get("law_id"), u["path"], u["text"],
                                            found[x], found[y]))

    pmi = pmi_weights(freq, count)
    stage = {"candidates": sorted(count)}
    kept = [p for p in stage["candidates"] if count[p] >= MIN_COUNT]
    stage["min_count"] = kept
    kept = [p for p in kept if pmi[p] > 0]
    stage["pmi_positive"] = kept

    def hub(k):
        return lx.is_hub(df.get(k, 0), n_sections.get(lx.key_topic(k), 0))

    kept = [p for p in kept if not hub(p[0]) and not hub(p[1])]
    stage["hub"] = kept
    threshold = percentile([pmi[p] for p in kept], MIN_EDGE_WEIGHT_PCT)
    kept = [p for p in kept if pmi[p] >= threshold]
    stage["weight_pct"] = kept

    edges = []
    for x, y in kept:
        first, *more = occ[(x, y)]
        sec, law_id, path, text, sx, sy = first
        edges.append({
            "src": x, "dst": y, "topic": lx.key_topic(x), "law_id": law_id, "section_number": sec,
            "path": path, "count": count[(x, y)], "pmi": pmi[(x, y)],
            "evidence": evidence_text(text, sx, sy, evidence_chars),
            "sections": sorted(secs_of[(x, y)], key=lambda n: (lx.section_sort_key(n), n)),
            "evidence_more": [{"section": m[0], "path": m[2], "text": evidence_text(m[3], m[4], m[5], evidence_chars)}
                              for m in more],
        })

    hubs = sorted({k for p in stage["pmi_positive"] for k in p if hub(k)})
    report = {
        "version": COOC_VERSION, "units": n_units, "concepts_in_units": len(freq),
        "stages": {name: len(stage[name]) for name in ("candidates",) + FILTERS},
        "weight_pct_threshold": threshold, "hubs_removed": hubs,
    }
    return edges, report


def edge_props(e):
    """A kg.build élének properties-e."""
    return {"count": e["count"], "pmi": e["pmi"], "sections": e["sections"],
            "evidence_more": e["evidence_more"], "path": e["path"], "cooc_version": COOC_VERSION}
