# Együttes előfordulási fogalom–fogalom élek a tudásgráfhoz (LLM nélkül), a Microsoft GraphRAG
# Fast útjának (extract_graph_nlp → build_noun_graph → prune_graph) megfelelője.
# Az él típus és irány nélküli (RELATED): csak azt állítja, hogy a két fogalom ugyanabban az
# elemzési egységben (mondat, ill. bevezető rész + felsorolási pont; az értelmező rendelkezésben
# előbb számozott definíciónként vágva) szerepel, és ezt az idézett
# egység szó szerint igazolja. Új csomópont nem keletkezik.
# DB- és modellfüggetlen, önállóan tesztelhető:
#   docker compose run --rm embedder python /app/kg_cooccur.py
#
# Súly: a Microsoft-féle PMI-változat (graphrag/graphs/edge_weights.py, calculate_pmi_edge_weights):
#   pmi(x,y) = p(x,y) · log2( p(x,y) / (p(x)·p(y)) ),  p(x,y) = count(x,y) / Σcount,  p(x) = freq(x) / Σfreq
# a teljes jelöltgráfon (mindkét törvény együtt, a szűrők előtt), ahogy az MS is egy gráfon számol.
# Szűrők, ebben a sorrendben (rögzítve a mérés előtt):
#   1. count ≥ MIN_COUNT;  2. pmi > 0;
#   3. hub-kizárás: bármelyik végpont df / szakaszszám > HUB_MAX_DF_RATIO (MS remove_ego_nodes);
#   4. PMI < a megmaradt élek MIN_EDGE_WEIGHT_PCT-edik percentilise → kiesik (MS min_edge_weight_pct,
#      np.percentile lineáris interpolációval, a küszöbbel egyenlő él marad).

import math
from collections import Counter, defaultdict

import kg_lexicon as lx
import kg_patterns as kp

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
    beágyazás-szűréshez kellenek). A kg_build és a kg_relations (kgrel-v2) is ezt használja, így a
    RELATED élek egységei a DB-ből betöltött csomópontokból újra előállnak."""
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
    definíció sorszáma kerül. A kp.split_units nem változik: a kgpat-v1 eredménye ettől független.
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
    df: {fogalomkulcs: hány szakasz említi} (a kg_build _mentions lépése szerint);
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
    """A kg_build élének properties-e."""
    return {"count": e["count"], "pmi": e["pmi"], "sections": e["sections"],
            "evidence_more": e["evidence_more"], "path": e["path"], "cooc_version": COOC_VERSION}


# ---------------------------------------------------------------- önteszt

def _self_test():
    import json
    import random
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'OK ' if cond else 'HIBA'} {name}")
        ok &= bool(cond)

    vocab = [("concept:T:aam", "alanyi adómentesség"), ("concept:T:am", "adómentesség"),
             ("concept:T:aa", "adóalany"), ("concept:T:ing", "ingatlan"), ("concept:T:ber", "bérbeadás"),
             ("concept:T:szla", "számla"), ("concept:T:vam", "vámérték"), ("act:vam tv", "Vám tv.")]
    mt = lx.ConceptMatcher(vocab)

    u = unit_concepts("Az adóalany alanyi adómentességet választhat.", mt)
    check("beágyazás: a belső fogalom kiesik", list(u) == ["concept:T:aa", "concept:T:aam"])
    u = unit_concepts("Az alanyi adómentesség nem azonos az adómentességgel.", mt)
    check("beágyazás: önálló előfordulással marad", "concept:T:am" in u and "concept:T:aam" in u)
    u = unit_concepts("A Vám tv. szerinti vámérték az ingatlan.", mt)
    check("act: kulcs nem végpont", "act:vam tv" not in u and "concept:T:vam" in u)

    deftext = ("E törvény alkalmazásában 1. adóalany: aki ingatlant ad bérbe. 2.számla: a bizonylat; "
               "3.ingatlan: a föld. 4. bérbeadás: a használatba adás. 5. vámérték: az érték, "
               "a) a vámon; b) a határon.")
    du = units(deftext)
    check("értelmező rendelkezés: egység a számozott definíciók határán",
          [x["path"] for x in du] == ["", "1.", "2.", "3.", "4.", "5. a)", "5. b)"]
          and du[2]["text"] == "2.számla: a bizonylat;"
          and not any("concept:T:szla" in unit_concepts(x["text"], mt) and "concept:T:ing" in unit_concepts(x["text"], mt)
                      for x in du))
    check("nem definíciós szakasz: változatlan split_units",
          units(secs_text := "Az adóalany számlát ad. Az ingatlan bérbeadása.") == kp.split_units(secs_text))

    secs = [
        {"topic": "T", "section_number": "2. §", "law_id": 1,
         "content": "Az adóalany ingatlan bérbeadását végzi. Az adóalany ingatlan bérbeadásáról számlát ad."},
        {"topic": "T", "section_number": "10. §", "law_id": 1,
         "content": "Az ingatlan bérbeadása mentes. Mentes az adó alól: a) az ingatlan; b) a számla."},
        {"topic": "T", "section_number": "3. §", "law_id": 1,
         "content": "Az adóalany számlát állít ki. Az adóalany alanyi adómentességet választ."},
    ]
    many = {"concept:T:aa": 1, "concept:T:ing": 1, "concept:T:ber": 1, "concept:T:szla": 1, "concept:T:aam": 1}
    edges, rep = extract(secs, {"T": mt}, many, {"T": 100})
    fr, ct = Counter(), Counter()
    for s in secs:
        for un in kp.split_units(s["content"]):
            ks = list(unit_concepts(un["text"], mt))
            fr.update(ks)
            ct.update((ks[i], y) for i in range(len(ks)) for y in ks[i + 1:])
    check("párszámlálás: egységenként egyszer, felsorolásnál lead + pont",
          rep["units"] == 7 and ct[("concept:T:ber", "concept:T:ing")] == 3
          and ct[("concept:T:aa", "concept:T:szla")] == 2 and fr["concept:T:ing"] == 4)

    pm = pmi_weights(Counter({"a": 2, "b": 2, "c": 6}), Counter({("a", "b"): 2, ("a", "c"): 1, ("b", "c"): 1}))
    # p(a,b) = 2/4, p(a) = p(b) = 2/10 → 0.5 · log2(0.5 / 0.04) > 0;  p(a,c) = 1/4, p(a)p(c) = 0.12 → > 0
    check("PMI: képlet", abs(pm[("a", "b")] - 0.5 * math.log2(0.5 / 0.04)) < 1e-12)
    pm = pmi_weights(Counter({"a": 9, "b": 9, "c": 1, "d": 1}), Counter({("a", "b"): 1, ("c", "d"): 9}))
    check("PMI: előjel (a vártnál ritkább együttállás negatív)", pm[("a", "b")] < 0 < pm[("c", "d")])

    check("percentilis = np.percentile (lineáris)", percentile([1, 2, 3, 4, 5], 40) == 2.6
          and percentile([5, 1], 40) == 2.6 and percentile([7], 40) == 7)

    by_pair = {(e["src"], e["dst"]): e for e in edges}
    e = by_pair.get(("concept:T:ber", "concept:T:ing"))
    check("él: első előfordulás, rendezett szakaszlista, további idézetek",
          e is not None and e["section_number"] == "2. §" and e["sections"] == ["2. §", "10. §"]
          and e["count"] == 3 and len(e["evidence_more"]) == 2 and e["evidence_more"][1]["section"] == "10. §")
    check("szűrés: count < 2 kiesik", ("concept:T:aa", "concept:T:aam") not in by_pair)

    hub_df = dict(many, **{"concept:T:aa": 11})
    edges_h, rep_h = extract(secs, {"T": mt}, hub_df, {"T": 100})
    check("hub-kizárás: df/szakasz > 0,10 végpont élei kiesnek",
          rep_h["hubs_removed"] == ["concept:T:aa"]
          and not any("concept:T:aa" in (x["src"], x["dst"]) for x in edges_h)
          and rep_h["stages"]["hub"] < rep_h["stages"]["pmi_positive"])

    st = rep["stages"]
    check("szűrők monoton, percentilis-vágás a küszöb alattiakat dobja",
          st["candidates"] >= st["min_count"] >= st["pmi_positive"] >= st["hub"] >= st["weight_pct"]
          and all(x["pmi"] >= rep["weight_pct_threshold"] for x in edges))

    long_text = "Az adóalany " + "nagyon hosszú szöveg " * 30 + "után a számla."
    sp = unit_concepts(long_text, mt)
    ev = evidence_text(long_text, sp["concept:T:aa"], sp["concept:T:szla"], 120)
    check("idézet: messzi fogalmak két ablakban", len(ev) <= 120 and "adóalany" in ev and "számla" in ev)

    dumps = set()
    for seed in range(3):
        sh = secs[:]
        random.Random(seed).shuffle(sh)
        dumps.add(json.dumps(extract(sh, {"T": mt}, many, {"T": 100}), ensure_ascii=False, sort_keys=True))
    check("determinizmus: a bemenet sorrendjétől független, betűre azonos", len(dumps) == 1)

    print("kg_cooccur önteszt:", "OK" if ok else "HIBA")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
