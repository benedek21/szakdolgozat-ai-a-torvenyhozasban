import datetime
import json
import os
from collections import Counter

import psycopg2
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Gráf · Jog(A)I", page_icon="§", layout="wide")

DB_URL = os.getenv("DATABASE_URL")
LAW_LABEL = {"AFA": "ÁFA", "SZJA": "SZJA"}
NODE_COLORS = {"law": "#ef4444", "part": "#f97316", "chapter": "#eab308", "section": "#3B82F6",
               "concept": "#10B981", "external_act": "#a855f7", "amount": "#ec4899"}
NODE_NAMES = {"law": "törvény", "part": "rész", "chapter": "fejezet", "section": "szakasz", "concept": "fogalom",
              "external_act": "külső jogszabály", "amount": "összeg"}
NODE_INFO = {
    "law": "Az ÁFA vagy az SZJA törvény egésze.",
    "part": "A törvény legnagyobb szerkezeti egysége (például „HARMADIK RÉSZ”).",
    "chapter": "A rész alatti szerkezeti egység a címével (például „XIII. Fejezet”).",
    "section": "A törvény egy szakasza (§): a keresés és a hivatkozások alapegysége.",
    "concept": "Jogi fogalom a törvény szövegéből, gépi szabályokkal kinyerve: értelmező rendelkezésből, "
               "„a továbbiakban:” rövidítésből, illetve szakasz- vagy fejezetcímből.",
    "external_act": "Másik jogszabály, amelyet a törvény rövidítéssel említ (például Art.).",
    "amount": "A szövegben kimondott összeg, mérték vagy határidő (forint, százalék, nap, hónap). Minden érték egyszer "
              "szerepel, a szakaszok és a fogalmak erre mutatnak.",
}
# éltípus: (magyar név, mit jelent, a kiinduló csomópont felől, a cél felől)
EDGE_INFO = {
    "PART_OF": ("tagolás", "A törvény szerkezete: a szakasz a fejezet, a fejezet a rész, a rész a törvény része.",
                "Része ennek", "Részei"),
    "ABOUT": ("téma", "A szakasz erről a fogalomról szól: a fogalom a szakasz vagy a fejezet címéből származik.",
              "Témája", "Erről szóló szakaszok"),
    "MENTIONS": ("említés", "A fogalom előfordul a szakasz szövegében; a súly az előfordulások száma.",
                 "Említett fogalmak", "Említő szakaszok"),
    "DEFINES": ("meghatározás", "A szakasz meghatározza a fogalmat (értelmező rendelkezés vagy „a továbbiakban:” rövidítés).",
                "Meghatározott fogalmak", "Meghatározó szakasz"),
    "DEFINED_USING": ("definícióban szerepel", "Az egyik fogalom meghatározásának szövegében előfordul a másik fogalom.",
                      "Definíciójában szereplő fogalmak", "Fogalmak, amelyek definíciójában szerepel"),
    "SAME_TERM": ("azonos kifejezés", "Ugyanaz a kifejezés mindkét törvényben fogalom: híd az ÁFA és az SZJA között.",
                  "Ugyanez a másik törvényben", "Ugyanez a másik törvényben"),
    "CITES": ("hivatkozás", "Az egyik szakasz szövege hivatkozik a másikra (például „a 14. § (2) bekezdése szerint”).",
              "Hivatkozott szakaszok", "Rá hivatkozó szakaszok"),
    "INTERNAL": ("hivatkozás", "Az egyik szakasz szövege hivatkozik ugyanannak a törvénynek egy másik szakaszára.",
                 "Hivatkozott szakaszok", "Rá hivatkozó szakaszok"),
    "CROSS_LAW": ("ÁFA–SZJA hivatkozás", "Az egyik törvény szakasza a másik törvény egy szakaszára hivatkozik.",
                  "Hivatkozott szakaszok", "Rá hivatkozó szakaszok"),
    "REFERS_TO": ("jogszabály említése", "A szakasz egy másik jogszabályt említ a rövidítésével.",
                  "Említett jogszabályok", "Említő szakaszok"),
    "STATES_AMOUNT": ("összeget kimond", "A szakasz kimond egy összeget, mértéket vagy határidőt.",
                      "Kimondott összegek, mértékek", "Kimondó szakaszok"),
    "AMOUNT_OF": ("összeg vonatkozása", "Az összeg, mérték vagy határidő ugyanabban a mondatban áll, mint a fogalom: "
                  "erre a fogalomra vonatkozik.", "Erre a fogalomra vonatkozik", "Rá vonatkozó összegek, mértékek"),
    "RELATED": ("együttes előfordulás", "A két fogalom sokszor áll ugyanabban a mondatban vagy felsorolási pontban. "
                "Irány nélküli kapcsolat; a súly az együttállás erőssége (PMI).", "Gyakran együtt szerepel", "Gyakran együtt szerepel"),
    "EXEMPTS": ("mentesség", "Szövegmintából, kézzel ellenőrizve: „X mentes az Y alól”.", "Mentes ez alól", "Ez alól mentes"),
    "SUBTYPE_OF": ("minősülés", "Szövegmintából, kézzel ellenőrizve: „X Y-nak minősül”, vagyis X az Y egy fajtája.",
                   "Ennek minősül (tágabb fogalom)", "Ide tartozó szűkebb fogalmak"),
    "EXCLUDES": ("kivétel", "Szövegmintából, kézzel ellenőrizve: „X nem minősül Y-nak” vagy „Y, kivéve X”.",
                 "Kivételek (nem tartoznak alá)", "Ez alá nem tartozik"),
}
METRIC_INFO = {
    "pagerank": ("központiság (PageRank)", "Mennyire központi a csomópont: annál nagyobb, minél több és minél fontosabb "
                 "csomópont kapcsolódik hozzá."),
    "fokszám": ("kapcsolatok száma (fokszám)", "Hány éle van a csomópontnak."),
    "betweenness": ("hídszerep (betweenness)", "Milyen gyakran esik a csomópont más csomópontok közötti legrövidebb útra: "
                    "a magas érték összekötő szerepet jelez."),
    "df": ("előfordulás (df)", "Hány szakaszban fordul elő a fogalom."),
}
METHOD_INFO = {"structure": "a törvény szerkezetéből (tagolás, címek)", "regex": "szövegmintából, szó szerinti idézettel",
               "lexicon": "a fogalom szövegbeli előfordulásából", "citation": "a hivatkozások kinyeréséből",
               "cooccurrence": "az együttes előfordulásokból"}
LAW_COLORS = {"AFA": "#3B82F6", "SZJA": "#10B981"}


def edge_label(t):
    """Az éltípus felirata: ``magyar név (KÓD)``; ismeretlen típusnál maga a kód."""
    return f"{EDGE_INFO[t][0]} ({t})" if t in EDGE_INFO else t


def glossary(items):
    """Markdown-lista a súgóhoz: ``- **név**: magyarázat`` soronként."""
    return "\n".join(f"- **{name}**: {text}" for name, text in items)
PALETTE = ["#60a5fa", "#34d399", "#fbbf24", "#f87171", "#a78bfa", "#f472b6", "#22d3ee", "#a3e635", "#fb923c",
           "#e879f9", "#94a3b8", "#facc15", "#2dd4bf", "#c084fc", "#fda4af"]


@st.cache_data(ttl=600, show_spinner=False)
def query(sql, params=None):
    """Lefuttat egy SQL-lekérdezést saját kapcsolaton, és visszaadja a sorokat."""
    conn = psycopg2.connect(DB_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    finally:
        conn.close()


def kg_graph(run_id):
    """Egy tudásgráf-futás csomópontjai (metrikákkal) és élei a megjelenítéshez."""
    nodes = query("""
        SELECT n.id, n.node_type, n.node_key, n.label, l.topic, n.section_number,
               left(n.properties->>'definition', 600), n.properties->>'df', m.pagerank, m.degree, m.betweenness
        FROM kg_nodes n
        LEFT JOIN laws l ON l.id = n.law_id
        LEFT JOIN kg_node_metrics m ON m.node_id = n.id AND m.run_id = n.run_id
        WHERE n.run_id = %s ORDER BY n.id;""", (run_id,))
    edges = query("""
        SELECT src_node_id, dst_node_id, edge_type, method, weight, left(evidence, 240), source_section_number
        FROM kg_edges WHERE run_id = %s ORDER BY id;""", (run_id,))
    out_n = [{"id": i, "type": t, "key": k, "label": lbl, "law": topic, "section": sec, "definition": d, "df": df,
              "pagerank": pr, "degree": deg, "betweenness": bw}
             for i, t, k, lbl, topic, sec, d, df, pr, deg, bw in nodes]
    out_e = [{"from": s, "to": d, "type": t, "method": m, "weight": w, "evidence": ev, "source": src} for s, d, t, m, w, ev, src in edges]
    return out_n, out_e


def citation_graph(day):
    """A ``day`` napon hatályos hivatkozási gráf csomópontjai (metrikákkal) és élei a megjelenítéshez."""
    edges = query("""
        SELECT l.topic, sr.src_section_number, COALESCE(sr.dst_law_topic, l.topic), sr.dst_section_number,
               sr.ref_type, left(min(sr.raw_match), 200), count(*)
        FROM section_references sr JOIN laws l ON l.id = sr.law_id
        WHERE sr.ref_type IN ('internal', 'cross_law')
          AND sr.valid_from <= %(d)s AND (sr.valid_to IS NULL OR sr.valid_to >= %(d)s)
        GROUP BY 1, 2, 3, 4, 5 ORDER BY 1, 2, 3, 4;""", {"d": day})
    metrics = query("""
        SELECT l.topic, gm.section_number, gm.pagerank, gm.in_degree + gm.out_degree, gm.betweenness
        FROM graph_metrics gm JOIN laws l ON l.id = gm.law_id
        WHERE gm.snapshot_date = (SELECT max(snapshot_date) FROM graph_metrics WHERE snapshot_date <= %s);""", (day,))
    met = {(t, s): (pr, deg, bw) for t, s, pr, deg, bw in metrics}
    ids, nodes, out_e = {}, [], []

    def node(topic, sec):
        """A szakasz csomópontjának azonosítója; első előfordulásnál felveszi a csomópontot."""
        if (topic, sec) not in ids:
            ids[(topic, sec)] = len(ids) + 1
            pr, deg, bw = met.get((topic, sec), (None, None, None))
            nodes.append({"id": ids[(topic, sec)], "type": "section", "key": f"section:{topic}:{sec}",
                          "label": f"{LAW_LABEL.get(topic, topic)} {sec}", "law": topic, "section": sec,
                          "pagerank": pr, "degree": deg, "betweenness": bw})
        return ids[(topic, sec)]

    for st_, ss, dt, ds, rt, raw, n in edges:
        out_e.append({"from": node(st_, ss), "to": node(dt, ds), "type": rt.upper(), "method": "citation", "weight": n, "evidence": raw, "source": ss})
    return nodes, out_e


st.title("Gráf")
sb = st.sidebar
kind = sb.radio("Gráf", ["Tudásgráf (KG)", "Hivatkozási gráf"])

if kind == "Tudásgráf (KG)":
    runs = query("SELECT id, snapshot_date, builder_version FROM kg_runs WHERE status = 'ready' ORDER BY snapshot_date DESC, id DESC;")
    if not runs:
        st.warning("Nincs kész (ready) KG-futás.")
        st.stop()
    today = datetime.date.today()
    default = next((i for i, r in enumerate(runs) if r[1] <= today), 0)
    run = sb.selectbox("Futás", runs, index=default, format_func=lambda r: f"#{r[0]} · {r[1]} · {r[2]}" + (" (legutóbbi)" if r == runs[default] else ""))
    nodes, edges = kg_graph(run[0])
    ntypes = [t for t in NODE_COLORS if any(n["type"] == t for n in nodes)]
    etypes = sorted({e["type"] for e in edges})
    sel_n = sb.multiselect("Csomóponttípus", ntypes, default=ntypes, format_func=lambda t: NODE_NAMES.get(t, t),
                           help="A csomópont a gráf egy eleme (a térképen egy pont):\n\n" + glossary((NODE_NAMES[t], NODE_INFO[t]) for t in ntypes))
    sel_e = sb.multiselect("Éltípus", etypes, default=[t for t in etypes if t != "MENTIONS"], format_func=edge_label,
                           help="Az él két csomópont kapcsolata (a térképen egy vonal):\n\n" + glossary((edge_label(t), EDGE_INFO[t][1]) for t in etypes if t in EDGE_INFO)
                                + "\n\nAz említés (MENTIONS) élek alapból ki vannak kapcsolva: több ezer él, sűrű gombolyagot ad.")
    color_by = "type"
else:
    day = sb.date_input("Hatályossági dátum", datetime.date.today(), min_value=datetime.date(2010, 1, 1), max_value=datetime.date(2030, 12, 31))
    nodes, edges = citation_graph(day)
    etypes = sorted({e["type"] for e in edges})
    sel_n = ["section"]
    sel_e = sb.multiselect("Éltípus", etypes, default=etypes, format_func=edge_label,
                           help="A csomópontok a szakaszok, az élek a köztük lévő hivatkozások:\n\n" + glossary((edge_label(t), EDGE_INFO[t][1]) for t in etypes if t in EDGE_INFO))
    color_by = "law"

laws = sorted({n["law"] for n in nodes if n["law"]})
sel_l = sb.multiselect("Törvény", laws, default=laws, format_func=lambda t: LAW_LABEL.get(t, t))
size_by = sb.selectbox("Méret", ["pagerank", "fokszám", "betweenness"], format_func=lambda m: METRIC_INFO[m][0],
                       help="Mi szerint legyen nagyobb a csomópont pontja:\n\n" + glossary(METRIC_INFO[m] for m in ("pagerank", "fokszám", "betweenness")))
hide_iso = sb.checkbox("Izolált csomópontok elrejtése", value=True)
height = sb.slider("Gráf magassága (px)", 700, 1800, 1150, step=50)

keep = {n["id"] for n in nodes if n["type"] in sel_n and (n["law"] in sel_l or n["law"] is None)}
vis_e = [e for e in edges if e["type"] in sel_e and e["from"] in keep and e["to"] in keep]
deg = Counter()
for e in vis_e:
    deg[e["from"]] += 1
    deg[e["to"]] += 1
if hide_iso:
    keep = {i for i in keep if deg[i]}
vis_n = [n for n in nodes if n["id"] in keep]

etype_color = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(sorted({e["type"] for e in edges}))}
metric_key = {"pagerank": "pagerank", "fokszám": "degree", "betweenness": "betweenness"}[size_by]
data = {
    "nodes": [{"id": n["id"], "label": n["label"] if len(n["label"]) <= 40 else n["label"][:38] + "…",
               "full": n["label"], "type": NODE_NAMES.get(n["type"], n["type"]), "key": n["key"],
               "law": LAW_LABEL.get(n["law"], n["law"]), "definition": n.get("definition"), "df": n.get("df"),
               "pagerank": n.get("pagerank"), "degree": n.get("degree"), "betweenness": n.get("betweenness"),
               "value": n.get(metric_key) or 0,
               "color": (LAW_COLORS.get(n["law"], "#a3a3a3") if color_by == "law" else NODE_COLORS.get(n["type"], "#a3a3a3")),
               "shape": "dot"} for n in vis_n],
    "edges": [{"from": e["from"], "to": e["to"], "type": e["type"], "method": e["method"], "weight": e["weight"],
               "evidence": e["evidence"], "source": e["source"], "color": etype_color[e["type"]]} for e in vis_e],
    # jelmagyarázat: [felirat, szín, magyarázat]; az élnél a kód is
    "legend": ([[NODE_NAMES[t], NODE_COLORS[t], NODE_INFO[t]] for t in sel_n if t in NODE_COLORS] if color_by == "type"
               else [[LAW_LABEL.get(t, t), LAW_COLORS.get(t, "#a3a3a3"), f"A(z) {LAW_LABEL.get(t, t)} törvény szakaszai."] for t in sel_l]),
    "edgeLegend": [[EDGE_INFO.get(t, (t,))[0], etype_color[t], EDGE_INFO.get(t, (t, ""))[1], t] for t in sel_e],
    "edgeInfo": {t: {"name": v[0], "desc": v[1], "out": v[2], "in": v[3]} for t, v in EDGE_INFO.items()},
    "nodeInfo": {NODE_NAMES[t]: v for t, v in NODE_INFO.items()},
    "metricInfo": {k: {"name": v[0], "desc": v[1]} for k, v in METRIC_INFO.items()},
    "methodInfo": METHOD_INFO,
}
HTML = """
<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600&display=swap" rel="stylesheet">
<div id="wrap">
  <div id="bar"><input id="q" placeholder="Keresés címkére…"><button id="phys">Fizika: ki</button>
    <button id="fit">Teljes nézet</button><button id="help" title="Mit jelentenek a színek és a vonalak?">? Jelmagyarázat</button>
    <span id="status">Elrendezés…</span></div>
  <div id="legend"></div>
  <div id="main">
    <div id="net"></div>
    <div id="info"></div>
  </div>
</div>
<style>
  html, body { margin: 0; background: #0a0a0a; color: #d4d4d4; font-family: 'Montserrat', sans-serif; }
  * { border-radius: 0 !important; box-sizing: border-box; }
  #wrap { height: __H__px; display: flex; flex-direction: column; gap: 10px; }
  #bar { display: flex; gap: 8px; align-items: center; }
  #bar input, #bar button { height: 38px; font: 500 0.82rem 'Montserrat', sans-serif; color: #d4d4d4;
    background: #141414; border: 1px solid #262626; padding: 0 0.9rem; transition: border-color 0.15s ease; }
  #bar input { flex: 0 1 280px; min-width: 120px; outline: none; }
  #bar input::placeholder { color: #525252; }
  #bar input:focus, #bar button:hover { border-color: #3B82F6; color: #f5f5f5; }
  #bar button { cursor: pointer; }
  #status { margin-left: auto; color: #525252; font: 0.72rem 'JetBrains Mono', monospace; letter-spacing: 0.02em; }
  #legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 0.72rem; color: #737373; }
  #legend .item { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; cursor: pointer; }
  #legend .item:hover { color: #f5f5f5; }
  #info .q { border-bottom: 1px dotted #525252; cursor: help; }
  #info .desc { color: #a3a3a3; margin: 6px 0 10px; }
  #info dl { margin: 6px 0 14px; } #info dt { color: #e5e5e5; font-weight: 600; margin-top: 8px; }
  #info dd { margin: 2px 0 0; color: #a3a3a3; }
  #legend .dot { width: 8px; height: 8px; border-radius: 50% !important; }
  #legend .line { width: 14px; height: 2px; }
  #legend .sep { width: 1px; background: #262626; margin: 0 2px; }
  #main { flex: 1; min-height: 0; display: flex; border-top: 1px solid #1a1a1a; }
  #net { flex: 1 1 0; min-width: 0; min-height: 0; position: relative; overflow: hidden; }
  #info { flex: 0 0 300px; overflow-y: auto; padding: 14px 0 14px 18px; border-left: 1px solid #1a1a1a;
          font-size: 0.8rem; line-height: 1.6; }
  #info h3 { margin: 0 0 6px; font-size: 0.95rem; font-weight: 600; color: #f5f5f5; }
  #info .muted, #info .k { color: #525252; }
  #info .k { font: 0.7rem 'JetBrains Mono', monospace; }
  #info .def { margin: 8px 0; padding: 8px 10px; background: #111; border-left: 2px solid #10B981; color: #a3a3a3; }
  #info b { color: #a3a3a3; font-weight: 600; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; }
  #info ul { padding-left: 16px; margin: 4px 0 10px; }
  #info a { color: #60a5fa; cursor: pointer; text-decoration: none; }
  #info a:hover { color: #93c5fd; }
  #info .badge { display: inline-block; padding: 0 6px; margin-right: 6px; font-size: 0.68rem; border: 1px solid;
                 text-transform: uppercase; letter-spacing: 0.06em; }
  div.vis-tooltip { background: #141414 !important; color: #d4d4d4 !important; border: 1px solid #262626 !important;
    font: 0.75rem 'Montserrat', sans-serif !important; white-space: pre-wrap !important; max-width: 360px; padding: 6px 8px !important; }
  @media (max-width: 760px) {
    #status { display: none; } #legend { font-size: 0.66rem; gap: 2px 10px; } #bar button { padding: 0 0.6rem; }
    #main { flex-direction: column; } #info { flex: 0 0 240px; padding: 12px 0 0; border-left: none; border-top: 1px solid #1a1a1a; }
  }
</style>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<script>
const data = __DATA__;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmt = v => v === null || v === undefined ? "–" : (typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(5)) : esc(v));
document.getElementById("legend").innerHTML =
  data.legend.map(([k, c, d], i) => `<span class="item" data-n="${i}" title="${esc(d)}"><span class="dot" style="background:${c}"></span>${esc(k)}</span>`).join("") +
  '<span class="sep"></span>' +
  data.edgeLegend.map(([k, c, d, t], i) => `<span class="item" data-e="${i}" title="${esc(t)}: ${esc(d)}"><span class="line" style="background:${c}"></span>${esc(k)}</span>`).join("");
const edgeName = t => data.edgeInfo[t] ? data.edgeInfo[t].name : t;
const metric = (k, v) => `<span class="q" title="${esc(data.metricInfo[k].desc)}">${esc(data.metricInfo[k].name)}</span>: ${fmt(v)}`;
const HINT = `<div class="muted">Kattints egy csomópontra vagy élre a részletekért, a jelmagyarázat egy elemére a jelentéséért.<br><br>
  Görgetés: nagyítás · húzás: mozgatás · Enter a keresőben: ugrás a csomópontra.</div>`;
function showGlossary() {
  const row = (name, color, desc, code, line) => `<dt><span class="${line ? "line" : "dot"}" style="display:inline-block;width:${line ? 14 : 8}px;height:${line ? 2 : 8}px;
    background:${color};${line ? "" : "border-radius:50%!important;"}margin-right:6px;vertical-align:middle"></span>${esc(name)}${code ? ` <span class="k">${esc(code)}</span>` : ""}</dt><dd>${esc(desc)}</dd>`;
  info.innerHTML = `<h3>Jelmagyarázat</h3><div class="desc">A gráf pontjai a csomópontok (a színük a típusuk), a vonalak az élek: két csomópont kapcsolata.</div>
    <b>Csomópontok</b><dl>${data.legend.map(([k, c, d]) => row(k, c, d)).join("")}</dl>
    <b>Élek</b><dl>${data.edgeLegend.map(([k, c, d, t]) => row(k, c, d, t, true)).join("")}</dl>
    <b>Méret és mérőszámok</b><dl>${Object.values(data.metricInfo).map(m => `<dt>${esc(m.name)}</dt><dd>${esc(m.desc)}</dd>`).join("")}
    <dt>forrásszakasz</dt><dd>Az él melyik szakasz szövegéből származik; a szögletes zárójelben álló szám a listákban.</dd></dl>` + HINT;
}
document.getElementById("legend").addEventListener("click", ev => {
  const it = ev.target.closest(".item");
  if (!it) return;
  if (it.dataset.n !== undefined) { const [k, c, d] = data.legend[+it.dataset.n];
    info.innerHTML = `<h3>${esc(k)}</h3><span class="badge" style="color:${c};border-color:${c}">csomópont</span><div class="desc">${esc(d)}</div>` + HINT; }
  else { const [k, c, d, t] = data.edgeLegend[+it.dataset.e], ei = data.edgeInfo[t];
    info.innerHTML = `<h3>${esc(k)}</h3><span class="badge" style="color:${c};border-color:${c}">él</span><span class="k">${esc(t)}</span><div class="desc">${esc(d)}</div>` +
      (ei ? `<div class="muted">A kiinduló csomópontnál: „${esc(ei.out)}”, a célnál: „${esc(ei.in)}”.</div><br>` : "") + HINT; }
});
const byId = new Map(data.nodes.map(n => [n.id, n]));
const adj = new Map(data.nodes.map(n => [n.id, []]));
data.edges.forEach((e, i) => { e.id = i; adj.get(e.from).push(e); if (e.to !== e.from) adj.get(e.to).push(e); });
const el = document.getElementById("net"), info = document.getElementById("info");
const status = document.getElementById("status"), physBtn = document.getElementById("phys");
const ready = () => status.textContent = `${data.nodes.length} csomópont · ${data.edges.length} él`;
let view = null;

function showNode(id) {
  const n = byId.get(id), groups = {};
  for (const e of adj.get(id)) {
    const other = e.from === id ? e.to : e.from, out = e.from === id && e.to !== id, ei = data.edgeInfo[e.type];
    const g = (groups[`${e.type}|${out ? 1 : 0}`] ||= {title: ei ? (out ? ei.out : ei.in) : `${out ? "→" : "←"} ${e.type}`, type: e.type, list: []});
    g.list.push([other, e]);
  }
  let h = `<h3>${esc(n.full)}</h3><div><span class="badge q" style="color:${n.color};border-color:${n.color}" title="${esc(data.nodeInfo[n.type] || "")}">${esc(n.type)}</span>${esc(n.law || "")}</div>
    <div class="k">${esc(n.key)}</div>
    <div>${metric("pagerank", n.pagerank)} · ${metric("fokszám", n.degree)} · ${metric("betweenness", n.betweenness)}${n.df ? " · " + metric("df", +n.df) : ""}</div>`;
  if (n.definition) h += `<div class="def"><span class="k">definíció</span><br>${esc(n.definition)}</div>`;
  for (const {title, type, list} of Object.values(groups).sort((a, b) => a.title.localeCompare(b.title, "hu"))) {
    const ei = data.edgeInfo[type];
    h += `<div style="margin-top:6px"><b class="q" title="${esc(type)}${ei ? ": " + esc(ei.desc) : ""}">${esc(title)}</b> (${list.length})<ul>` + list.slice(0, 40).map(([o, e]) =>
      `<li><a onclick="focusNode(${o})">${esc(byId.get(o).full)}</a>${e.source ? ' <span class="k q" title="forrásszakasz: ebből a szakaszból származik az él">[' + esc(e.source) + "]</span>" : ""}</li>`).join("") +
      (list.length > 40 ? `<li class="muted">… még ${list.length - 40}</li>` : "") + "</ul></div>";
  }
  info.innerHTML = h;
}
function showEdge(id) {
  const e = data.edges[id], a = byId.get(e.from), b = byId.get(e.to), ei = data.edgeInfo[e.type];
  info.innerHTML = `<h3>${esc(edgeName(e.type))}</h3><span class="badge" style="color:${e.color};border-color:${e.color}">él</span><span class="k">${esc(e.type)}</span>
    ${ei ? `<div class="desc">${esc(ei.desc)}</div>` : ""}
    <div style="margin:6px 0"><a onclick="focusNode(${a.id})">${esc(a.full)}</a> ${e.type === "RELATED" ? "—" : "→"} <a onclick="focusNode(${b.id})">${esc(b.full)}</a></div>
    <div><b>Honnan</b> ${esc(data.methodInfo[e.method] || e.method)}</div>
    <div><b>Forrásszakasz</b> ${esc(e.source || "–")} · <b>súly</b> ${fmt(e.weight)}</div>
    ${e.evidence ? `<div class="def"><span class="k">idézet a törvényből</span><br>${esc(e.evidence)}</div>` : ""}`;
}
window.focusNode = id => { view.focus(id); showNode(id); };

function view2d() {
  const nodes = new vis.DataSet(data.nodes.map(n => ({...n, title: `${n.full}\\n${n.type}${n.law ? " · " + n.law : ""}`,
    color: {background: n.color, border: n.color, highlight: {background: "#f5f5f5", border: n.color}, hover: {background: n.color, border: "#f5f5f5"}}})));
  const edges = new vis.DataSet(data.edges.map(e => ({...e, title: `${edgeName(e.type)} (${e.type})` + (e.evidence ? "\\n" + e.evidence : ""),
    color: {color: e.color, opacity: 0.45, highlight: e.color, hover: e.color}})));
  const net = new vis.Network(el, {nodes, edges}, {
    layout: {randomSeed: 7, improvedLayout: data.nodes.length < 300},
    physics: {solver: "forceAtlas2Based", forceAtlas2Based: {gravitationalConstant: -38, centralGravity: 0.008,
              springLength: 70, springConstant: 0.06, avoidOverlap: 0.2}, stabilization: {iterations: 300, updateInterval: 20}},
    interaction: {hover: true, tooltipDelay: 120, hideEdgesOnDrag: true, keyboard: {enabled: true, bindToWindow: false}},
    nodes: {borderWidth: 1, font: {color: "#d4d4d4", size: 11, face: "Montserrat", strokeWidth: 3, strokeColor: "#0a0a0a"},
            scaling: {min: 4, max: 34, label: {enabled: true, min: 9, max: 22, drawThreshold: 7, maxVisible: 26}}},
    edges: {width: 0.7, smooth: false, arrows: {to: {enabled: true, scaleFactor: 0.35}}, selectionWidth: 2},
  });
  let physics = true;
  net.on("stabilizationProgress", p => status.textContent = `Elrendezés… ${Math.round(100 * p.iterations / p.total)}%`);
  let fitted = false;
  net.once("stabilizationIterationsDone", () => { net.setOptions({physics: false}); physics = false; ready(); net.fit(); fitted = true; });
  new ResizeObserver(() => { if (fitted) { net.redraw(); net.fit(); } }).observe(el);
  physBtn.onclick = () => { physics = !physics; net.setOptions({physics}); physBtn.textContent = "Fizika: " + (physics ? "be" : "ki"); };
  net.on("click", p => p.nodes.length ? showNode(p.nodes[0]) : p.edges.length ? showEdge(p.edges[0]) : null);
  return {fit: () => net.fit({animation: true}), focus: id => { net.selectNodes([id]); net.focus(id, {scale: 1.3, animation: true}); }};
}

info.innerHTML = HINT;
document.getElementById("help").onclick = showGlossary;
if (typeof vis === "undefined") status.textContent = "A vis-network nem töltődött be (CDN nem érhető el).";
else {
  view = view2d();
  document.getElementById("fit").onclick = () => view.fit();
  document.getElementById("q").addEventListener("keydown", ev => {
    if (ev.key !== "Enter") return;
    const q = ev.target.value.trim().toLowerCase();
    const hit = data.nodes.find(n => n.full.toLowerCase() === q) || data.nodes.find(n => n.full.toLowerCase().includes(q));
    if (hit) focusNode(hit.id); else status.textContent = "Nincs találat: " + ev.target.value;
  });
}
</script>
"""

components.html(HTML.replace("__H__", str(height - 10)).replace("__DATA__", json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")),
                height=height)
