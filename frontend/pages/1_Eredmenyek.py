import json
import os
import re
from pathlib import Path

import altair as alt
import pandas as pd
import psycopg2
import streamlit as st

st.set_page_config(page_title="Mérési eredmények · Jog(A)I", page_icon="§", layout="wide")

EVAL_DIR = Path("/app/embedder/eval_out_vegleges_v2")
REPORT = EVAL_DIR / "report.json"
SCORES = EVAL_DIR / "scores.json"     # a bíró és az NLI-módszer neve ennek a metájában van
MODES = {"rerank": "Rerank (alap)", "rerank_matched/kg": "Rerank, KG-méretű kontextus",
         "graphrag": "Hivatkozási gráf", "kg/full": "Tudásgráf (kg)"}
TYPES = {"ÖSSZES": "Összes kérdés", "multi_section": "Több szakaszos kérdések", "single_section": "Egy szakaszos kérdések"}
# a döntés típusa lehet a paired_stats időbeli bontása is (a summaryben nincs ilyen kulcs, ezért nem választható)
DEC_TYPES = {**TYPES, "nem_időbeli": "nem időbeli kérdések", "időbeli": "időbeli kérdések"}
RETRIEVAL_COLS = {"recall@5": "Recall@5", "recall@ctx": "Recall@ctx", "ndcg@10": "nDCG@10", "mrr": "MRR",
                  "context_chars": "Kontextus (kar.)", "relevant_per_1k": "Releváns / 1000 kar."}
TRIAD_COLS = {"context_relevance": "Context Rel.", "groundedness": "Groundedness", "answer_relevance": "Answer Rel."}
COL_HELP = {
    "_index": "A visszakeresési stratégia. A „KG-méretű kontextus” a rerank, kérdésenként akkora karakterkeretig "
              "feltöltve, amekkorát a tudásgráf-mód használt (méretkontroll).",
    "n": "A rekordok száma: kérdések × ismétlések. A visszakeresés determinisztikus, az ismétlés a generálást méri.",
    "Recall@5": "A releváns szakaszok hányad része van az első 5 találat között. A seed-keresés minőségét mutatja: "
                "magasabb érték = a lényeg már az első helyeken ott van.",
    "Recall@ctx": "A releváns szakaszok hányad része került be a teljes kontextusba (a gráfból behúzottakkal együtt). "
                  "Ez dönti el, hogy a generátor egyáltalán láthatta-e a választ; a gráfos módok ezen javíthatnak.",
    "nDCG@10": "Rangsorérzékeny pontosság az első 10 helyen (1 = ideális sorrend). Ha a recall azonos, ez mutatja meg, "
               "melyik mód teszi előrébb a releváns szakaszokat.",
    "MRR": "Az első releváns találat helyezésének reciproka, átlagolva (1 = mindig az első helyen). A gráfos módok "
           "ugyanazokat a seedeket használják, ezért itt alig térnek el a reranktől.",
    "Kontextus (kar.)": "A generátornak átadott szöveg átlagos hossza karakterben. Több kontextus több esélyt ad a "
                        "releváns szakaszra, de hígít és lassít; ezért kell a méretkontroll.",
    "Releváns / 1000 kar.": "Hatékonyság: hány releváns szakasz jut 1000 karakter kontextusra. Magasabb = tömörebb, "
                            "kevesebb zaj; a nagy kontextusú módok itt jellemzően rosszabbak.",
    "Context Rel.": "LLM-bíró (qwen2.5:7b) pontja 0–1: mennyire releváns a kontextus a kérdéshez. Alacsony érték "
                    "zajos, a kérdéstől elkalandozó kontextusra utal.",
    "Groundedness": "NLI-modell (mDeBERTa) pontja 0–1: a válasz állításainak mekkora része következik a kontextusból. "
                    "Alacsony érték = a válasz a forrásokon kívüli állításokat tartalmaz (hallucináció kockázata).",
    "Helyesség": "A számszerű várt válaszú kérdéseken: a válaszban szerepel-e a helyes érték (minden várt "
                 "értékcsoportból egy), 0–1. A többi kérdésen nincs ilyen pont.",
    "Answer Rel.": "LLM-bíró pontja 0–1: mennyire válaszol a generált szöveg a feltett kérdésre. A helyességet nem "
                   "méri, csak a kérdéshez illeszkedést.",
}
PAIRED_HELP = {
    "a": "Az összehasonlított mód (A).", "b": "Az alapmód, amihez A-t mérjük (B).",
    "role": "fő: az előre rögzített fő állítás tesztje; feltáró: kiegészítő összevetés; méretkontroll: triád a "
            "KG-méretű rerankkel szemben.",
    "metric": "A vizsgált metrika.", "n": "A párosított kérdések száma.",
    "mean_a": "A átlaga.", "mean_b": "B átlaga.",
    "mean_diff": "Kérdésenkénti A − B különbségek átlaga. Pozitív = A jobb.",
    "ci_low": "A különbség 95%-os bootstrap konfidencia-intervallumának alsó határa. Ha > 0, A megbízhatóan jobb.",
    "ci_high": "A 95%-os CI felső határa. Ha < 0, B megbízhatóan jobb; ha a CI átfedi a nullát, nincs kimutatható különbség.",
    "wilcoxon_p": "Wilcoxon előjeles rangpróba p-értéke (kétoldalú). Kicsi p = a különbség nem a véletlen műve.",
    "wilcoxon_p_holm_table": "Holm-korrigált p a kérdéstípuson belüli összes összevetésre (többszörös tesztelés "
                             "miatt); ezt kell 0,05-höz mérni.",
    "wins": "Hány kérdésnél volt A jobb.", "losses": "Hány kérdésnél volt B jobb.", "ties": "Döntetlen kérdések.",
}
METRIC_TEXT = {
    "recall@ctx": ("Recall@ctx", "Azonos karakterkeretben a KG több releváns szakaszt hoz-e be a kontextusba?"),
    "ndcg@10": ("nDCG@10", "A KG előrébb sorolja-e a releváns szakaszokat (rangsor-minőség az első 10 helyen)?"),
}


def explain(t):
    name = METRIC_TEXT.get(t["metric"], (t["metric"],))[0]
    d, lo, hi, p = t["mean_diff"], t["ci_low"], t["ci_high"], t["wilcoxon_p_holm_primary"]
    size = f"{abs(d) * 100:.1f} százalékponttal" if t["metric"].startswith("recall") else f"{abs(d):.3f} ponttal"
    out = (f"Átlagosan {size} {'magasabb' if d > 0 else 'alacsonyabb'} a KG {name}-értéke. "
           f"{t['n']} kérdésből {t['wins']} kérdésnél a KG volt jobb, {t['losses']} kérdésnél a rerank, "
           f"{t['ties']} kérdésnél egyforma. ")
    if lo > 0:
        out += (f"A konfidencia-intervallum teljes egészében nulla fölött van, és a korrigált p = {p:.3f} < 0,05: "
                "az előny nem a véletlen műve.")
    elif hi < 0:
        out += "A konfidencia-intervallum teljesen nulla alatt van: az azonos méretű rerank megbízhatóan jobb."
    else:
        out += (f"A konfidencia-intervallum ({lo:+.3f} … {hi:+.3f}) a nullát is tartalmazza, a korrigált p = {p:.3f}: "
                "a valódi különbség lehet nulla is, ezért ebből nem állítható, hogy a KG jobb.")
    return re.sub(r"(\d)\.(\d)", r"\1,\2", out)


VERDICT_ICON = {"a KG jobban választ": "✅", "nem választható szét a méret-hatástól": "➖",
                "a méret magyarázza, a rerank karakterenként jobb": "❌"}


@st.cache_data(ttl=600, show_spinner=False)
def load_graph_series():
    conn = psycopg2.connect(os.getenv("DATABASE_URL"))
    try:
        return pd.read_sql("""
            SELECT gm.snapshot_date AS datum, l.topic, gm.section_number, gm.in_degree, gm.out_degree, gm.pagerank,
                   gm.component_id
            FROM graph_metrics gm JOIN laws l ON l.id = gm.law_id
            WHERE gm.snapshot_date IN (SELECT valid_from FROM law_versions)
            ORDER BY 1, 2, 3;""", conn, parse_dates=["datum"])
    finally:
        conn.close()


@st.cache_data
def load_report(mtime):
    return json.loads(REPORT.read_text(encoding="utf-8"))


if not REPORT.exists():
    st.error(f"Nem található a mérési riport: {REPORT}")
    st.stop()

report = load_report(REPORT.stat().st_mtime)
meta, summary, paired = report["meta"], report["summary"], report["paired"]
scores_meta = json.loads(SCORES.read_text(encoding="utf-8")).get("meta", {}) if SCORES.exists() else {}

st.title("Mérési eredmények")
reps = meta.get("repeats") or 1
st.caption(f"Mérés: `{EVAL_DIR.name}` · {meta.get('question_count')} kérdés × {reps} ismétlés · "
           f"reranker: {meta.get('rerank_model')} · generátor: {meta.get('generator_model')} · "
           f"bíró: {scores_meta.get('judge_model', '–')} · groundedness: {scores_meta.get('groundedness_method', '–')}")

c1, c2 = st.columns([1, 3])
qtype = c1.selectbox("Kérdéstípus", list(TYPES), format_func=TYPES.get)


def row(mode, qtype):
    s = summary.get(f"{qtype}|{mode}")
    if not s:
        return None
    r, t = s["retrieval"], s.get("triad") or {}
    out = {"Mód": MODES[mode], "n": s["n"]}
    out.update({lbl: r.get(k) for k, lbl in RETRIEVAL_COLS.items()})
    out.update({lbl: t.get(k) for k, lbl in TRIAD_COLS.items()})
    out["Helyesség"] = s.get("correct")
    return out


df = pd.DataFrame([x for m in MODES if (x := row(m, qtype))]).set_index("Mód")
scores = [c for c in df.columns if c not in ("n", "Kontextus (kar.)")]

st.subheader("Módok összehasonlítása")
st.dataframe(df.style.format({**{c: "{:.3f}" for c in scores}, "Kontextus (kar.)": "{:,.0f}"}, na_rep="–")
             .highlight_max(subset=scores, props="background-color:#1e3a5f"), use_container_width=True,
             column_config={c: st.column_config.Column(help=h) for c, h in COL_HELP.items()})
st.caption("Az oszlopfejlécre állva rövid magyarázat jelenik meg. A legjobb érték oszloponként kiemelve.")
long = df[[RETRIEVAL_COLS["recall@ctx"], RETRIEVAL_COLS["ndcg@10"], *TRIAD_COLS.values()]].reset_index().melt(
    "Mód", var_name="Metrika", value_name="Érték")
st.altair_chart(alt.Chart(long).mark_bar().encode(
    x=alt.X("Metrika:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Mód:N", sort=list(MODES.values())),
    y=alt.Y("Érték:Q", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Mód:N", sort=list(MODES.values()), legend=alt.Legend(orient="bottom", title=None, labelLimit=320),
                    scale=alt.Scale(range=["#737373", "#a3a3a3", "#3B82F6", "#10B981"])),
    tooltip=["Mód", "Metrika", alt.Tooltip("Érték:Q", format=".3f")]).properties(height=300),
    use_container_width=True)

st.subheader("Mit hozott a gráf?")
cols = st.columns(2)
for col, mode in zip(cols, ("graphrag", "kg/full")):
    s = summary.get(f"{qtype}|{mode}")
    if not s:
        continue
    r = s["retrieval"]
    pulled_rel, pulled_noise = r.get("graph_pulled_relevant_total", 0), r.get("graph_pulled_noise_total", 0)
    total = pulled_rel + pulled_noise
    with col:
        st.markdown(f"**{MODES[mode]}**")
        a, b, c = st.columns(3)
        a.metric("Segített", f"{r.get('graph_helped_ratio', 0):.0%}",
                 help=f"A rekordok ennyi részében hozott a gráf olyan releváns szakaszt, amit a seedek nem "
                      f"({r.get('graph_helped_count')}/{s['n']}).")
        b.metric("Behúzott releváns", f"{pulled_rel / reps:g}",
                 help="A gráfból behúzott releváns szakaszok száma a teljes kérdéskészleten (egy ismétlésre).")
        c.metric("Behúzott zaj", f"{pulled_noise / reps:g}",
                 help="A gráfból behúzott, nem releváns szakaszok száma a teljes kérdéskészleten (egy ismétlésre).")
        if total:
            st.progress(pulled_rel / total, text=f"Behúzott szakaszok pontossága: {pulled_rel / total:.0%}")

dec = paired.get("retrieval", {}).get("decision")
st.subheader("A fő állítás döntése")
if dec:
    st.markdown(
        f"**Állítás:** a tudásgráf jobb szakaszokat választ, mint az azonos méretű rerank-kontextus "
        f"({DEC_TYPES.get(dec['type'], dec['type'])}, `{dec['pair']}`).\n\n"
        "A gráfos módok több szöveget adnak a generátornak, ezért több releváns szakaszt akkor is behozhatnak, ha a gráf "
        "maga nem segít. A tisztességes összevetés ezért nem a sima rerank, hanem az a rerank, amelyet kérdésenként "
        "pontosan akkora karakterkeretig töltünk fel, amekkorát a tudásgráf használt. "
        + ("A teszt a több szakaszos kérdéseken fut, mert csak ott van mit a gráfnak hozzátennie: az egy szakaszos "
           "kérdéseket a keresés egyedül is megoldja. " if dec["type"] == "multi_section" else
           "A teszt az időbeli kérdések nélkül fut: ezek egy korábbi hatályállapotra kérdeznek, a mérés viszont a mai "
           "állapotban keres, a korábbi számértékeket csak a kg időbeli blokkja hozza (lásd lent), a rerank nem. " if dec["type"] == "nem_időbeli" else "")
        + "Két előre rögzített metrikát nézünk: **behoz-e több releváns szakaszt** (recall@ctx), "
        "és **jobb sorrendbe teszi-e őket** (nDCG@10).")
    won = [t["metric"] for t in dec["tests"] if t["verdict"] == "a KG jobban választ"]
    lost = [t["metric"] for t in dec["tests"] if t["metric"] not in won]
    if not lost:
        summary_text = ("A tudásgráf azonos kontextusméret mellett több releváns szakaszt hoz be, és jobb sorrendben: "
                        "az előny a gráf szerkezetéből jön, nem a nagyobb kontextusból.")
    elif not won:
        summary_text = ("Egyik metrikán sem mutatható ki előny: a gráfos mód javulása a sima rerankhez képest a nagyobb "
                        "kontextusnak tudható be.")
    elif won == ["ndcg@10"]:
        summary_text = ("Azonos keretben a tudásgráf nagyjából ugyanannyi releváns szakaszt hoz be, mint a rerank, de "
                        "jobb helyre sorolja őket. A recall-előny a sima rerankhez képest tehát főleg a nagyobb "
                        "kontextusból jön, a gráf saját hozzájárulása a jobb rangsor.")
    else:
        summary_text = (f"A tudásgráf {', '.join(won)} szerint kimutathatóan jobb, {', '.join(lost)} szerint viszont nem "
                        "különböztethető meg az azonos méretű reranktől.")
    ok = dec["overall"].startswith("teljesül")
    (st.success if ok else st.warning if dec["overall"].startswith("részleges") else st.error)(
        f"**Eredmény: {dec['overall']}.** {summary_text}")

    ci = pd.DataFrame(dec["tests"]).assign(label=lambda d: d["metric"].map(lambda m: METRIC_TEXT.get(m, (m,))[0]))
    base = alt.Chart(ci).encode(y=alt.Y("label:N", title=None, axis=alt.Axis(labelFontSize=12)))
    st.altair_chart((alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#737373", strokeDash=[4, 4]).encode(x="x:Q")
                     + base.mark_rule(strokeWidth=4).encode(
                         x=alt.X("ci_low:Q", title="KG − rerank különbség (pont: átlag, vonal: 95% CI)"), x2="ci_high:Q",
                         color=alt.Color("verdict:N", legend=None, scale=alt.Scale(
                             domain=list(VERDICT_ICON), range=["#10B981", "#a3a3a3", "#ef4444"])))
                     + base.mark_point(filled=True, size=110, color="#e5e5e5").encode(
                         x="mean_diff:Q", tooltip=[alt.Tooltip("label:N", title="metrika"),
                                                   alt.Tooltip("mean_diff:Q", format="+.3f", title="átlagos különbség"),
                                                   alt.Tooltip("ci_low:Q", format="+.3f", title="CI alsó"),
                                                   alt.Tooltip("ci_high:Q", format="+.3f", title="CI felső"),
                                                   alt.Tooltip("verdict:N", title="ítélet")]))
                    .properties(height=140), use_container_width=True)
    st.caption("Hogyan olvasd: a pont a kérdésenkénti különbségek átlaga, a vonal a 95%-os konfidencia-intervallum, a "
               "szaggatott vonal a nulla (nincs különbség). Ha a vonal teljesen a nullától jobbra van (zöld), a KG "
               "megbízhatóan jobb; ha átlépi a nullát (szürke), a különbség a mintából nem igazolható.")

    cols = st.columns(len(dec["tests"]))
    for col, t in zip(cols, dec["tests"]):
        name, meaning = METRIC_TEXT.get(t["metric"], (t["metric"], ""))
        with col:
            st.markdown(f"**{name}** {VERDICT_ICON.get(t['verdict'], '⚠️')}")
            st.caption(meaning)
            st.metric("Átlagos különbség (KG − rerank)", f"{t['mean_diff']:+.3f}",
                      help=f"A {t['n']} kérdés mindegyikén kiszámoljuk a KG és az azonos méretű rerank értékének különbségét, "
                           "és ezeket átlagoljuk. Pozitív = a KG jobb.")
            st.markdown(explain(t))
            st.markdown(
                f"- **95% bootstrap CI:** [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] "
                "— ebben a sávban van nagy valószínűséggel a valódi különbség\n"
                f"- **Wilcoxon p** = {t['wilcoxon_p']:.4f}, **Holm-korrigálva** {t['wilcoxon_p_holm_primary']:.4f} "
                "— 0,05 alatt a különbség nem a véletlen műve\n"
                f"- **előjelpróba p** = {t['sign_p']:.4f} — csak azt nézi, ki nyer többször\n"
                f"- **KG jobb / rosszabb / döntetlen:** {t['wins']} / {t['losses']} / {t['ties']} (n = {t['n']})\n"
                f"- **Ítélet:** {t['verdict']}")
    st.caption("Döntési szabály (a mérés előtt rögzítve): a KG akkor választ jobban, ha a CI alsó határa > 0 és a "
               "Holm-korrigált Wilcoxon p < 0,05; ha a CI átfedi a nullát, a különbség nem választható el a "
               "kontextusméret hatásától.")
    with st.expander("A statisztikai fogalmak röviden"):
        st.markdown(
            "- **Páros összehasonlítás:** ugyanazokat a kérdéseket futtatjuk mindkét móddal, és kérdésenként vesszük a "
            "különbséget. Így a kérdések nehézsége kiesik, csak a módok közti eltérés marad.\n"
            "- **Bootstrap konfidencia-intervallum (CI):** a kérdésekből 10 000-szer visszatevéssel újramintázunk, "
            "és mindegyik mintán kiszámoljuk az átlagos különbséget. A középső 95% adja a sávot. Ha a sáv nem "
            "tartalmazza a nullát, a különbség iránya biztos.\n"
            "- **Wilcoxon előjeles rangpróba:** megnézi, hogy a pozitív különbségek (a nagyságukat is figyelembe véve) "
            "túlsúlyban vannak-e. A p-érték annak esélye, hogy ekkora eltérés pusztán véletlenül adódjon.\n"
            "- **Holm-korrekció:** két tesztet futtatunk egyszerre, ezért nagyobb az esély egy véletlen „találatra”. "
            "A Holm-módszer ezt a p-értékek szigorításával ellensúlyozza; a döntéshez a korrigált p számít.\n"
            "- **Előjelpróba:** csak azt számolja, hányszor nyert a KG és hányszor a rerank, a különbség nagyságát nem. "
            "Kiegészítő ellenőrzés.\n"
            "- **Döntetlen:** a két mód ugyanazt az értéket adta. Sok döntetlen azt jelzi, hogy a kérdések nagy "
            "részénél a gráf nem változtatott az eredményen; a tesztek csak a maradékból dolgoznak.")
else:
    st.info("A riportban nincs döntési blokk.")

with st.expander("Páros tesztek (feltáró és triád)"):
    rows = paired.get("retrieval", {}).get("rows", []) + paired.get("triad", {}).get("rows", [])
    pt = pd.DataFrame([r for r in rows if r["type"] == qtype])
    if not pt.empty:
        pt = pt[["a", "b", "role", "metric", "n", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high",
                 "wilcoxon_p", "wilcoxon_p_holm_table", "wins", "losses", "ties"]]
        st.dataframe(pt.style.format(precision=3, na_rep="–"), use_container_width=True, hide_index=True,
                     column_config={c: st.column_config.Column(help=h) for c, h in PAIRED_HELP.items()})

CATS = {"fact": "Tény (számszerű vagy szabály)", "chain": "Lánc (több szakasz)", "definition": "Definíció",
        "list": "Felsorolás", "temporal": "Időbeli (korábbi hatályállapot)"}
with st.expander("Kategóriánként (feltáró, kis elemszám)"):
    crow = [{"Kategória": cname, "Mód": MODES[mode], "n": s["n"], "Recall@ctx": s["retrieval"].get("recall@ctx"),
             "nDCG@10": s["retrieval"].get("ndcg@10"), "Helyesség": s.get("correct"),
             "Groundedness": (s.get("triad") or {}).get("groundedness")}
            for cat, cname in CATS.items() for mode in MODES if (s := summary.get(f"cat:{cat}|{mode}"))]
    if crow:
        st.dataframe(pd.DataFrame(crow).style.format(precision=3, na_rep="–"), use_container_width=True,
                     hide_index=True)
    st.caption("Az időbeli kérdések a mai hatályállapotban futnak, a régi szövegverziót egyik mód sem látja. A kg "
               "időbeli változási blokkja a gráf korábbi futásaiban tárolt számértékeket teszi a kontextusba. "
               "5 kérdés: bemutatás, nem statisztikai állítás.")

ABLATION = EVAL_DIR / "retrieval_report.json"
if ABLATION.exists():
    with st.expander("A tudásgráf rétegei (abláció, csak visszakeresés)"):
        abl = json.loads(ABLATION.read_text(encoding="utf-8"))["summary"]
        arow = [{"Változat": k.split("|", 1)[1], **{lbl: v["retrieval"].get(m) for m, lbl in RETRIEVAL_COLS.items()}}
                for k, v in abl.items() if k.startswith(f"{qtype}|kg/")]
        if arow:
            st.dataframe(pd.DataFrame(arow).set_index("Változat").style.format(precision=3, na_rep="–"),
                         use_container_width=True)
        st.caption("A `full` az összes réteggel; a többi egy-egy réteget kapcsol ki (no_related: együttes előfordulási "
                   "élek, no_typed: típusos élek, no_concept_edges: minden fogalom–fogalom él, no_vector: vektoros "
                   "fogalomillesztés, no_cites: hivatkozási élek, no_cite_units: a hivatkozott bekezdés/pont chunkja helyett a "
                   "kérdéshez legközelebbi chunk, "
                   "no_timeline: időbeli változási blokk nélkül, community_v1–v3: Leiden-közösségek mint jelöltforrás, alapból ki; no_community: a régi mérésekben a v1 nélküli `full`). A súlyok előre rögzítettek, a mérés után nem hangoltuk őket.")

st.subheader("A hivatkozási gráf időben")
gm = load_graph_series()
if gm.empty:
    st.info("A graph_metrics táblában nincs verziódátumhoz tartozó pillanatkép.")
else:
    gm["szakasz"] = gm["topic"].map({"AFA": "ÁFA"}).fillna(gm["topic"]) + " " + gm["section_number"]
    g = gm.assign(izolalt=(gm["in_degree"] + gm["out_degree"] == 0)).groupby("datum").agg(
        csucs=("szakasz", "size"), el=("in_degree", "sum"), komp=("component_id", "nunique"), izol=("izolalt", "sum"))
    g["suruseg"] = g["el"] / (g["csucs"] * (g["csucs"] - 1))
    top = gm.sort_values(["datum", "pagerank", "szakasz"], ascending=[True, False, True]).groupby("datum").head(3)
    g["top3"] = top.groupby("datum")["szakasz"].agg(", ".join)
    first, last = g.iloc[0], g.iloc[-1]
    st.markdown(re.sub(r"(\d)\.(\d)", r"\1,\2",
        f"A hivatkozási gráf minden verzióváltás napjára külön pillanatkép ({len(g)} dátum, "
        f"{g.index[0]:%Y. %m. %d.} – {g.index[-1]:%Y. %m. %d.}). Csomópont az adott napon hatályos szakasz, él az adott "
        f"napon érvényes belső vagy ÁFA–SZJA hivatkozás. A gráf {first['csucs']} → {last['csucs']} szakaszra és "
        f"{first['el']} → {last['el']} élre nőtt, a sűrűség közben {first['suruseg']:.5f} → {last['suruseg']:.5f}: "
        "a törvények gyorsabban bővülnek, mint ahogy a szakaszok egymásra hivatkoznak."))
    metric_names = {"csucs": "Csomópontok (szakasz)", "el": "Élek (hivatkozás)", "komp": "Gyengén összefüggő komponensek",
                    "izol": "Izolált szakaszok", "suruseg": "Sűrűség"}
    cols = st.columns(3)
    for i, (m, name) in enumerate(metric_names.items()):
        cols[i % 3].altair_chart(alt.Chart(g[m].rename("ertek").reset_index()).mark_line(
            color="#3987e5", strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
            x=alt.X("datum:T", title=None, axis=alt.Axis(format="%Y")),
            y=alt.Y("ertek:Q", title=None, scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("datum:T", title="dátum", format="%Y-%m-%d"),
                     alt.Tooltip("ertek:Q", title=name, format=",.5~f")])
            .properties(title=name, height=170), use_container_width=True)
    st.caption("Minden kis ábra saját függőleges skálát használ (nem nulláról indul): a változás iránya összevethető, "
               "a nagysága a tengelyről olvasandó.")

    leaders = top["szakasz"].value_counts()
    pick = st.multiselect("Szakaszok PageRankje (legfeljebb 3)", sorted(gm["szakasz"].unique()),
                          default=list(leaders.index[:3]), max_selections=3)
    if pick:
        pr = gm[gm["szakasz"].isin(pick)]
        st.altair_chart(alt.Chart(pr).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
            x=alt.X("datum:T", title=None, axis=alt.Axis(format="%Y")),
            y=alt.Y("pagerank:Q", title="PageRank"),
            color=alt.Color("szakasz:N", sort=pick, title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=pick, range=["#3987e5", "#d95926", "#199e70"][:len(pick)])),
            tooltip=[alt.Tooltip("datum:T", title="dátum", format="%Y-%m-%d"), "szakasz:N",
                     alt.Tooltip("pagerank:Q", format=".5f"), alt.Tooltip("in_degree:Q", title="bejövő"),
                     alt.Tooltip("out_degree:Q", title="kimenő")]).properties(height=280), use_container_width=True)
        st.caption("Alapértelmezés: a verziódátumok top-3 PageRank-listáján leggyakrabban szereplő szakaszok. A PageRank "
                   "összege minden pillanatképen 1, így a gráf növekedésével az egyes értékek természetesen csökkennek; "
                   "a szakaszok egymáshoz mért sorrendje a beszédes.")

    with st.expander("Idősor táblázatban"):
        st.dataframe(g.reset_index().rename(columns={"datum": "Dátum", "csucs": "Csomópont", "el": "Él",
                                                     "komp": "Komponens", "izol": "Izolált", "suruseg": "Sűrűség",
                                                     "top3": "Top-3 PageRank"}),
                     use_container_width=True, hide_index=True,
                     column_config={"Dátum": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                    "Sűrűség": st.column_config.NumberColumn(format="%.5f")})
