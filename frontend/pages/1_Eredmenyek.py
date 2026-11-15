import json
import os
import re
import sys
from pathlib import Path

import altair as alt
import networkx as nx
import numpy as np
import pandas as pd
import psycopg2
import streamlit as st

st.set_page_config(page_title="Mérési eredmények · Jog(A)I", page_icon="§", layout="wide")

EVAL_DIR = Path("/app/embedder/eval_out")      # az evaluate_batch alapértelmezett kimenete: új mérés után magától frissül
REPORT = EVAL_DIR / "report.json"
SCORES = EVAL_DIR / "scores.json"     # a bíró és az NLI-módszer neve ennek a metájában van
GENERATIONS = EVAL_DIR / "generations.json"    # rekordonkénti értékek, a szóráshoz
MODES = {"rerank": "Rerank (alap)", "rerank_matched/kg": "Rerank, tudásgráf-méretű kontextus", "graphrag": "Hivatkozási hálózat", "kg/full": "Tudásgráf"}
TYPES = {"ÖSSZES": "Összes kérdés", "multi_section": "Több szakaszos kérdések", "single_section": "Egy szakaszos kérdések"}
# a döntés típusa lehet a paired_stats időbeli bontása is (a summaryben nincs ilyen kulcs, ezért nem választható)
DEC_TYPES = {**TYPES, "nem_időbeli": "nem időbeli kérdések", "időbeli": "időbeli kérdések"}
RETRIEVAL_COLS = {"recall@5": "Recall@5", "recall@ctx": "Recall@ctx", "ndcg@10": "nDCG@10", "mrr": "MRR",
                  "context_chars": "Kontextus (kar.)", "relevant_per_1k": "Releváns / 1000 kar."}
TRIAD_COLS = {"context_relevance": "Context Rel.", "groundedness": "Groundedness", "answer_relevance": "Answer Rel."}
COL_HELP = {
    "_index": "A visszakeresési stratégia. A „tudásgráf-méretű kontextus” a rerank, kérdésenként akkora karakterkeretig "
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
    "role": "fő: a fő állítás tesztje (a sima rerankkel szemben); méretkontroll: ugyanez a tudásgráf-méretű rerankkel "
            "szemben; feltáró: kiegészítő összevetés.",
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
    "recall@ctx": ("Recall@ctx", "A tudásgráf több releváns szakaszt hoz-e be a kontextusba, mint a rerank?"),
    "ndcg@10": ("nDCG@10", "A tudásgráf előrébb sorolja-e a releváns szakaszokat (rangsor-minőség az első 10 helyen)?"),
}


def explain(t):
    """Egy döntési teszt szöveges magyarázata: a különbség nagysága, nyerések, konfidencia-intervallum, ítélet."""
    name = METRIC_TEXT.get(t["metric"], (t["metric"],))[0]
    d, lo, hi, p = t["mean_diff"], t["ci_low"], t["ci_high"], t["wilcoxon_p_holm_primary"]
    size = f"{abs(d) * 100:.1f} százalékponttal" if t["metric"].startswith("recall") else f"{abs(d):.3f} ponttal"
    out = (f"Átlagosan {size} {'magasabb' if d > 0 else 'alacsonyabb'} a tudásgráf {name}-értéke. "
           f"{t['n']} kérdésből {t['wins']} kérdésnél a tudásgráf volt jobb, {t['losses']} kérdésnél a rerank, "
           f"{t['ties']} kérdésnél egyforma. ")
    if lo > 0:
        out += (f"A konfidencia-intervallum teljes egészében nulla fölött van, és a korrigált p = {p:.3f} < 0,05: az előny nem a véletlen műve.")
    elif hi < 0:
        out += "A konfidencia-intervallum teljesen nulla alatt van: a rerank megbízhatóan jobb."
    else:
        out += (f"A konfidencia-intervallum ({lo:+.3f} … {hi:+.3f}) a nullát is tartalmazza, a korrigált p = {p:.3f}: "
                "a valódi különbség lehet nulla is, ezért ebből nem állítható, hogy a tudásgráf jobb.")
    return re.sub(r"(\d)\.(\d)", r"\1,\2", out)

VERDICTS = ["a tudásgráf jobb", "nincs kimutatható különbség", "a rerank jobb"]


@st.cache_data(ttl=600, show_spinner=False)
def load_graph_series():
    """A hivatkozási gráf metrikái minden verziódátumra (az időbeli grafikonokhoz)."""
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
    """A mérési riport (``report.json``); az ``mtime`` csak a gyorsítótár kulcsa, így a fájl változásakor újratölt."""
    return json.loads(REPORT.read_text(encoding="utf-8"))


if not REPORT.exists():
    st.error(f"Nem található a mérési riport: {REPORT}")
    st.stop()

report = load_report(REPORT.stat().st_mtime)
meta, summary, paired = report["meta"], report["summary"], report["paired"]

st.title("Mérési eredmények")
reps = meta.get("repeats") or 1

c1, c2 = st.columns([1, 3])
qtype = c1.selectbox("Kérdéstípus", list(TYPES), format_func=TYPES.get)


def row(mode, qtype):
    """A módok összehasonlító táblázatának egy sora (mód és kérdéstípus); ha nincs adat, ``None``."""
    s = summary.get(f"{qtype}|{mode}")
    if not s:
        return None
    r, t = s["retrieval"], s.get("triad") or {}
    out = {"Mód": MODES[mode], "n": s["n"]}
    out.update({lbl: r.get(k) for k, lbl in RETRIEVAL_COLS.items()})
    out.update({lbl: t.get(k) for k, lbl in TRIAD_COLS.items()})
    out["Helyesség"] = s.get("correct")
    return out


@st.cache_data
def load_per_question(mtime):
    """Kérdésenkénti értékek a szóráshoz: az ismétlések átlaga a rekordokból.

    A riport csak átlagot tárol. Az ``mtime`` csak a gyorsítótár kulcsa.
    """
    sys.path.append("/app/embedder")
    import retrieval_metrics as rm
    sc = {(r["mode"], r.get("variant"), r["repeat"], r["question_id"]): r
          for r in json.loads(SCORES.read_text(encoding="utf-8"))["records"]} if SCORES.exists() else {}
    rows = []
    for r in json.loads(GENERATIONS.read_text(encoding="utf-8"))["records"]:
        s = sc.get((r["mode"], r.get("variant"), r["repeat"], r["question_id"]), {})
        rows.append({"mode": r["mode"] + (f"/{r['variant']}" if r.get("variant") else ""), "type": r["type"], "qid": r["question_id"],
                     **{lbl: r["retrieval"].get(k) for k, lbl in RETRIEVAL_COLS.items()},
                     **{lbl: s.get(k) for k, lbl in TRIAD_COLS.items()},
                     "Helyesség": rm.answer_correct(r["answer"], r["expected_patterns"]) if r.get("expected_patterns") else None})
    d = pd.DataFrame(rows)
    vals = [c for c in d.columns if c not in ("mode", "type", "qid")]
    d[vals] = d[vals].astype(float)
    return d.groupby(["mode", "type", "qid"])[vals].mean().reset_index()


df = pd.DataFrame([x for m in MODES if (x := row(m, qtype))]).set_index("Mód")
scores = [c for c in df.columns if c not in ("n", "Kontextus (kar.)")]
# szórás: a kérdésenkénti értékek korrigált tapasztalati szórása (n − 1) a kérdések között
std = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
if GENERATIONS.exists():
    pq = load_per_question(GENERATIONS.stat().st_mtime)
    pq = pq if qtype == "ÖSSZES" else pq[pq["type"] == qtype]
    std = pq.drop(columns=["type", "qid"]).groupby("mode").std().rename(index=MODES).reindex(index=df.index, columns=df.columns)
shown = df.astype(object)
for c in df.columns.drop("n"):
    f = "{:,.0f}" if c == "Kontextus (kar.)" else "{:.3f}"
    shown[c] = ["–" if pd.isna(m) else f.format(m) + ("" if pd.isna(s) else " ± " + f.format(s)) for m, s in zip(df[c], std[c])]
best = pd.DataFrame(np.where(df.eq(df.max()) & df.columns.isin(scores), "background-color:#1e3a5f", ""), index=df.index, columns=df.columns)

st.subheader("Módok összehasonlítása")
st.dataframe(shown.style.apply(lambda _: best, axis=None), use_container_width=True,
             column_config={c: st.column_config.Column(help=h) for c, h in COL_HELP.items()})
st.caption("A legjobb átlag oszloponként kiemelve. A ± utáni érték a "
           "szórás: a kérdésenkénti értékek (az ismétlések átlaga) korrigált tapasztalati szórása a kérdések között. "
           "A 0 és 1 közé szorított, sok szélső értéket felvevő mutatóknál (találati arány, helyesség) a szórás "
           "természeténél fogva nagy.")
long = df[[RETRIEVAL_COLS["recall@ctx"], RETRIEVAL_COLS["ndcg@10"], *TRIAD_COLS.values()]].reset_index().melt("Mód", var_name="Metrika", value_name="Érték")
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
        b.metric("Behúzott releváns", f"{pulled_rel / reps:g}", help="A gráfból behúzott releváns szakaszok száma a teljes kérdéskészleten (egy ismétlésre).")
        c.metric("Behúzott zaj", f"{pulled_noise / reps:g}", help="A gráfból behúzott, nem releváns szakaszok száma a teljes kérdéskészleten (egy ismétlésre).")
        if total:
            st.progress(pulled_rel / total, text=f"Behúzott szakaszok pontossága: {pulled_rel / total:.0%}")

dec = paired.get("retrieval", {}).get("decision")
st.subheader("1. állítás: jobb visszakeresés, mint a vektoros alap (rerank)")
if dec:
    st.markdown(
        f"**Állítás:** a tudásgráf-mód több releváns szakaszt ad a generátornak, és jobb sorrendben, mint a rendszer "
        f"rerank módja ({DEC_TYPES.get(dec['type'], dec['type'])}).\n\n"
        "Az összevetés alapja a rerank mód úgy, ahogy a rendszerben választható: vektoros keresés és újrarangsorolás, "
        "gráf nélkül. A tudásgráf-mód ugyanezekből a találatokból indul, és a gráf mentén további szakaszokat tesz a "
        "kontextusba, ezért a kontextusa hosszabb; hogy az előnyből mennyi a hosszabb kontextusé, azt lent a "
        "méretkontroll mutatja. "
        + ("A teszt a több szakaszos kérdéseken fut, mert csak ott van mit a gráfnak hozzátennie: az egy szakaszos "
           "kérdéseket a keresés egyedül is megoldja. " if dec["type"] == "multi_section" else
           "A teszt az időbeli kérdések nélkül fut: ezek egy korábbi hatályállapotra kérdeznek, a mérés viszont a mai "
           "állapotban keres, a korábbi számértékeket csak a tudásgráf időbeli blokkja hozza (lásd lent), a rerank nem. " if dec["type"] == "nem_időbeli" else "")
        + "Két előre rögzített metrikát nézünk: **behoz-e több releváns szakaszt** (recall@ctx), "
        "és **jobb sorrendbe teszi-e őket** (nDCG@10).")
    won = [t["metric"] for t in dec["tests"] if t["verdict"] == "a tudásgráf jobb"]
    lost = [t["metric"] for t in dec["tests"] if t["metric"] not in won]
    if not lost:
        summary_text = "A tudásgráf-mód több releváns szakaszt hoz be a kontextusba, mint a rerank, és jobb sorrendben."
    elif not won:
        summary_text = "Egyik metrikán sem mutatható ki előny a rerankhez képest."
    else:
        summary_text = (f"A tudásgráf {', '.join(won)} szerint kimutathatóan jobb, {', '.join(lost)} szerint viszont nem "
                        "különböztethető meg a reranktől.")
    ok = dec["overall"].startswith("teljesül")
    (st.success if ok else st.warning if dec["overall"].startswith("részleges") else st.error)(f"**Eredmény: {dec['overall']}.** {summary_text}")

    ci = pd.DataFrame(dec["tests"]).assign(label=lambda d: d["metric"].map(lambda m: METRIC_TEXT.get(m, (m,))[0]))
    base = alt.Chart(ci).encode(y=alt.Y("label:N", title=None, axis=alt.Axis(labelFontSize=12)))
    st.altair_chart((alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#737373", strokeDash=[4, 4]).encode(x="x:Q")
                     + base.mark_rule(strokeWidth=4).encode(
                         x=alt.X("ci_low:Q", title="Tudásgráf − rerank különbség (pont: átlag, vonal: 95% CI)"), x2="ci_high:Q",
                         color=alt.Color("verdict:N", legend=None, scale=alt.Scale(
                             domain=VERDICTS, range=["#10B981", "#a3a3a3", "#ef4444"])))
                     + base.mark_point(filled=True, size=110, color="#e5e5e5").encode(
                         x="mean_diff:Q", tooltip=[alt.Tooltip("label:N", title="metrika"),
                                                   alt.Tooltip("mean_diff:Q", format="+.3f", title="átlagos különbség"),
                                                   alt.Tooltip("ci_low:Q", format="+.3f", title="CI alsó"),
                                                   alt.Tooltip("ci_high:Q", format="+.3f", title="CI felső"),
                                                   alt.Tooltip("verdict:N", title="ítélet")]))
                    .properties(height=140), use_container_width=True)
    st.caption("A pont a kérdésenkénti különbségek átlaga, a vonal a 95%-os konfidencia-intervallum, a "
               "szaggatott vonal a nulla (nincs különbség). A vonal teljesen a nullától jobbra van, a tudásgráf "
               "megbízhatóan jobb.")

    cols = st.columns(len(dec["tests"]))
    for col, t in zip(cols, dec["tests"]):
        name, meaning = METRIC_TEXT.get(t["metric"], (t["metric"], ""))
        with col:
            st.markdown(f"**{name}**" + ("" if t["verdict"] in VERDICTS else " ⚠️"))
            st.caption(meaning)
            st.metric("Átlagos különbség (tudásgráf − rerank)", f"{t['mean_diff']:+.3f}",
                      help=f"A {t['n']} kérdés mindegyikén kiszámoljuk a tudásgráf és a rerank értékének különbségét, "
                           "és ezeket átlagoljuk. Pozitív = a tudásgráf jobb.")
            st.markdown(explain(t))
            st.markdown(
                f"- **95% bootstrap CI:** [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] "
                "— ebben a sávban van nagy valószínűséggel a valódi különbség\n"
                f"- **Wilcoxon p** = {t['wilcoxon_p']:.4f}, **Holm-korrigálva** {t['wilcoxon_p_holm_primary']:.4f} "
                "— 0,05 alatt a különbség nem a véletlen műve\n"
                f"- **előjelpróba p** = {t['sign_p']:.4f} — csak azt nézi, ki nyer többször\n"
                f"- **Tudásgráf jobb / rosszabb / döntetlen:** {t['wins']} / {t['losses']} / {t['ties']} (n = {t['n']})\n"
                f"- **Ítélet:** {t['verdict']}")
    st.caption("Döntési szabály: a tudásgráf akkor jobb, ha a CI alsó határa > 0 és a Holm-korrigált Wilcoxon p < 0,05; ha a CI "
               "átfedi a nullát, nincs kimutatható különbség. A küszöbök a mérés előtt rögzültek; az összehasonlítási "
               "alap a 2026-11-11-i mérés után változott az azonos méretű rerankről a rendszer rerank módjára.")
    ctrl = [r for r in paired["retrieval"]["rows"] if r["role"] == "méretkontroll" and r["type"] == dec["type"]
            and r["metric"] in METRIC_TEXT]
    if ctrl:
        st.markdown("**Méretkontroll: honnan jön az előny?** Ha a rerank kontextusát kérdésenként akkorára töltjük fel, "
                    "amekkorát a tudásgráf használt, a különbség így alakul (tudásgráf − azonos méretű rerank):\n\n"
                    + "\n".join(re.sub(r"(\d)\.(\d)", r"\1,\2",
                        f"- **{METRIC_TEXT[r['metric']][0]}:** {r['mean_diff']:+.3f}, 95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], "
                        f"Tudásgráf jobb / rosszabb / döntetlen: {r['wins']} / {r['losses']} / {r['ties']}") for r in ctrl)
                    + "\n\n" + ("A konfidencia-intervallum itt a nullát is tartalmazza: a szakaszok számában mért előny a "
                                "hosszabb kontextusból jön, azonos hossz mellett a gráf ugyanannyi releváns szakaszt hoz, mint a "
                                "rerank további találatai." if all(r["ci_low"] <= 0 <= r["ci_high"] for r in ctrl) else
                                "Az előny (legalább részben) azonos kontextushossz mellett is megmarad."))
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
            "- **Előjelpróba:** csak azt számolja, hányszor nyert a tudásgráf és hányszor a rerank, a különbség nagyságát nem. "
            "Kiegészítő ellenőrzés.\n"
            "- **Döntetlen:** a két mód ugyanazt az értéket adta. Sok döntetlen azt jelzi, hogy a kérdések nagy "
            "részénél a gráf nem változtatott az eredményen; a tesztek csak a maradékból dolgoznak.")
else:
    st.info("A riportban nincs döntési blokk.")

st.subheader("2. állítás: időbeli változások")
TEMPORAL_MODES = {**MODES, "kg/no_timeline": "Tudásgráf, változási blokk nélkül"}
trow = [{"Mód": name, "Helyes válasz": round(s["correct"] * s["correct_n"]), "Összes válasz": s["correct_n"], "Arány": s["correct"]}
        for mode, name in TEMPORAL_MODES.items() if (s := summary.get(f"cat:temporal|{mode}")) and s.get("correct_n")]
if trow:
    st.markdown(
        "**Állítás:** a tudásgráf helyesen válaszol arra, hogyan változott egy számszerű érték az évek során, a többi "
        "mód nem.\n\n"
        "Ezek a kérdések korábbi hatályállapotokra kérdeznek (például: hogyan változott egy értékhatár 2012 óta). A "
        "keresés minden módban a mai szövegben fut, ezért a gold szakaszt mindegyik megtalálja, a korábbi értékeket "
        "viszont csak a tudásgráf `[Időbeli változás]` blokkja teszi a kontextusba, a gráf korábbi futásaiból. A mérőszám "
        "ezért itt nem a találati arány, hanem a **válasz helyessége**: a válaszban szerepel-e minden várt érték.")
    tdf = pd.DataFrame(trow).set_index("Mód")
    st.dataframe(tdf.style.format({"Arány": "{:.0%}"}), use_container_width=True)
    kg_ok = tdf["Helyes válasz"].get(MODES["kg/full"])
    others = tdf["Helyes válasz"].drop(MODES["kg/full"], errors="ignore")
    if kg_ok is not None and not others.empty:
        n = tdf["Összes válasz"][MODES["kg/full"]]
        msg = (f"**Eredmény:** a tudásgráf {kg_ok}/{n} választ ad helyesen, a többi mód legfeljebb {others.max()}/{n}-t.")
        if "Tudásgráf, változási blokk nélkül" in others.index:
            msg += (f" Változási blokk nélkül a tudásgráf is csak {others['Tudásgráf, változási blokk nélkül']}/{n}: "
                    "a különbséget a blokk adja, nem a nagyobb kontextus.")
        (st.success if kg_ok > others.max() else st.warning)(msg)
    st.caption(f"A válaszok száma: időbeli kérdések × {reps} ismétlés. Kis elemszám, ezért ez bemutatás, nem "
               "statisztikai teszt.")
else:
    st.info("A riportban nincs időbeli kérdés helyességi pontja.")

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
        st.dataframe(pd.DataFrame(crow).style.format(precision=3, na_rep="–"), use_container_width=True, hide_index=True)
    st.caption("Az időbeli kérdések a mai hatályállapotban futnak, a régi szövegverziót egyik mód sem látja. A tudásgráf "
               "időbeli változási blokkja a gráf korábbi futásaiban tárolt számértékeket teszi a kontextusba. "
               "Kis elemszám: bemutatás, nem statisztikai állítás.")

ABLATION = Path("/app/embedder/eval_out_ablacio/retrieval_report.json")      # külön mérés (--out-dir /app/eval_out_ablacio), csak a végleges készleten
if ABLATION.exists():
    with st.expander("A tudásgráf rétegei (abláció, csak visszakeresés)"):
        abl = json.loads(ABLATION.read_text(encoding="utf-8"))["summary"]
        arow = [{"Változat": k.split("|", 1)[1], **{lbl: v["retrieval"].get(m) for m, lbl in RETRIEVAL_COLS.items()}}
                for k, v in abl.items() if k.startswith(f"{qtype}|kg/")]
        if arow:
            st.dataframe(pd.DataFrame(arow).set_index("Változat").style.format(precision=3, na_rep="–"), use_container_width=True)
        st.caption("Külön mérés a végleges készlet 54 kérdésén. A `full` az összes réteggel; a többi egy-egy réteget kapcsol ki (no_related: együttes előfordulási "
                   "élek, no_typed: típusos élek, no_concept_edges: minden fogalom–fogalom él, no_vector: vektoros "
                   "fogalomillesztés, no_cites: hivatkozási élek, no_cite_units: a hivatkozott bekezdés/pont chunkja helyett a "
                   "kérdéshez legközelebbi chunk, "
                   "no_timeline: időbeli változási blokk nélkül). A súlyok előre rögzítettek, a mérés után nem hangoltuk őket.")

LAW_LABEL = {"AFA": "ÁFA", "SZJA": "SZJA"}
LOUVAIN_SEED = 42       # rögzített: a csoportok futásról futásra azonosak


@st.cache_data(ttl=600, show_spinner=False)
def load_citation_structure():
    """A ma hatályos hivatkozási gráf láncai és csoportjai; ugyanaz a csomópont- és élszűrés, mint a ``graph_analysis.py``-ban."""
    conn = psycopg2.connect(os.getenv("DATABASE_URL"))
    try:
        nodes = pd.read_sql("""
            WITH cur AS (SELECT DISTINCT ON (law_id) id, law_id FROM law_versions WHERE valid_from <= current_date ORDER BY law_id, valid_from DESC)
            SELECT l.topic, ls.section_number, ls.chapter_title, gm.pagerank
            FROM cur JOIN laws l ON l.id = cur.law_id JOIN law_sections ls ON ls.version_id = cur.id
            LEFT JOIN graph_metrics gm ON gm.law_id = cur.law_id AND gm.section_number = ls.section_number
                 AND gm.snapshot_date = (SELECT max(snapshot_date) FROM graph_metrics WHERE snapshot_date <= current_date)
            ORDER BY 1, 2;""", conn)
        edges = pd.read_sql("""
            SELECT l.topic AS src_topic, r.src_section_number, CASE WHEN r.ref_type = 'cross_law' THEN r.dst_law_topic ELSE l.topic END AS dst_topic,
                   r.dst_section_number, count(*) AS n
            FROM section_references r JOIN laws l ON l.id = r.law_id
            WHERE r.ref_type IN ('internal', 'cross_law') AND r.valid_from <= current_date AND (r.valid_to IS NULL OR r.valid_to >= current_date)
            GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4;""", conn)
        cites = pd.read_sql("""
            SELECT n.node_key AS dst, e.properties->'targets' AS targets
            FROM kg_edges e JOIN kg_nodes n ON n.id = e.dst_node_id
            WHERE e.edge_type = 'CITES' AND e.run_id = (SELECT id FROM kg_runs WHERE status = 'ready' AND snapshot_date <= current_date
                                                         ORDER BY snapshot_date DESC, id DESC LIMIT 1);""", conn)
    finally:
        conn.close()
    name = lambda t, s: f"{LAW_LABEL.get(t, t)} {s}"
    info = {name(t, s): (t, (ch or "").strip() or "(fejezetcím nélkül)", pr or 0.0) for t, s, ch, pr in nodes.itertuples(index=False)}
    G = nx.DiGraph()
    G.add_nodes_from(info)
    for st_, ss, dt, ds, n in edges.itertuples(index=False):
        a, b = name(st_, ss), name(dt, ds)
        if a in info and b in info and a != b:
            G.add_edge(a, b, weight=int(n))

    # láncok: a kölcsönös hivatkozások (erősen összefüggő komponensek) egy ponttá húzva, így a leghosszabb út jól definiált
    C = nx.condensation(G)
    label = {c: " ↔ ".join(sorted(C.nodes[c]["members"])) for c in C}
    depth, nxt = {}, {}
    for c in reversed(list(nx.lexicographical_topological_sort(C, key=lambda c: label[c]))):
        best = max(C.successors(c), key=lambda s: (depth[s], label[s]), default=None)
        depth[c], nxt[c] = (depth[best] + 1, best) if best is not None else (0, None)
    chains, used = [], set()
    for c in sorted(C, key=lambda c: (-depth[c], label[c])):
        path = [c]
        while nxt[path[-1]] is not None:
            path.append(nxt[path[-1]])
        if len(chains) == 5 or used & set(path):      # csak közös szakasz nélküli láncok, különben ugyanaz a lánc ismétlődne
            continue
        used.update(path)
        chains.append({"Hossz (él)": depth[c], "Lánc": " → ".join(label[p] for p in path)})
    node_depth = pd.Series({m: depth[c] for c in C for m in C.nodes[c]["members"]})
    cycles = sorted((len(C.nodes[c]["members"]) for c in C if len(C.nodes[c]["members"]) > 1), reverse=True)

    # csoportok: Louvain-modularitás az irányítatlan, hivatkozásszámmal súlyozott gráfon, az izolált szakaszok nélkül
    U = nx.Graph()
    for a, b, w in sorted(G.edges(data="weight")):
        U.add_edge(a, b, weight=w + (U[a][b]["weight"] if U.has_edge(a, b) else 0))
    comms = sorted(nx.community.louvain_communities(U, weight="weight", seed=LOUVAIN_SEED), key=lambda c: (-len(c), min(c)))
    groups = []
    for i, c in enumerate(comms, 1):
        ch = pd.Series([info[m][1] for m in c]).value_counts()
        groups.append({"Csoport": i, "Szakasz": len(c), "ÁFA": sum(info[m][0] == "AFA" for m in c), "SZJA": sum(info[m][0] == "SZJA" for m in c),
                       "Jellemző fejezet": f"{ch.index[0]} ({ch.iloc[0] / len(c):.0%})",
                       "Központi szakaszok (PageRank)": ", ".join(sorted(c, key=lambda m: (-info[m][2], m))[:3])})
    stats = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "isolated": G.number_of_nodes() - U.number_of_nodes(),
             "cycles": len(cycles), "cycle_max": cycles[0] if cycles else 0, "modularity": nx.community.modularity(U, comms, weight="weight"),
             "components": nx.number_connected_components(U)}

    # a hivatkozott egység szintje: a tudásgráf CITES élei a célszakaszon belüli bekezdést és pontot is tárolják
    units = [(d.split(":", 2)[1], d.split(":", 2)[2], u) for d, ts in cites.itertuples(index=False) for u in (ts or [])]
    top_units = pd.DataFrame(units, columns=["t", "s", "u"]).value_counts().head(8).reset_index(name="Hivatkozó szakasz")
    unit_stats = {"edges": len(cites), "with_unit": int(cites["targets"].notna().sum()),
                  "with_point": int(sum(any(not u.endswith(")") or re.search(r"[a-z]{1,2}\)$", u) for u in (ts or [])) for ts in cites["targets"])),
                  "top": [{"Hivatkozott egység": f"{name(t, s)} {u}", "Hivatkozó szakasz": int(n)} for t, s, u, n in top_units.itertuples(index=False)]}
    return chains, node_depth, pd.DataFrame(groups), stats, unit_stats


st.subheader("A hivatkozási háló szerkezete: láncok és csoportok")
chains, node_depth, groups, cs, us = load_citation_structure()
st.markdown(re.sub(r"(\d)\.(\d)", r"\1,\2",
    f"A ma hatályos gráf **{cs['nodes']} szakaszból és {cs['edges']} hivatkozási élből** áll; {cs['isolated']} szakasz se nem "
    f"hivatkozik, se rá nem hivatkoznak. **Láncok:** a leghosszabb hivatkozási lánc **{chains[0]['Hossz (él)']} él** hosszú "
    f"(A hivatkozik B-re, B hivatkozik C-re, …); {cs['cycles']} helyen szakaszok kölcsönösen, körben hivatkoznak egymásra "
    f"(a legnagyobb ilyen kör {cs['cycle_max']} szakasz), ezeket a lánc egy elemnek veszi. **Csoportok:** a Louvain-módszer "
    f"**{len(groups)} csoportot** talál, a modularitás **{cs['modularity']:.3f}** (0 körül nincs csoportszerkezet, 0,3 fölött "
    f"határozott); az összefüggő komponensek száma az izolált szakaszok nélkül {cs['components']}."))
a, b = st.columns(2)
with a:
    st.markdown("**A leghosszabb, közös szakasz nélküli hivatkozási láncok**")
    st.dataframe(pd.DataFrame(chains), use_container_width=True, hide_index=True)
    dist = node_depth.value_counts().sort_index().rename_axis("hossz").reset_index(name="szakasz")
    st.altair_chart(alt.Chart(dist).mark_bar(color="#3B82F6").encode(
        x=alt.X("hossz:O", title="a szakaszból induló leghosszabb lánc hossza (él)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("szakasz:Q", title="szakaszok száma"), tooltip=["hossz", "szakasz"]).properties(height=240), use_container_width=True)
with b:
    st.markdown("**A legnagyobb csoportok**")
    st.dataframe(groups.head(10), use_container_width=True, hide_index=True)
    size = groups.head(15).melt("Csoport", ["ÁFA", "SZJA"], var_name="Törvény", value_name="szakasz")
    st.altair_chart(alt.Chart(size).mark_bar().encode(
        x=alt.X("Csoport:O", title="csoport (méret szerint)", axis=alt.Axis(labelAngle=0)), y=alt.Y("szakasz:Q", title="szakaszok száma"),
        color=alt.Color("Törvény:N", scale=alt.Scale(domain=["ÁFA", "SZJA"], range=["#3B82F6", "#10B981"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Csoport", "Törvény", "szakasz"]).properties(height=240), use_container_width=True)
st.caption("Lánc: irányított út a hivatkozási gráfban; a hossza az élek száma. A kölcsönösen hivatkozó szakaszok (↔) egy elemnek "
           "számítanak, különben a leghosszabb út nem volna egyértelmű. Csoport: olyan szakaszhalmaz, amelyen belül sűrűbb a "
           f"hivatkozás, mint kifelé (Louvain, hivatkozásszámmal súlyozva, irány nélkül, rögzített véletlenmag: {LOUVAIN_SEED}). "
           "A csoportok jellemző fejezete azt mutatja, mennyire követik a törvény saját szerkezetét.")
st.markdown(f"**A hivatkozások szintje.** A hivatkozási gráf csomópontja a szakasz. A tudásgráf {us['edges']} hivatkozási éléből "
            f"**{us['with_unit']} ({us['with_unit'] / max(1, us['edges']):.0%})** a célszakaszon belüli bekezdést vagy pontot is megnevezi "
            f"(ebből {us['with_point']} pontot vagy alpontot); ezt az él tárolja, és a tudásgráf-mód a hivatkozott bekezdés szövegét "
            "adja a kontextusba. A többi hivatkozás a szakasz egészére mutat. A hivatkozó oldalon az egység a szakasz.")
st.dataframe(pd.DataFrame(us["top"]), use_container_width=False, hide_index=True)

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
    st.caption("Minden kis ábra saját függőleges skálát használ (nem nulláról indul): a változás iránya összevethető, a nagysága a tengelyről olvasandó.")

    leaders = top["szakasz"].value_counts()
    pick = st.multiselect("Szakaszok PageRankje (legfeljebb 3)", sorted(gm["szakasz"].unique()), default=list(leaders.index[:3]), max_selections=3)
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
