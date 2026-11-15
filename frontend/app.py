import sys
import os
import html

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'embedder')))

import streamlit as st
import datetime
from rag import ask_structured_stream

st.set_page_config(page_title="Jog(A)I", page_icon="§", layout="wide", initial_sidebar_state="expanded",)

st.markdown("""
<style>
    /* ── Font ────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, .stMarkdown, .stTextInput input,
    .stSelectbox, .stTextArea textarea, .stChatMessage, h1, h2, h3, h4, h5, h6 {
        font-family: 'Montserrat', sans-serif !important;
    }
    code, pre, .stCode, [data-testid="stCodeBlock"] {
        font-family: 'JetBrains Mono', monospace !important;
    }

    [data-testid="stAppViewContainer"] [data-testid="stMain"] .block-container,
    [data-testid="block-container"] {
        max-width: 46rem !important;
        width: 100% !important;
    }
    [data-testid="stChatMessage"],
    [data-testid="stChatMessageContent"],
    [data-testid="stChatMessageContent"] > div,
    [data-testid="stChatMessageContent"] [data-testid="stVerticalBlock"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: 1 1 auto !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        display: block !important;
    }

    .stApp {
        background-color: #0a0a0a;
    }

    *, *::before, *::after {
        border-radius: 0 !important;
    }

    header[data-testid="stHeader"] {
        background-color: #0a0a0a !important;
        border-bottom: 1px solid #1a1a1a;
    }
    #MainMenu, footer, header .stDeployButton {
        display: none !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #111111 !important;
        border-right: 1px solid #1f1f1f !important;
        padding-top: 1.5rem;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e5e5e5 !important;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    section[data-testid="stSidebar"] label {
        color: #a3a3a3 !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #1f1f1f !important;
        margin: 1rem 0 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox > div > div {
        background-color: #1a1a1a !important;
        border: 1px solid #262626 !important;
        color: #e5e5e5 !important;
    }

    .stChatFloatingInputContainer {
        background-color: #0a0a0a !important;
        border-top: 1px solid #1a1a1a !important;
        padding-bottom: 1rem;
    }
    .stChatInputContainer {
        background-color: #141414 !important;
        border: 1px solid #262626 !important;
    }
    .stChatInputContainer textarea {
        background-color: #141414 !important;
        color: #e5e5e5 !important;
        font-size: 0.925rem !important;
    }
    .stChatInputContainer textarea::placeholder {
        color: #525252 !important;
    }

    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        border: none !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        overflow-wrap: break-word !important;
        word-break: normal !important;
        white-space: normal !important;
    }
    .stChatMessage p, .stChatMessage li {
        color: #d4d4d4 !important;
        font-size: 0.925rem;
        line-height: 1.7;
    }

    .streamlit-expanderHeader {
        background-color: #141414 !important;
        border: 1px solid #1f1f1f !important;
        color: #a3a3a3 !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .streamlit-expanderContent {
        background-color: #111111 !important;
        border: 1px solid #1f1f1f !important;
        border-top: none !important;
    }

    [data-testid="stMetric"] {
        background-color: #141414 !important;
        border: 1px solid #1f1f1f !important;
        padding: 0.75rem 1rem !important;
    }
    [data-testid="stMetricLabel"] {
        color: #737373 !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #e5e5e5 !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }

    .stCaption, [data-testid="stCaption"] {
        color: #525252 !important;
        font-size: 0.72rem !important;
        font-family: 'JetBrains Mono', monospace !important;
        letter-spacing: 0.02em;
    }

    .stButton > button {
        background-color: #141414 !important;
        border: 1px solid #262626 !important;
        color: #d4d4d4 !important;
        font-weight: 500 !important;
        font-size: 0.82rem !important;
        letter-spacing: 0.02em;
        padding: 0.5rem 1.25rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:hover {
        background-color: #1a1a1a !important;
        border-color: #3B82F6 !important;
        color: #f5f5f5 !important;
    }
    .stButton > button:active {
        transform: scale(0.98) !important;
    }

    .quick-prompt-btn > button {
        background-color: #111111 !important;
        border: 1px solid #1f1f1f !important;
        color: #a3a3a3 !important;
        font-size: 0.82rem !important;
        text-align: left !important;
        padding: 0.875rem 1.125rem !important;
        width: 100% !important;
        transition: all 0.15s ease !important;
    }
    .quick-prompt-btn > button:hover {
        background-color: #1a1a1a !important;
        border-color: #3B82F6 !important;
        color: #e5e5e5 !important;
    }

    .source-card {
        background-color: #111111;
        border: 1px solid #1f1f1f;
        padding: 0.875rem 1rem;
        margin-bottom: 0.375rem;
        transition: border-color 0.15s ease;
    }
    .source-card:hover {
        border-color: #262626;
    }
    .source-card .source-title {
        color: #e5e5e5;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.25rem;
    }
    .source-card .source-meta {
        color: #525252;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.02em;
    }
    .source-card .source-score {
        color: #3B82F6;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
    }
    .source-card .source-graph {
        color: #10B981;
        border: 1px solid #10B981;
        padding: 0 0.35rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .source-card .source-text {
        color: #737373;
        font-size: 0.8rem;
        line-height: 1.6;
        margin-top: 0.5rem;
        border-top: 1px solid #1a1a1a;
        padding-top: 0.5rem;
    }

    .welcome-container {
        max-width: 42rem;
        margin: 6rem auto 2rem auto;
        text-align: center;
        padding: 0 1rem;
    }
    .welcome-container h1 {
        font-size: 2rem !important;
        font-weight: 700 !important;
        color: #f5f5f5 !important;
        letter-spacing: -0.03em;
        margin-bottom: 0.5rem !important;
        line-height: 1.15 !important;
    }
    .welcome-container .welcome-sub {
        color: #525252;
        font-size: 0.875rem;
        font-weight: 400;
        line-height: 1.6;
        max-width: 28rem;
        margin: 0 auto 2.5rem auto;
    }
    .welcome-container .welcome-badge {
        display: inline-block;
        background-color: #141414;
        border: 1px solid #1f1f1f;
        color: #525252;
        font-size: 0.68rem;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.3rem 0.75rem;
        margin-bottom: 1.25rem;
    }

    ::-webkit-scrollbar {
        width: 6px;
    }
    ::-webkit-scrollbar-track {
        background: #0a0a0a;
    }
    ::-webkit-scrollbar-thumb {
        background: #262626;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #404040;
    }

    .stAlert {
        background-color: #141414 !important;
        border: 1px solid #1f1f1f !important;
        color: #a3a3a3 !important;
    }
</style>
""", unsafe_allow_html=True)

# a keresési módok belső azonosítója és megjelenített neve
MODE_LABELS = {"kg": "Tudásgráf", "graphrag": "Hivatkozási hálózat", "rerank": "rerank", "dense": "dense"}

with st.sidebar:
    st.markdown("### Beállítások")

    selected_search_mode = st.selectbox(
        "Keresési mód",
        options=list(MODE_LABELS),
        format_func=MODE_LABELS.get,
        index=0,
        help="A szemantikus keresés algoritmusának kiválasztása.",
    )

    retrieval_limit = st.slider("Találatok száma", min_value=2, max_value=8, value=5, help="Hány jogszabályi szakaszt használjon a rendszer kontextusként.")

    law_filter_option = st.selectbox(
        "Törvényszűrő",
        options=["Automatikus", "Csak ÁFA", "Csak SZJA", "Mindkettő"],
        index=0,
        help="Automatikus: a rendszer a kérdésből próbálja kikövetkeztetni.",
    )

    st.divider()

    historical_search = st.toggle("Historikus keresés")
    search_date = None
    if historical_search:
        search_date = st.date_input("Hatályossági dátum", datetime.date.today(), min_value=datetime.date(2010, 1, 1), max_value=datetime.date(2030, 12, 31))
        st.info(f"Keresés: {search_date} állapot szerint")
        if selected_search_mode == "kg":
            st.caption("Tudásgráf-mód: ha a dátumig nincs kész tudásgráf-futás, a keresés rerankra vált vissza.")

    st.divider()

    show_sources_text = st.toggle("Forráskontextus mutatása", value=True)
    show_triad = st.toggle("RAG Triad validáció")
    show_stats = st.toggle("Rendszer statisztikák")

    st.divider()
    if st.button("Új beszélgetés"):
        st.session_state.messages = []
        st.rerun()

    # Footer
    st.markdown(
        '<p style="color:#404040; font-size:0.68rem; font-family:JetBrains Mono, monospace; '
        'letter-spacing:0.04em; margin-top:2rem; text-transform:uppercase;">'
        'Jog(A)I v0.2 · Gemma3:4b · E5-Large</p>',
        unsafe_allow_html=True,
    )

LAW_FILTERS = {"Automatikus": None, "Csak ÁFA": "AFA", "Csak SZJA": "SZJA", "Mindkettő": ""}

TRIAD_METRICS = [
    ("context_relevance", "Context Relevance", "Mennyire releváns a visszakeresett jogszabályszöveg a kérdéshez (0–1)."),
    ("groundedness", "Groundedness", "Mennyire következik a válasz a forrásszövegekből — a hallucináció ellentéte (0–1)."),
    ("answer_relevance", "Answer Relevance", "Mennyire válaszolja meg a generált szöveg a feltett kérdést (0–1)."),
]


def _source_text(chunk_text: str, limit: int = 400) -> str:
    """A chunk szövege a fejlécsor nélkül, legfeljebb ``limit`` karakterre vágva."""
    lines = [ln.strip() for ln in chunk_text.splitlines() if ln.strip()]
    header = lines[0] if lines and " | " in lines[0] else None
    text = " ".join(ln for ln in lines if ln != header)
    return text[:limit] + "…" if len(text) > limit else text


def render_source_card(src: dict, show_text: bool = False):
    """Egy forrás kártyája: törvény, szakasz, hatály, pont (vagy „gráf” jelölés), kérésre a szöveggel."""
    esc = html.escape
    if src.get("similarity") is None:
        score_html = '<span class="source-score source-graph" title="A tudás-/hivatkozási gráfból behúzott szakasz">gráf</span>'
    else:
        score_html = f'<span class="source-score" title="Keresési találat, koszinusz-hasonlóság">{src["similarity"]:.3f}</span>'
    text_html = ""
    if show_text and src.get("chunk_text"):
        text_html = f'<div class="source-text">{esc(_source_text(src["chunk_text"]))}</div>'
    st.markdown(
        '<div class="source-card">'
        '<div style="display:flex; justify-content:space-between; align-items:baseline;">'
        f'<span class="source-title">{esc(str(src["law_name"]))} {esc(str(src["paragraph"]))}</span>{score_html}</div>'
        f'<div class="source-meta">{esc(str(src["valid_from"]))} – {esc(str(src["valid_to"]))}</div>'
        f'{text_html}</div>',
        unsafe_allow_html=True)


NODE_STYLE = {"seed": ('box', '#1e3a5f', '#3B82F6'), "graph": ('box', '#064e3b', '#10B981'), "concept": ('ellipse', '#451a03', '#F59E0B')}
LAW_LABEL = {"AFA": "ÁFA", "SZJA": "SZJA"}


def _dot(s: str) -> str:
    """Idézőjeles, escape-elt Graphviz-azonosító."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

def shown_edges(g: dict) -> list:
    """A megjelenített élek: a ``MENTIONS`` kimarad, ha ugyanazt a párt ``ABOUT`` él is köti."""
    about = {(e["src"], e["dst"]) for e in g["edges"] if e["type"] == "ABOUT"}
    return [e for e in g["edges"] if not (e["type"] == "MENTIONS" and (e["src"], e["dst"]) in about)]

def subgraph_dot(g: dict) -> str:
    """A válasz részgráfja Graphviz DOT-szövegként (szerep szerinti színekkel, éltípus szerinti vonallal)."""
    out = ['digraph G {', 'rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.6;',
           'node [style="filled,rounded" fontname="Helvetica" fontsize=10 fontcolor="#e5e5e5" penwidth=1.2];',
           'edge [fontname="Helvetica" fontsize=8 fontcolor="#737373" color="#525252" arrowsize=0.6];']
    for n in g["nodes"]:
        shape, fill, line = NODE_STYLE.get(n["role"], NODE_STYLE["graph"])
        label = n["label"]
        for code, name in LAW_LABEL.items():
            if label.startswith(code + " "):
                label = name + label[len(code):]
        label = label if len(label) <= 32 else label[:30] + "…"
        tip = n.get("why") or {"seed": "keresési találat", "concept": "illesztett fogalom"}.get(n["role"], "gráfból")
        out.append(f'{_dot(n["key"])} [label={_dot(label)} shape={shape} fillcolor="{fill}" color="{line}" ' f'tooltip={_dot(tip)}];')
    for e in shown_edges(g):
        style = 'style=dashed color="#404040"' if e["type"] == "MENTIONS" else ""
        label = "" if e["type"] in ("CITES", "MENTIONS") else f'label={_dot(e["type"])}'
        out.append(f'{_dot(e["src"])} -> {_dot(e["dst"])} [{label} {style}];')
    out.append("}")
    return "\n".join(out)


def render_subgraph(g: dict):
    """A válasz részgráfja egy lenyitható blokkban, jelmagyarázattal; él nélkül nem jelenik meg."""
    if not g or not g.get("nodes") or not g.get("edges"):
        return
    with st.expander(f"Részgráf ({len(g['nodes'])} csomópont, {len(shown_edges(g))} él)", expanded=False):
        st.caption("Kék: keresési találat (seed) · zöld: gráfból behúzott szakasz · narancs: illesztett fogalom. "
                   "Folytonos nyíl: hivatkozás (CITES) vagy típusos kapcsolat, szaggatott: említés.")
        st.graphviz_chart(subgraph_dot(g), use_container_width=True)


def render_triad(triad: dict):
    """A RAG-triád három pontja metrikakártyákként."""
    for col, (key, title, help_text) in zip(st.columns(3), TRIAD_METRICS):
        col.metric(title, "n.a." if triad[key] is None else f"{triad[key]:.2f}", help=help_text)


def render_stats(stats: dict):
    """A keresés statisztikája: mód, idők, chunkok, és gráfos módban a gráf adatai."""
    st.caption(
        f"{MODE_LABELS.get(stats['search_mode'], stats['search_mode'])} · "
        f"keresés {stats['search_time']:.0f}ms · "
        f"generálás {stats['generation_time']:.1f}s · "
        f"{stats['chunks_processed']} chunk"
    )

    g = stats.get("graph")
    if g and stats.get("search_mode") == "kg":
        concepts = ", ".join(f"{c['label']} ({c['via']})" for c in g.get("concepts", [])) or "–"
        if g.get("fallback_rerank"):
            st.caption(f"Tudásgráf: visszaváltás rerankra ({g.get('reason', 'nincs jelölt')}) · fogalmak: {concepts}")
        else:
            st.caption(
                f"Tudásgráf (run {g.get('kg_run_id')}): fogalmak: {concepts} · "
                f"{g.get('neighbours_kept')} szakasz ({g.get('neighbours_found')} jelöltből) · "
                f"{g.get('definitions', 0)} definíció · {g.get('facts', 0)} tény · {g.get('relations', 0)} kapcsolat · "
                f"{g.get('chars_used')}/{g.get('char_budget')} karakter"
            )
    elif g:
        if g.get("fallback_rerank"):
            st.caption("Gráf: nincs behúzható szomszéd, visszaváltás rerankra")
        elif g.get("used"):
            st.caption(
                f"Gráf: {g.get('seed_count')} seed · "
                f"{g.get('neighbours_kept')} szomszéd ({g.get('neighbours_found')} találatból) · "
                f"{g.get('edges_scanned')} él · "
                f"{g.get('chars_used')}/{g.get('char_budget')} karakter · "
                f"{g.get('ranking')}"
            )


def render_extras(msg: dict):
    """A válasz alatti blokkok: források, részgráf, triád, statisztika (élő válasznál és az előzményeknél ugyanaz)."""
    if msg.get("sources"):
        with st.expander("Hivatkozott jogszabályok", expanded=False):
            for src in msg["sources"]:
                render_source_card(src, show_text=show_sources_text)
    render_subgraph((msg.get("stats") or {}).get("graph"))
    if show_triad and msg.get("triad"):
        render_triad(msg["triad"])
    if show_stats and msg.get("stats"):
        render_stats(msg["stats"])


if "messages" not in st.session_state:
    st.session_state.messages = []

QUICK_PROMPTS = [
    "Mekkora az alanyi adómentesség felső értékhatára az ÁFA törvény szerint?",
    "Milyen feltételekkel vehető igénybe a 25 év alatti fiatalok SZJA kedvezménye?",
    "Hogyan kell kiszámítani az ingatlan értékesítéséből származó jövedelmet?",
    "Milyen szabályok vonatkoznak a tartós befektetésből származó jövedelem adómentességére?",
]

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-container">
        <div class="welcome-badge">Áfa · Szja · 2010–2027</div>
        <h1>Jog(A)I</h1>
        <div class="welcome-sub">
            Magyar jogszabályok szemantikus keresése és elemzése.
            Tegyen fel kérdést az ÁFA vagy SZJA törvénnyel kapcsolatban.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    for i, prompt_text in enumerate(QUICK_PROMPTS):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            if st.button(prompt_text, key=f"qp_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": prompt_text})
                st.rerun()


def generate_response(prompt: str) -> dict:
    """Lefuttatja a kérdést az oldalsáv beállításaival, és streamelve kiírja a választ.

    Visszatérés: az előzményekbe mentett üzenet (válasz, források, triád, statisztika).
    """
    stream = ask_structured_stream(
        query=prompt,
        target_date=search_date if historical_search else None,
        run_validation=show_triad,
        search_mode=selected_search_mode,
        limit=retrieval_limit,
        law_filter_override=LAW_FILTERS[law_filter_option],
    )
    with st.spinner(""):
        first = next((item for item in stream if item["type"] in ("sources", "done")), None) or {"type": "done"}

    if first["type"] == "done":
        # gárda vagy üres találat: nincs generálás, nincsenek források
        answer = first.get("answer", "")
        st.markdown(answer)
        return {"role": "assistant", "content": answer, "sources": first.get("sources") or [], "triad": first.get("triad"), "stats": first.get("stats")}

    captured = {}

    def token_stream():
        """A válasz szövegdarabjai a ``st.write_stream``-nek; a záró eseményt elmenti."""
        for item in stream:
            if item["type"] == "token":
                yield item["text"]
            elif item["type"] == "done":
                captured.update(item)

    answer = st.write_stream(token_stream())
    msg = {"role": "assistant", "content": answer, "sources": first["sources"], "triad": captured.get("triad"), "stats": captured.get("stats")}
    render_extras(msg)
    return msg


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_extras(msg)

if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    with st.chat_message("assistant"):
        st.session_state.messages.append(generate_response(st.session_state.messages[-1]["content"]))

if prompt := st.chat_input("Kérdezzen a jogszabályokról..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()
