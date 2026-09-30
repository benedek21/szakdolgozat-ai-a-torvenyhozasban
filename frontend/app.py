import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'embedder')))

import streamlit as st
import datetime
from rag import ask_structured

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Jog(A)I",
    page_icon="§",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS: Montserrat + dark minimalist theme
# taste-skill principles: no emoji, sharp corners (border-radius: 0),
# Montserrat font, true dark (#0a0a0a), zinc/neutral palette, single
# blue accent, generous whitespace, no gratuitous shadows or gradients.
# ---------------------------------------------------------------------------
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

    /* ── LAYOUT FIX: a fő tartalmi oszlop és a chat-üzenet belső
       blokkjai teljes szélességet kapjanak. A Streamlit 1.32 néhány
       belső flex-gyereke min-width:auto miatt ~1 karakter szélesre
       zsugorodhat (függőleges tördelés). Ezt block-elrendezéssel és
       teljes szélességgel oldjuk fel, testid-független módon. */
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

    /* ── Global resets ───────────────────────────────────────── */
    .stApp {
        background-color: #0a0a0a;
    }
    /* Kill all border-radius globally – sharp / square aesthetic */
    *, *::before, *::after {
        border-radius: 0 !important;
    }

    /* ── Header bar: hide Streamlit default ───────────────────── */
    header[data-testid="stHeader"] {
        background-color: #0a0a0a !important;
        border-bottom: 1px solid #1a1a1a;
    }
    #MainMenu, footer, header .stDeployButton {
        display: none !important;
    }

    /* ── Sidebar ─────────────────────────────────────────────── */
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
    /* Sidebar toggle / select styling */
    section[data-testid="stSidebar"] .stSelectbox > div > div {
        background-color: #1a1a1a !important;
        border: 1px solid #262626 !important;
        color: #e5e5e5 !important;
    }

    /* ── Chat area ───────────────────────────────────────────── */
    .stChatFloatingInputContainer {
        background-color: #0a0a0a !important;
        border-top: 1px solid #1a1a1a !important;
        padding-bottom: 1rem;
    }
    /* Chat input box */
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

    /* ── Chat message bubbles ────────────────────────────────── */
    /* FONTOS: itt NEM írjuk felül a Streamlit natív flex-elrendezését
       (width / flex / max-width / margin / display) — a korábbi
       felülírások ütköztek a beépített emotion-stílusokkal, és a
       tartalmi oszlopot ~1 karakter szélesre préselték (függőleges
       tördelés). Csak színezést és biztonságos szövegtördelést állítunk. */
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
    /* Assistant messages */
    .stChatMessage p, .stChatMessage li {
        color: #d4d4d4 !important;
        font-size: 0.925rem;
        line-height: 1.7;
    }

    /* ── Expander (sources) ──────────────────────────────────── */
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

    /* ── Metrics (RAG Triad) ─────────────────────────────────── */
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

    /* ── Caption (stats bar) ─────────────────────────────────── */
    .stCaption, [data-testid="stCaption"] {
        color: #525252 !important;
        font-size: 0.72rem !important;
        font-family: 'JetBrains Mono', monospace !important;
        letter-spacing: 0.02em;
    }

    /* ── Buttons ─────────────────────────────────────────────── */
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

    /* ── Quick-prompt buttons (welcome screen) ───────────────── */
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

    /* ── Source card ──────────────────────────────────────────── */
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
    .source-card .source-text {
        color: #737373;
        font-size: 0.8rem;
        line-height: 1.6;
        margin-top: 0.5rem;
        border-top: 1px solid #1a1a1a;
        padding-top: 0.5rem;
    }

    /* ── Welcome hero ────────────────────────────────────────── */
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

    /* ── Scrollbar ────────────────────────────────────────────── */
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

    /* ── Info/Warning boxes ───────────────────────────────────── */
    .stAlert {
        background-color: #141414 !important;
        border: 1px solid #1f1f1f !important;
        color: #a3a3a3 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar – clean controls, no emoji
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Beállítások")

    selected_search_mode = st.selectbox(
        "KERESÉSI MÓD",
        options=["rerank", "hybrid", "dense", "mmr"],
        index=0,
        help="A szemantikus keresés algoritmusának kiválasztása.",
    )

    retrieval_limit = st.slider(
        "TALÁLATOK SZÁMA",
        min_value=2,
        max_value=8,
        value=3,
        help="Hány jogszabályi szakaszt használjon a rendszer kontextusként.",
    )

    law_filter_option = st.selectbox(
        "TÖRVÉNYSZŰRŐ",
        options=["Automatikus", "Csak ÁFA", "Csak SZJA", "Mindkettő"],
        index=0,
        help="Automatikus: a rendszer a kérdésből próbálja kikövetkeztetni.",
    )

    st.divider()

    historical_search = st.toggle("Historikus keresés")
    search_date = None
    if historical_search:
        search_date = st.date_input(
            "Hatályossági dátum",
            datetime.date.today(),
        )
        st.info(f"Keresés: {search_date} állapot szerint")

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
        'Jog(A)I v0.2 · Qwen-2.5-7b · E5-Large</p>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Helper: map law filter option to backend value
# ---------------------------------------------------------------------------
def _resolve_law_filter(option: str):
    return {
        "Automatikus": None,
        "Csak ÁFA": "AFA",
        "Csak SZJA": "SZJA",
        "Mindkettő": "",  # empty string = no filter
    }.get(option)


# ---------------------------------------------------------------------------
# Helper: render a source card (HTML)
# ---------------------------------------------------------------------------
def render_source_card(src: dict, show_text: bool = False):
    score_html = ""
    if src.get("similarity") is not None:
        score_html = f'<span class="source-score">{src["similarity"]:.3f}</span>'

    text_html = ""
    if show_text and src.get("chunk_text"):
        # Truncate long texts for display
        text = src["chunk_text"]
        if len(text) > 400:
            text = text[:400] + "…"
        text_html = f'<div class="source-text">{text}</div>'

    st.markdown(f"""
    <div class="source-card">
        <div style="display:flex; justify-content:space-between; align-items:baseline;">
            <span class="source-title">{src['law_name']} {src['paragraph']}</span>
            {score_html}
        </div>
        <div class="source-meta">{src['valid_from']} – {src['valid_to']}</div>
        {text_html}
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper: render RAG Triad metrics
# ---------------------------------------------------------------------------
def render_triad(triad: dict):
    cols = st.columns(3)
    cols[0].metric("Context Relevance", f"{triad['context_relevance']:.2f}")
    cols[1].metric("Groundedness", f"{triad['groundedness']:.2f}")
    cols[2].metric("Answer Relevance", f"{triad['answer_relevance']:.2f}")


# ---------------------------------------------------------------------------
# Helper: render stats bar
# ---------------------------------------------------------------------------
def render_stats(stats: dict):
    st.caption(
        f"{stats['search_mode'].upper()} · "
        f"keresés {stats['search_time']:.0f}ms · "
        f"generálás {stats['generation_time']:.1f}s · "
        f"{stats['chunks_processed']} chunk"
    )


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Welcome screen (when no messages yet)
# ---------------------------------------------------------------------------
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

    # Quick-prompt buttons in a 2-column grid
    col1, col2 = st.columns(2)
    for i, prompt_text in enumerate(QUICK_PROMPTS):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            if st.button(prompt_text, key=f"qp_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": prompt_text})
                st.rerun()

# ---------------------------------------------------------------------------
# Helper: generate an assistant response for a user query and render it live
# ---------------------------------------------------------------------------
def generate_response(prompt: str) -> dict:
    with st.spinner(""):
        law_filter_val = _resolve_law_filter(law_filter_option)
        result = ask_structured(
            query=prompt,
            target_date=search_date if historical_search else None,
            run_validation=show_triad,
            search_mode=selected_search_mode,
            limit=retrieval_limit,
            law_filter_override=law_filter_val if law_filter_val != "" else None,
        )

    answer = result["answer"]
    sources = result["sources"]
    triad = result["triad"]
    stats = result["stats"]

    st.markdown(answer)

    if sources:
        with st.expander("Hivatkozott jogszabályok", expanded=False):
            for src in sources:
                render_source_card(src, show_text=show_sources_text)

    if show_triad and triad:
        render_triad(triad)

    if show_stats and stats:
        render_stats(stats)

    return {
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "triad": triad,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            # Sources
            if msg.get("sources"):
                with st.expander("Hivatkozott jogszabályok", expanded=False):
                    for src in msg["sources"]:
                        render_source_card(src, show_text=show_sources_text)

            # RAG Triad
            if show_triad and msg.get("triad"):
                render_triad(msg["triad"])

            # Stats
            if show_stats and msg.get("stats"):
                render_stats(msg["stats"])

# ---------------------------------------------------------------------------
# Pending answer: ha az utolsó üzenet user-től jött és még nincs rá válasz
# (mintakérdés-gomb VAGY chat-input), akkor most generálunk rá választ.
# EZ AZ EGYETLEN generálási út — így nincs versenyhelyzet a chat_input és a
# pending ág között (korábbi tünet: első kérdésre nincs találat, másodikra
# már igen). A chat_input csak hozzáadja a user-üzenetet és rerunol.
# ---------------------------------------------------------------------------
if (
    st.session_state.messages
    and st.session_state.messages[-1]["role"] == "user"
):
    last_prompt = st.session_state.messages[-1]["content"]
    with st.chat_message("assistant"):
        assistant_msg = generate_response(last_prompt)
    st.session_state.messages.append(assistant_msg)

# ---------------------------------------------------------------------------
# Chat input — csak rögzíti a kérdést és rerunol; a választ a fenti
# pending-ág generálja a következő futásban (egységes út).
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Kérdezzen a jogszabályokról..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()