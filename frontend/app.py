import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'embedder')))

import streamlit as st
import datetime
from rag import ask_structured

st.set_page_config(page_title="Jogszabály Kereső", layout="wide", initial_sidebar_state="expanded")
st.title("🏛️ AI Jogszabály Asszisztens")

with st.sidebar:
    st.header("⚙️ Beállítások")
    
    # Legördülő menü a keresési módnak
    selected_search_mode = st.selectbox(
        "🔍 Keresési mód",
        options=["rerank", "hybrid", "dense", "mmr"],
        index=0,
        help="Válassza ki a szemantikus keresés algoritmusát."
    )
    
    st.divider()
    
    historical_search = st.toggle("🕰️ Historikus keresés engedélyezése")
    search_date = None
    if historical_search:
        search_date = st.date_input("Válassza ki a hatályossági dátumot:", datetime.date.today())
        st.info(f"Keresés a(z) {search_date} napon hatályos jogszabályokban.")
    
    st.divider()
    
    show_triad = st.toggle("📊 RAG Triad validáció mutatása")
    show_stats = st.toggle("⏱️ Rendszer statisztikák mutatása")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        if msg["role"] == "assistant":
            if msg.get("sources"):
                with st.expander("📚 Hivatkozott jogszabályok", expanded=True):
                    for src in msg["sources"]:
                        st.markdown(f"- **{src['year']}. évi {src['law_name']} {src['paragraph']}** (Hatályos: {src['valid_from']} – {src['valid_to']})")
            
            if show_triad and msg.get("triad"):
                with st.container():
                    cols = st.columns(3)
                    cols[0].metric("Context Relevance", f"{msg['triad']['context_relevance']:.2f}")
                    cols[1].metric("Groundedness", f"{msg['triad']['groundedness']:.2f}")
                    cols[2].metric("Answer Relevance", f"{msg['triad']['answer_relevance']:.2f}")
            
            if show_stats and msg.get("stats"):
                st.caption(f"Keresési mód: {msg['stats']['search_mode'].upper()} | Keresési idő: {msg['stats']['search_time']:.0f} ms | Generálási idő: {msg['stats']['generation_time']:.2f} mp | Feldolgozott chunkok: {msg['stats']['chunks_processed']}")

if prompt := st.chat_input("Tegye fel a jogszabállyal kapcsolatos kérdését..."):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Válasz generálása folyamatban..."):
            
            # Itt adjuk át a kiválasztott keresési módot
            result = ask_structured(
                query=prompt, 
                target_date=search_date if historical_search else None, 
                run_validation=show_triad,
                search_mode=selected_search_mode
            )
            
            answer = result["answer"]
            sources = result["sources"]
            triad = result["triad"]
            stats = result["stats"]
            
            st.write(answer)
            
            if sources:
                with st.expander("📚 Hivatkozott jogszabályok", expanded=True):
                    for src in sources:
                        st.markdown(f"- **{src['year']}. évi {src['law_name']} {src['paragraph']}** (Hatályos: {src['valid_from']} – {src['valid_to']})")
            
            if show_triad and triad:
                with st.container():
                    cols = st.columns(3)
                    cols[0].metric("Context Relevance", f"{triad['context_relevance']:.2f}")
                    cols[1].metric("Groundedness", f"{triad['groundedness']:.2f}")
                    cols[2].metric("Answer Relevance", f"{triad['answer_relevance']:.2f}")
            
            if show_stats and stats:
                st.caption(f"Keresési mód: {stats['search_mode'].upper()} | Keresési idő: {stats['search_time']:.0f} ms | Generálási idő: {stats['generation_time']:.2f} mp | Feldolgozott chunkok: {stats['chunks_processed']}")

    st.session_state.messages.append({
        "role": "assistant", 
        "content": answer,
        "sources": sources,
        "triad": triad,
        "stats": stats
    })