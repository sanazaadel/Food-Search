import streamlit as st
from src.scripts.shared_functions import perform_similarity_search
from src.scripts.ui_helpers import render_results, suggest_related, show_search_tips


def render_basic_tab(collection):
    st.header(":mag: Basic Search")
    show_search_tips()

    if "basic_history" not in st.session_state:
        st.session_state.basic_history = []

    query = st.text_input("What are you looking for?", placeholder="e.g., chocolate dessert")
    top_k = st.slider("Results", 1, 10, 5, key="basic_topk")

    col1, col2 = st.columns([1, 1])
    run = col1.button(":mag: Search", type="primary", key="basic_search_btn")
    clear = col2.button("🧹 Clear history", key="basic_clear_btn")

    if clear:
        st.session_state.basic_history = []
        st.rerun()

    if run:
        q = (query or "").strip()
        if not q:
            st.warning(":warning: Please enter a search term.")
            return

        st.session_state.basic_history.append(q)
        results = perform_similarity_search(collection, q, n_results=int(top_k))
        render_results(results, f"Results for: “{q}”", show_details=True)
        suggest_related(results)

    if st.session_state.basic_history:
        with st.expander(":clock10: Recent searches", expanded=False):
            for q in reversed(st.session_state.basic_history[-10:]):
                st.write(f"• {q}")
