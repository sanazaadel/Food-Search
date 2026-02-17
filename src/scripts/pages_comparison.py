import time
import streamlit as st

from src.scripts.shared_functions import perform_similarity_search, perform_filtered_similarity_search
from src.scripts.rag_helpers import get_openai_client, generate_rag_answer
from src.scripts.ui_helpers import render_results


def render_comparison_tab(collection):
    st.header(":bar_chart: Comparison")
    st.caption("Same query → Basic vs Advanced vs RAG (with timings)")

    query = st.text_input("Test query", value="chocolate dessert", key="cmp_query")
    cuisine_demo = st.text_input("Advanced demo cuisine filter", value="Indian", key="cmp_cuisine")
    topk = st.slider("Top-K", 1, 10, 3, key="cmp_topk")

    run = st.button("Run comparison", type="primary", key="cmp_run_btn")
    if not run:
        return

    q = (query or "").strip()
    if not q:
        st.warning(":warning: Please enter a query.")
        return

    st.divider()

    # 1) Basic
    st.subheader("1) Basic search")
    t0 = time.perf_counter()
    basic_results = perform_similarity_search(collection, q, n_results=int(topk))
    t_basic = time.perf_counter() - t0
    render_results(basic_results, "Basic results", show_details=False)
    st.write(f"⏱️ {t_basic:.3f}s")

    st.divider()

    # 2) Advanced (basic + filtered example)
    st.subheader("2) Advanced search")
    t0 = time.perf_counter()
    adv_basic = perform_similarity_search(collection, q, n_results=int(topk))
    adv_filtered = perform_filtered_similarity_search(
        collection, q, cuisine_filter=cuisine_demo.strip() or None, max_calories=None, n_results=2
    )
    t_adv = time.perf_counter() - t0

    st.markdown("**Basic (advanced view):**")
    render_results(adv_basic, "Advanced basic results", show_details=False)

    if cuisine_demo.strip():
        st.markdown(f"**Filtered example (cuisine={cuisine_demo.strip()}):**")
        render_results(adv_filtered, "Advanced filtered results", show_details=False)

    st.write(f":clock10: {t_adv:.3f}s")

    st.divider()

    # 3) RAG(LLM)
    st.subheader("3) RAG chatbot style")
    t0 = time.perf_counter()
    rag_results = perform_similarity_search(collection, q, n_results=max(3, int(topk)))

    try:
        client = get_openai_client()
        rag_text = generate_rag_answer(client, q, rag_results[:3])
    except Exception:
        rag_text = "OpenAI not configured (OPENAI_API_KEY missing). Showing retrieval only."

    t_rag = time.perf_counter() - t0

    st.markdown("**Bot answer:**")
    st.write(rag_text)
    render_results(rag_results[:3], "Top retrieved matches", show_details=False)
    st.write(f":clock10: {t_rag:.3f}s")

    st.divider()

    st.subheader("Summary")
    st.write(f"Basic: **{t_basic:.3f}s**")
    st.write(f"Advanced: **{t_adv:.3f}s**")
    st.write(f"RAG: **{t_rag:.3f}s**")
