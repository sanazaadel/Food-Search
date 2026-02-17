import streamlit as st
from src.scripts.shared_functions import perform_similarity_search, perform_filtered_similarity_search
from src.scripts.ui_helpers import show_search_tips


def render_enhanced_tab(collection):
    st.header(":sparkles: Enhanced Search")
    st.caption("History • Calorie budget • Top-K tuning • Quick quality stats")
    show_search_tips()

    if "enhanced_history" not in st.session_state:
        st.session_state.enhanced_history = []

    query = st.text_input(
        "Search for something you’re craving",
        placeholder="e.g., spicy chicken, healthy dinner, chocolate dessert",
        key="enh_query",
    )

    colA, colB, colC = st.columns(3)
    with colA:
        top_k = st.slider("Top-K", 1, 15, 5, key="enh_topk")
    with colB:
        budget = st.number_input("Calorie budget (0 = none)", min_value=0, value=0, step=50, key="enh_budget")
    with colC:
        cuisine = st.text_input("Cuisine (optional)", placeholder="e.g., Italian", key="enh_cuisine")

    run = st.button(":mag: Search", type="primary", key="enh_run_btn")
    clear_hist = st.button("Clear enhanced history", key="enh_clear_btn")

    if clear_hist:
        st.session_state.enhanced_history = []
        st.rerun()

    if run:
        q = (query or "").strip()
        if not q:
            st.warning(":warning: Please enter a search term.")
            return

        st.session_state.enhanced_history.append(q)

        use_filters = (int(budget) > 0) or bool(cuisine.strip())
        if use_filters:
            results = perform_filtered_similarity_search(
                collection,
                q,
                cuisine_filter=cuisine.strip() or None,
                max_calories=int(budget) if int(budget) > 0 else None,
                n_results=int(top_k),
            )
        else:
            results = perform_similarity_search(collection, q, n_results=int(top_k))

        if not results:
            st.error(":x: No matches found. Try different keywords or remove filters.")
            return

        st.success(f":white_check_mark: Found {len(results)} results")

        # Show results + budget signals
        for i, r in enumerate(results, 1):
            score = float(r.get("similarity_score", 0.0)) * 100
            name = r.get("food_name", "Unknown")
            cuisine_type = r.get("cuisine_type", "Unknown")
            cal = r.get("food_calories_per_serving", "N/A")
            desc = r.get("food_description", "")

            with st.container(border=True):
                st.markdown(f"### {i}. :plate_with_cutlery: {name}")
                st.write(f":bar_chart: Match: {score:.1f}%")
                st.write(f":label: {cuisine_type}")
                st.write(f":fire: {cal} cal/serving")
                if desc:
                    st.write(f":memo: {desc}")

                if int(budget) > 0 and isinstance(cal, (int, float)):
                    remaining = int(budget) - int(cal)
                    if remaining >= 0:
                        st.success(f":green_circle: Fits budget ({remaining} calories left)")
                    else:
                        st.error(f":red_circle: Over budget by {abs(remaining)} calories")

        # Simple quality stats
        scores = [r.get("similarity_score") for r in results if isinstance(r.get("similarity_score"), (int, float))]
        if scores:
            st.markdown("### :bar_chart: Quality snapshot")
            st.write(f"Average score: **{sum(scores)/len(scores):.3f}**")
            st.write(f"Best score: **{max(scores):.3f}**")
            if len(scores) > 1:
                st.write(f"Worst score: **{min(scores):.3f}**")

    if st.session_state.enhanced_history:
        with st.expander(":clock10: Enhanced search history", expanded=False):
            for i, q in enumerate(reversed(st.session_state.enhanced_history[-10:]), 1):
                st.write(f"{i}. {q}")
