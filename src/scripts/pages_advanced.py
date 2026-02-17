import streamlit as st
from src.scripts.shared_functions import perform_similarity_search, perform_filtered_similarity_search
from src.scripts.ui_helpers import render_results, show_search_tips


def render_advanced_tab(collection):
    st.header(":microscope: Advanced Search")
    show_search_tips()

    cuisines_list = [
        "Italian", "Thai", "Mexican", "Indian", "Japanese",
        "French", "Mediterranean", "American", "Health Food", "Dessert"
    ]

    mode = st.radio(
        "Choose a mode",
        ["Basic", "Cuisine filter", "Calories filter", "Combined filters", "Demonstrations"],
        horizontal=True,
        key="adv_mode"
    )

    st.divider()

    if mode == "Basic":
        with st.form("adv_basic_form"):
            q = st.text_input("Query", placeholder="e.g., creamy pasta", key="adv_basic_query")
            k = st.slider("Results", 1, 10, 5, key="adv_basic_k")
            submit = st.form_submit_button("🔍 Search", type="primary")
        if submit:
            if not q.strip():
                st.warning(":warning: Enter a query.")
                return
            results = perform_similarity_search(collection, q.strip(), n_results=int(k))
            render_results(results, "Basic search results", show_details=True)

    elif mode == "Cuisine filter":
        with st.form("adv_cuisine_form"):
            q = st.text_input("Query", placeholder="e.g., pasta, curry, dessert", key="adv_cuisine_query")
            cuisine = st.selectbox("Cuisine", cuisines_list, key="adv_cuisine_pick")
            k = st.slider("Results", 1, 10, 5, key="adv_cuisine_k")
            submit = st.form_submit_button("🔍 Search", type="primary")
        if submit:
            if not q.strip():
                st.warning(":warning: Enter a query.")
                return
            results = perform_filtered_similarity_search(
                collection, q.strip(), cuisine_filter=cuisine, max_calories=None, n_results=int(k)
            )
            render_results(results, f"Cuisine-filtered: {cuisine}", show_details=True)

    elif mode == "Calories filter":
        with st.form("adv_cal_form"):
            q = st.text_input("Query", placeholder="e.g., healthy meal", key="adv_cal_query")
            max_cal = st.number_input("Max calories (0 = none)", min_value=0, value=300, step=50, key="adv_cal_max")
            k = st.slider("Results", 1, 10, 5, key="adv_cal_k")
            submit = st.form_submit_button(":mag: Search", type="primary")
        if submit:
            if not q.strip():
                st.warning(":warning: Enter a query.")
                return
            max_calories = int(max_cal) if int(max_cal) > 0 else None
            results = perform_filtered_similarity_search(
                collection, q.strip(), cuisine_filter=None, max_calories=max_calories, n_results=int(k)
            )
            label = f"≤ {max_calories} calories" if max_calories else "no calorie limit"
            render_results(results, f"Calories-filtered: {label}", show_details=True)

    elif mode == "Combined filters":
        with st.form("adv_combo_form"):
            q = st.text_input("Query", placeholder="e.g., light fresh meal", key="adv_combo_query")
            cuisine = st.text_input("Cuisine (optional)", placeholder="e.g., Japanese", key="adv_combo_cuisine")
            max_cal = st.number_input("Max calories (0 = none)", min_value=0, value=250, step=50, key="adv_combo_max")
            k = st.slider("Results", 1, 10, 5, key="adv_combo_k")
            submit = st.form_submit_button("🔍 Search", type="primary")
        if submit:
            if not q.strip():
                st.warning(":warning: Enter a query.")
                return
            cuisine_filter = cuisine.strip() or None
            max_calories = int(max_cal) if int(max_cal) > 0 else None
            results = perform_filtered_similarity_search(
                collection, q.strip(),
                cuisine_filter=cuisine_filter,
                max_calories=max_calories,
                n_results=int(k),
            )
            parts = []
            if cuisine_filter:
                parts.append(f"cuisine={cuisine_filter}")
            if max_calories:
                parts.append(f"max_cal={max_calories}")
            label = ", ".join(parts) if parts else "no filters"
            render_results(results, f"Combined filters ({label})", show_details=True)

    else:
        st.subheader(":bar_chart: Demonstrations")
        demos = [
            {"title": "Italian comfort", "query": "creamy pasta", "cuisine_filter": "Italian", "max_calories": None},
            {"title": "Low-cal healthy", "query": "healthy meal", "cuisine_filter": None, "max_calories": 300},
            {"title": "Light Japanese", "query": "light fresh meal", "cuisine_filter": "Japanese", "max_calories": 250},
        ]

        for demo in demos:
            with st.container(border=True):
                st.markdown(f"### {demo['title']}")
                st.write(f"Query: `{demo['query']}`")
                if st.button(f"Run demo: {demo['title']}", key=f"adv_demo_{demo['title']}"):
                    results = perform_filtered_similarity_search(
                        collection,
                        demo["query"],
                        cuisine_filter=demo["cuisine_filter"],
                        max_calories=demo["max_calories"],
                        n_results=3,
                    )
                    render_results(results, "Demo results", show_details=False)
