import os
import time
from typing import List, Dict
from src.scripts.constants import COLLECTION_NAME, OPENAI_MODEL, DATA_PATH

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st
from openai import OpenAI

from src.scripts.shared_functions import (
    load_food_data,
    create_similarity_search_collection,
    populate_similarity_collection,
    perform_similarity_search,
    perform_filtered_similarity_search,
)


@st.cache_resource(show_spinner=True)
def get_collection():
    food_items = load_food_data(DATA_PATH)
    if not food_items:
        raise RuntimeError(f"Could not load dataset from {DATA_PATH}")

    collection = create_similarity_search_collection(
        COLLECTION_NAME,
        {"description": "Single collection reused across Basic/Advanced/RAG/Comparison"},
    )
    populate_similarity_collection(collection, food_items)
    return collection, len(food_items)


@st.cache_resource(show_spinner=False)
def get_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set."
        )
    return OpenAI(api_key=api_key)


def render_results(results: List[Dict], title: str, show_details: bool = True):
    st.subheader(title)

    if not results:
        st.error(":x: No matching results found. Try adjusting your search terms or filters.")
        return

    for i, r in enumerate(results, 1):
        score = float(r.get("similarity_score", 0.0)) * 100
        name = r.get("food_name", "Unknown")
        cuisine = r.get("cuisine_type", "Unknown")
        cal = r.get("food_calories_per_serving", "N/A")
        desc = r.get("food_description", "")

        if show_details:
            with st.container(border=True):
                st.markdown(f"### {i}. :plate_with_cutlery: {name}")
                st.write(f":bar_chart: **Match Score:** {score:.1f}%")
                st.write(f":fork_and_knife: **Cuisine:** {cuisine}")
                st.write(f":fire: **Calories:** {cal} per serving")
                if desc:
                    st.write(f":memo: **Description:** {desc}")
        else:
            st.write(f"{i}. **{name}** — {score:.1f}% match")


def help_basic():
    with st.expander("Help", expanded=False):
        st.markdown(
            """
**Try searches like**
- `chocolate dessert`
- `Italian pasta`
- `spicy healthy dinner`
- `low calorie breakfast`

**Tip:** add cuisine, ingredients, or goals (low-calorie, protein-rich).
            """
        )


def show_search_tips():
    help_basic()


def suggest_related(results: List[Dict]):
    if not results:
        return
    cuisines = sorted({r.get("cuisine_type", "Unknown") for r in results if r.get("cuisine_type")})
    st.markdown("### :bulb: Related searches")
    for c in cuisines[:3]:
        st.write(f"• Try **{c} dishes** for more {c} options")

    cal_vals = [
        r.get("food_calories_per_serving")
        for r in results
        if isinstance(r.get("food_calories_per_serving"), (int, float))
    ]
    if cal_vals:
        avg = sum(cal_vals) / len(cal_vals)
        st.write("• Try **low calorie** for lighter options" if avg > 350 else "• Try **hearty meal** for more substantial dishes")



def prepare_context_for_llm(query: str, results: List[Dict], top_n: int = 3) -> str:
    if not results:
        return "No relevant food items found in the database."

    lines = ["Top relevant foods from the database:", ""]
    for i, r in enumerate(results[:top_n], 1):
        score = float(r.get("similarity_score", 0.0)) * 100
        lines.append(f"{i}) {r.get('food_name','Unknown')}")
        lines.append(f"   - cuisine: {r.get('cuisine_type','Unknown')}")
        lines.append(f"   - calories: {r.get('food_calories_per_serving','N/A')}")
        desc = r.get("food_description", "")
        if desc:
            lines.append(f"   - description: {desc}")
        lines.append(f"   - similarity: {score:.1f}%")
        lines.append("")
    return "\n".join(lines)


def call_openai(client: OpenAI, prompt: str) -> str:
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful food recommendation assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
        max_tokens=350,
    )
    return resp.choices[0].message.content.strip()


def rag_answer(client: OpenAI, query: str, results: List[Dict]) -> str:
    context = prepare_context_for_llm(query, results, top_n=3)

    prompt = f"""Use ONLY the retrieved database items below to recommend foods. Do not invent foods not in the list.

User query: "{query}"

Retrieved items:
{context}

Write a short, friendly response that:
- Recommends 2–3 items from the retrieved list
- Explains why they match
- Mentions cuisine/calories if helpful
- If nothing fits, say you couldn't find a good match and suggest how to rephrase
"""

    try:
        text = call_openai(client, prompt)
        if not text:
            raise RuntimeError("Empty response")
        return text
    except Exception as e:
        # fallback: simple deterministic response
        if not results:
            return f"I couldn’t find a good match for **{query}**. Try adding cuisine (Italian) or an ingredient (chicken)."
        top = results[:3]
        lines = [f"Here are a few ideas for **{query}**:"]
        for r in top:
            lines.append(
                f"- **{r.get('food_name','Unknown')}** "
                f"({r.get('cuisine_type','Unknown')}, {r.get('food_calories_per_serving','N/A')} cal/serving)"
            )
        lines.append(f"\n(LLM error: {e})")
        return "\n".join(lines)


def render_top_matches(results: List[Dict]):
    if not results:
        return
    with st.expander("📊 Top matches (from ChromaDB)", expanded=False):
        for i, r in enumerate(results[:3], 1):
            score = float(r.get("similarity_score", 0.0)) * 100
            st.write(
                f"**{i}. {r.get('food_name','Unknown')}** — "
                f"{r.get('cuisine_type','Unknown')} | "
                f"{r.get('food_calories_per_serving','N/A')} cal | "
                f"{score:.1f}% match"
            )



def tab_basic(collection):
    st.header("🔍 Basic Search")
    help_basic()

    if "basic_history" not in st.session_state:
        st.session_state.basic_history = []

    query = st.text_input("Search for food", placeholder="e.g., chocolate dessert, creamy pasta")
    k = st.slider("Number of results", min_value=1, max_value=10, value=5)

    col1, col2 = st.columns([1, 1])
    run = col1.button("Search", type="primary")
    clear = col2.button("Clear history")

    if clear:
        st.session_state.basic_history = []
        st.rerun()

    if run:
        q = (query or "").strip()
        if not q:
            st.warning("Please enter a search term.")
        else:
            results = perform_similarity_search(collection, q, n_results=int(k))
            render_results(results, f"Results for: '{q}'", show_details=True)
            suggest_related(results)
            st.session_state.basic_history.append(q)

    if st.session_state.basic_history:
        with st.expander(":clock10: Previous searches", expanded=False):
            for q in reversed(st.session_state.basic_history[-10:]):
                st.write(f"• {q}")



def tab_advanced(collection):
    st.header(":microscope: Advanced Search")
    help_basic()

    cuisines_list = [
        "Italian", "Thai", "Mexican", "Indian", "Japanese", "French",
        "Mediterranean", "American", "Health Food", "Dessert"
    ]

    mode = st.radio(
        "Choose a mode",
        ["Basic", "Cuisine filter", "Calories filter", "Combined filters", "Demonstrations"],
        horizontal=True
    )
    st.divider()

    if mode == "Basic":
        with st.form("adv_basic"):
            q = st.text_input("Query", placeholder="e.g., creamy pasta")
            k = st.slider("Results", 1, 10, 5)
            submit = st.form_submit_button("Search", type="primary")
        if submit:
            if not q.strip():
                st.warning("Please enter a query.")
            else:
                results = perform_similarity_search(collection, q.strip(), n_results=int(k))
                render_results(results, "Basic Search Results", show_details=True)

    elif mode == "Cuisine filter":
        with st.form("adv_cuisine"):
            q = st.text_input("Query", placeholder="e.g., pasta, curry, dessert")
            cuisine_pick = st.selectbox("Pick a cuisine", options=cuisines_list)
            k = st.slider("Results", 1, 10, 5)
            submit = st.form_submit_button("Search", type="primary")
        if submit:
            if not q.strip():
                st.warning("Please enter a query.")
            else:
                results = perform_filtered_similarity_search(
                    collection, q.strip(), cuisine_filter=cuisine_pick, max_calories=None, n_results=int(k)
                )
                render_results(results, f"Cuisine-Filtered Results ({cuisine_pick})", show_details=True)

    elif mode == "Calories filter":
        with st.form("adv_cal"):
            q = st.text_input("Query", placeholder="e.g., healthy meal")
            max_cal = st.number_input("Max calories (0 = no limit)", min_value=0, value=300, step=50)
            k = st.slider("Results", 1, 10, 5)
            submit = st.form_submit_button("Search", type="primary")
        if submit:
            if not q.strip():
                st.warning("Please enter a query.")
            else:
                max_calories = int(max_cal) if int(max_cal) > 0 else None
                results = perform_filtered_similarity_search(
                    collection, q.strip(), cuisine_filter=None, max_calories=max_calories, n_results=int(k)
                )
                label = f"under {max_calories}" if max_calories else "any calories"
                render_results(results, f"Calorie-Filtered Results ({label})", show_details=True)

    elif mode == "Combined filters":
        with st.form("adv_combo"):
            q = st.text_input("Query", placeholder="e.g., light fresh meal")
            cuisine = st.text_input("Cuisine (optional)", placeholder="e.g., Japanese")
            max_cal = st.number_input("Max calories (0 = no limit)", min_value=0, value=250, step=50)
            k = st.slider("Results", 1, 10, 5)
            submit = st.form_submit_button("Search", type="primary")
        if submit:
            if not q.strip():
                st.warning("Please enter a query.")
            else:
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
                render_results(results, f"Combined Filtered Results ({label})", show_details=True)

    else:  # Demonstrations
        st.subheader(":bar_chart: Demonstrations")
        demos = [
            {"title": "Italian Cuisine Search", "query": "creamy pasta", "cuisine_filter": "Italian", "max_calories": None},
            {"title": "Low-Calorie Healthy Options", "query": "healthy meal", "cuisine_filter": None, "max_calories": 300},
            {"title": "Asian Light Dishes", "query": "light fresh meal", "cuisine_filter": "Japanese", "max_calories": 250},
        ]

        for demo in demos:
            with st.container(border=True):
                st.markdown(f"### {demo['title']}")
                st.write(f"**Query:** `{demo['query']}`")
                filt = []
                if demo["cuisine_filter"]:
                    filt.append(f"cuisine={demo['cuisine_filter']}")
                if demo["max_calories"]:
                    filt.append(f"max_cal={demo['max_calories']}")
                if filt:
                    st.write("**Filters:** " + ", ".join(filt))

                if st.button(f"Run: {demo['title']}", key=f"demo_{demo['title']}"):
                    results = perform_filtered_similarity_search(
                        collection,
                        demo["query"],
                        cuisine_filter=demo["cuisine_filter"],
                        max_calories=demo["max_calories"],
                        n_results=3,
                    )
                    render_results(results, demo["title"], show_details=False)



def tab_rag_chat(collection):
    st.header("🤖 RAG Chatbot (ChromaDB + OpenAI)")
    help_basic()

    
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

   
    with st.sidebar:
        st.subheader("Chat Controls")
        if st.button(":broom: Clear chat"):
            st.session_state.chat_messages = []
            st.rerun()
        st.caption(f"Model: {OPENAI_MODEL}")

  
    try:
        client = get_openai_client()
    except Exception as e:
        st.error(str(e))
        st.stop()

   
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

  
    user_text = st.chat_input("Ask for food recommendations…")
    if user_text:
        st.session_state.chat_messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)

        with st.chat_message("assistant"):
            with st.spinner("Searching & generating…"):
                results = perform_similarity_search(collection, user_text, n_results=3)
                answer = rag_answer(client, user_text, results)
                st.markdown(answer)
                render_top_matches(results)

        st.session_state.chat_messages.append({"role": "assistant", "content": answer})



def tab_comparison(collection):
    st.header(":microscope: Systems Comparison")
    st.write("Run the same query through Basic / Advanced / RAG and compare response time + output.")

    help_basic()

    try:
        client = get_openai_client()
        openai_ok = True
    except Exception:
        openai_ok = False
        client = None

    query = st.text_input("Test query", value="chocolate dessert")
    cuisine_for_demo = st.text_input("Advanced demo filter cuisine (optional)", value="Indian")
    topk = st.slider("Top K", 1, 10, 3)

    run = st.button("Run comparison", type="primary")
    if not run:
        st.caption("Click **Run comparison** to see outputs and timing.")
        return

    q = (query or "").strip()
    if not q:
        st.warning("Please enter a test query.")
        return

    st.divider()

    st.subheader(":one: Basic Search Approach")
    t0 = time.perf_counter()
    basic_results = perform_similarity_search(collection, q, n_results=int(topk))
    t_basic = time.perf_counter() - t0
    render_results(basic_results, "Basic results", show_details=False)
    st.write(f":alarm_clock: **Response time:** {t_basic:.3f} seconds")

    st.divider()

    
    st.subheader(":two: Advanced Search Approach")
    t0 = time.perf_counter()
    adv_basic = perform_similarity_search(collection, q, n_results=int(topk))

    adv_filtered = []
    if cuisine_for_demo.strip():
        adv_filtered = perform_filtered_similarity_search(
            collection, q, cuisine_filter=cuisine_for_demo.strip(), max_calories=None, n_results=2
        )
    t_adv = time.perf_counter() - t0

    st.markdown("**Basic results:**")
    render_results(adv_basic, "Advanced (basic) results", show_details=False)

    if cuisine_for_demo.strip():
        st.markdown(f"**Filtered for cuisine: {cuisine_for_demo.strip()}**")
        render_results(adv_filtered, "Advanced (filtered) results", show_details=False)

    st.write(f":alarm_clock: **Response time:** {t_adv:.3f} seconds")

    st.divider()

   
    st.subheader(":three: RAG Chatbot Approach")
    t0 = time.perf_counter()
    rag_results = perform_similarity_search(collection, q, n_results=max(3, int(topk)))

    if openai_ok:
        rag_text = rag_answer(client, q, rag_results[:3])
    else:
       
        rag_text = "OpenAI is not configured (OPENAI_API_KEY missing). Showing only retrieval results."
    t_rag = time.perf_counter() - t0

    st.markdown("**Bot response:**")
    st.write(rag_text)
    render_top_matches(rag_results)

    st.write(f":alarm_clock: **Response time:** {t_rag:.3f} seconds")

    st.divider()

   
    st.subheader(":bar_chart: Comparison Summary")
    st.markdown(
        """
**Basic Search**
- Fast and simple
- Direct results
- No explanation / reasoning

**Advanced Search**
- Strong filtering options
- More control
- User must know filter options

**RAG Chatbot**
- Natural language + explanations
- More “assistant-like”
- Requires LLM key + more complexity
"""
    )

    st.markdown("### :alarm_clock: Performance")
    st.write(f"- Basic: **{t_basic:.3f}s**")
    st.write(f"- Advanced: **{t_adv:.3f}s**")
    st.write(f"- RAG: **{t_rag:.3f}s**")


def tab_enhanced(collection):
    st.header(":sparkles: Enhanced Search System")
    st.markdown("Search smarter with history, calorie budget, and result quality insights.")

    if "enhanced_history" not in st.session_state:
        st.session_state.enhanced_history = []


    query = st.text_input("🔍 Search for food", placeholder="e.g., spicy chicken, healthy dinner, chocolate dessert")

    colA, colB, colC = st.columns(3)
    with colA:
        top_k = st.slider("Results (Top-K)", 1, 15, 5)
    with colB:
        calorie_budget = st.number_input(":fire: Calorie budget (0 = no limit)", min_value=0, value=0, step=50)
    with colC:
        cuisine_filter = st.text_input(":plate_with_cutlery: Cuisine filter (optional)", placeholder="e.g., Italian")

    run = st.button("Search", type="primary", key="enhanced_search_btn")

    if run:
        q = (query or "").strip()
        if not q:
            st.warning("Please enter a search term.")
        else:
            # Save history
            st.session_state.enhanced_history.append(q)

            
            if calorie_budget > 0 or cuisine_filter.strip():
                results = perform_filtered_similarity_search(
                    collection,
                    q,
                    cuisine_filter=cuisine_filter.strip() or None,
                    max_calories=int(calorie_budget) if calorie_budget > 0 else None,
                    n_results=int(top_k),
                )
            else:
                results = perform_similarity_search(collection, q, n_results=int(top_k))

            if not results:
                st.error("No matching foods found.")
                st.markdown("""
Try:
- Different cuisine (Italian, Mexican)
- Ingredients (chicken, cheese)
- Descriptors (spicy, healthy, baked)
                """)
                return

            # Display results
            st.success(f"Found {len(results)} recommendations")
            for i, r in enumerate(results, 1):
                score = float(r.get("similarity_score", 0.0)) * 100
                name = r.get("food_name", "Unknown")
                cuisine = r.get("cuisine_type", "Unknown")
                cal = r.get("food_calories_per_serving", "N/A")
                desc = r.get("food_description", "")

                with st.container(border=True):
                    st.markdown(f"### {i}. :plate_with_cutlery: {name}")
                    st.write(f":bar_chart: **Match Score:** {score:.1f}%")
                    st.write(f":label: **Cuisine:** {cuisine}")
                    st.write(f":fire: **Calories:** {cal} per serving")
                    if desc:
                        st.write(f":memo: **Description:** {desc}")

                    if calorie_budget and isinstance(cal, (int, float)):
                        remaining = int(calorie_budget) - int(cal)
                        if remaining >= 0:
                            st.success(f":green_circle: Fits budget: {remaining} calories left")
                        else:
                            st.error(f":red_circle: Over budget by {abs(remaining)} calories")

           
            scores = [r["similarity_score"] for r in results if "similarity_score" in r]
            if scores:
                st.markdown("### :bar_chart: Result quality analysis")
                st.write(f":chart_with_upwards_trend: Average score: **{sum(scores)/len(scores):.3f}**")
                st.write(f":dart: Best score: **{max(scores):.3f}**")
                if len(scores) > 1:
                    st.write(f":chart_with_downwards_trend: Worst score: **{min(scores):.3f}**")

            
            cuisines = sorted({r.get("cuisine_type", "Unknown") for r in results if r.get("cuisine_type")})
            st.markdown("### :bulb: Related searches you might like")
            for c in cuisines[:3]:
                st.write(f"• Try **{c} dishes** for more {c} options")

            avg_cal = sum([r.get("food_calories_per_serving", 0) for r in results if isinstance(r.get("food_calories_per_serving"), (int, float))]) / len(results)
            if avg_cal > 350:
                st.write("• Try **low calorie** for lighter options")
            else:
                st.write("• Try **hearty meal** for more substantial dishes")

   
    if st.session_state.enhanced_history:
        with st.expander(":clock10: Search history", expanded=False):
            for i, q in enumerate(reversed(st.session_state.enhanced_history[-10:]), 1):
                st.write(f"{i}. {q}")



def main():
    st.set_page_config(page_title="Food Search System", page_icon=":plate_with_cutlery:", layout="centered")
    st.title(":plate_with_cutlery: Food Search Suite")

    try:
        collection, n_items = get_collection()
        st.caption(f":white_check_mark: Ready: {n_items} foods indexed (one shared Chroma collection)")
    except Exception as e:
        st.error(f"Initialization error: {e}")
        st.stop()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Basic Search", "Advanced Search", "RAG Chatbot", "Comparison", "Enhanced Search"]
    )

    with tab1:
        tab_basic(collection)
    with tab2:
        tab_advanced(collection)
    with tab3:
        tab_rag_chat(collection)
    with tab4:
        tab_comparison(collection)
    with tab5:
        tab_enhanced(collection)


if __name__ == "__main__":
    main()
