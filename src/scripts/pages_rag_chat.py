import streamlit as st
from src.scripts.shared_functions import perform_similarity_search
from src.scripts.rag_helpers import get_openai_client, generate_rag_answer, DEFAULT_MODEL


def render_rag_chat_tab(collection):
    st.header("RAG Chatbot")
    st.caption("Semantic retrieval (ChromaDB) + grounded responses (OpenAI)")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # sidebar chat controls
    with st.sidebar:
        st.subheader("Chat controls")
        if st.button("Clear chat", key="chat_clear_btn"):
            st.session_state.chat_messages = []
            st.rerun()
        st.caption(f"Model: {DEFAULT_MODEL}")

    try:
        client = get_openai_client()
    except Exception as e:
        st.error(str(e))
        st.stop()

    # render history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_text = st.chat_input("Ask for food recommendations…")
    if user_text:
        st.session_state.chat_messages.append({"role": "user", "content": user_text})

        with st.chat_message("user"):
            st.markdown(user_text)

        with st.chat_message("assistant"):
            with st.spinner("Searching + writing a response…"):
                results = perform_similarity_search(collection, user_text, n_results=3)
                answer = generate_rag_answer(client, user_text, results)

                st.markdown(answer)

                with st.expander(":bar_chart: What I matched from the database", expanded=False):
                    if not results:
                        st.write("No retrieved matches.")
                    else:
                        for i, r in enumerate(results, 1):
                            score = float(r.get("similarity_score", 0.0)) * 100
                            st.write(
                                f"**{i}. {r.get('food_name','Unknown')}** — "
                                f"{r.get('cuisine_type','Unknown')} | "
                                f"{r.get('food_calories_per_serving','N/A')} cal | "
                                f"{score:.1f}% match"
                            )

        st.session_state.chat_messages.append({"role": "assistant", "content": answer})
