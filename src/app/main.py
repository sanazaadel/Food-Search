import os
import streamlit as st


os.environ["ANONYMIZED_TELEMETRY"] = "False"

from src.scripts.ui_helpers import get_collection

from src.scripts.pages_basic import render_basic_tab
from src.scripts.pages_advanced import render_advanced_tab
from src.scripts.pages_rag_chat import render_rag_chat_tab
from src.scripts.pages_comparison import render_comparison_tab
from src.scripts.pages_enhanced import render_enhanced_tab  # make sure this file name really exists!

def main():
    st.set_page_config(page_title="Food Search Suite", page_icon=":plate_with_cutlery:", layout="centered")
    st.title(":plate_with_cutlery: Food Search Sytem")

    collection, n_items = get_collection()
    st.caption(f":white_check_mark: Ready: {n_items} foods indexed")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Basic", "Advanced", "RAG", "Comparison", "Enhanced"]
    )

    with tab1:
        render_basic_tab(collection)
    with tab2:
        render_advanced_tab(collection)
    with tab3:
        render_rag_chat_tab(collection)
    with tab4:
        render_comparison_tab(collection)
    with tab5:
        render_enhanced_tab(collection)

if __name__ == "__main__":
    main()
