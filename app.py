# app.py

import streamlit as st
from ragpipeline import rag_pipeline

st.set_page_config(page_title="RAG Chatbot")

st.title("📚 Handbook RAG Chatbot")

if "chat" not in st.session_state:
    st.session_state.chat = []

query = st.chat_input("Ask a question")

if query:
    answer, sources = rag_pipeline(query)
    st.session_state.chat.append((query, answer, sources))

for q, a, s in st.session_state.chat:
    with st.chat_message("user"):
        st.write(q)

    with st.chat_message("assistant"):
        st.write(a)
        st.caption("Sources: " + ", ".join(s))