import streamlit as st
from rag import RAGEngine
import time

st.set_page_config(
    page_title="Punjab Property Law AI",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Punjab Property Law AI")
st.caption("Qwen 1.5B | RAG | ChromaDB | Sentence Transformers")

@st.cache_resource
def load_engine():
    return RAGEngine()

with st.spinner("Loading AI model..."):
    engine = load_engine()

with st.sidebar:
    st.header("System Information")
    st.success("Model Online")
    st.write("Model: Qwen 2.5 1.5B")
    st.write("Quantization: Q4_K_M")
    st.write("Database: ChromaDB")
    st.write("Inference: CPU")
    st.write("Document chunks:", engine.collection.count())

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about Punjab property law")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving legal context and generating answer..."):
            start = time.time()

            result = engine.ask(question)

            elapsed = time.time() - start

            answer = result["answer"]
            pages = ", ".join(map(str, result["sources"]))

            output = (
                f"{answer}\n\n"
                f"**Retrieved PDF pages:** {pages}\n\n"
                f"**Response time:** {elapsed:.2f} seconds"
            )

            st.markdown(output)

    st.session_state.messages.append({
        "role": "assistant",
        "content": output
    })

st.caption("Educational demonstration — not professional legal advice.")
