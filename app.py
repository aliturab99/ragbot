
import streamlit as st
from rag import initialize_rag, ask_question

st.set_page_config(
    page_title="RAGBot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAGBot")
st.write("Ask questions about your PDF documents. " "RAGBot retrieves relevant information and generates " "answers using GPT-OSS.")
st.divider()

@st.cache_resource
def load_rag():
    return initialize_rag()

try:
    retriever, llm, prompt = load_rag()
    st.success("RAG system is ready!")

except Exception as e:
    st.error(f"Failed to initialize RAG system: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View Source Documents"):
                for index, source in enumerate(message["sources"],start=1):

                    st.markdown(f"**Source {index}**")

                    st.write(f"File: {source['source']}")
                    st.write(f"Page: {source['page']}")

                    st.text(source["content"])

                    st.divider()

question = st.chat_input("Ask a question about your PDF...")

if question:

    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({"role": "user","content": question})

    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            try:
                result = ask_question(question,retriever,llm,prompt)
                answer = result["answer"]
                sources = result["sources"]

            except Exception as e:
                answer = f"An error occurred: {e}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("View Source Documents"):
                for index, source in enumerate(sources,start=1):
                    st.markdown(f"**Source {index}**")

                    st.write(f"File: {source['source']}")
                    st.write(f"Page: {source['page']}")

                    st.text(source["content"])

                    st.divider()

    st.session_state.messages.append({"role": "assistant","content": answer,"sources": sources})
