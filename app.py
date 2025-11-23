import streamlit as st
from chatbot import load_vectorstore, build_rag_chain, ask_pdf_agent, VECTORSTORE_PATH
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

st.set_page_config(page_title="Chatbot RAG", page_icon="🤖")

st.title("📄 PDF RAG Chatbot")

# Load chain
vectorstore = load_vectorstore(VECTORSTORE_PATH)
rag_chain = build_rag_chain(vectorstore)

query = st.text_input("Ask a question about the document:")

if query:
    answer, sources = ask_pdf_agent(query, rag_chain)
    st.write("### Answer")
    st.write(answer)

    # with st.expander("📚 Sources"):
    #     for i, src in enumerate(sources, 1):
    #         st.write(f"**Chunk {i}:** {src}...")
