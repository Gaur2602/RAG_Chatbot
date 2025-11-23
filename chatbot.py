import os
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate



# Paths
load_dotenv()
PDF_PATH = "docs/company_policy.pdf"
VECTORSTORE_PATH = "data/faiss_index"
openai_api_key =  os.getenv("OPENAI_API_KEY")

def load_and_split_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return text_splitter.split_documents(documents)

def build_vectorstore(chunks, persist_path: str = None):
    embeddings = OllamaEmbeddings(model="all-minilm:22m")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    if persist_path:
        vectorstore.save_local(persist_path)
    return vectorstore

def load_vectorstore(persist_path: str):
    embeddings = OllamaEmbeddings(model="all-minilm:22m")
    return FAISS.load_local(persist_path, embeddings, allow_dangerous_deserialization=True)

def build_rag_chain(vectorstore):
    # llm = Ollama(model="tinyllama:1.1b", temperature=0.3)
    llm = ChatOpenAI(
      model= "gpt-3.5-turbo",     
      temperature=0.3,
      openai_api_key=openai_api_key
)


def build_rag_chain(vectorstore):
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.0,
        api_key=openai_api_key
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Define PromptTemplate correctly
    prompt_template = """
You are a helpful assistant for answering questions strictly from the docs folder documents.

Use ONLY the provided context.  
If the context does not have the answer, reply exactly: "❌ Sorry, this is not in my knowledge base."

----------------
{context}
----------------
Question: {question}
Answer:
"""
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    return rag_chain


def ask_pdf_agent(query: str, rag_chain, threshold: float = 0.7):
    result = rag_chain.invoke({"query": query})
    answer = result["result"]
    sources = result.get("source_documents", [])

    # If no sources → not in knowledge base
    if not sources:
        return "Sorry, this is not in my knowledge base.", []

    # Check similarity score (metadata depends on retriever)
    valid_sources = []
    for doc in sources:
        score = getattr(doc, "score", None) or doc.metadata.get("score", 1.0)
        if score >= threshold:
            valid_sources.append(doc)

    if not valid_sources:
        return "Sorry, this is not in my knowledge base.", []

    return answer, [doc.page_content[:200] for doc in valid_sources]


if __name__ == "__main__":
    # Build or load vectorstore
    if os.path.exists(VECTORSTORE_PATH):
        vectorstore = load_vectorstore(VECTORSTORE_PATH)
    else:
        chunks = load_and_split_pdf(PDF_PATH)
        vectorstore = build_vectorstore(chunks, VECTORSTORE_PATH)

    rag_chain = build_rag_chain(vectorstore)
   
