from fastapi import FastAPI
from pydantic import BaseModel
from chatbot import load_vectorstore, build_rag_chain, ask_pdf_agent, VECTORSTORE_PATH

app = FastAPI()

# Load RAG chain once
vectorstore = load_vectorstore(VECTORSTORE_PATH)
rag_chain = build_rag_chain(vectorstore)

class QueryRequest(BaseModel):
    query: str

@app.post("/ask")
def ask_question(request: QueryRequest):
    answer, sources = ask_pdf_agent(request.query, rag_chain)
    return {"answer": answer, "sources": sources}
