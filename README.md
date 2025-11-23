# Chatbot-RAG

A PDF-powered RAG (Retrieval-Augmented Generation) chatbot using **LangChain**, **FAISS**, **Ollama**, **FastAPI**, and **Streamlit**.

## 🚀 Run the project

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Start FastAPI backend:
   ```bash
   uvicorn api:app --reload
   ```

3. Start Streamlit frontend:
   ```bash
   streamlit run app.py
   ```

4. Add your PDFs inside `docs/` and re-run the chatbot.

5. virtual env
   python -m venv .venv
   .venv\Scripts\activate - in windows
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

6. Select interpreter
   .venv 

7.   First Run:
     PDF → Chunks → Embeddings → FAISS Index → Save to Disk → RAG Chain → Ready

     Subsequent Runs:
     Load FAISS Index → RAG Chain → Ready

     Query Process:
     Question → Vector Search → Retrieve Chunks → GPT Response → Answer
