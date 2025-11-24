# Customer Support RAG Chatbot

**A fast, private, local AI chatbot for customer support**  

![Demo](demo.gif)


## Stack
- LLM: `gemma3:1b` (Ollama)  
- Embeddings: `thenlper/gte-small`  
- Vector DB: FAISS  
- UI: Streamlit + LangChain  

## Quick Setup

```bash
# Create Conda Environment
conda env create -f environment.yml && conda activate rag-chatbot

# Download models
ollama pull gemma3:1b
ollama pull nomic-embed-text:latest

# Run App Locally
streamlit run app.py
```

Open http://localhost:8501 — start chatting instantly.

## Folder Structure
```
rag_chatbot/
├── app.py              → Chat interface
├── data/               → Your support documents
├── faiss_index/        → Auto-generated vector DB
└── demo.gif            → Demo video
```

