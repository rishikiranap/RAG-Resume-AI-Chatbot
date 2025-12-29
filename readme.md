# 📄 Resume RAG API (FREE • Local • Open-Source)

A **fully local, free Retrieval-Augmented Generation (RAG) API** built with **FastAPI**, **LangChain**, **FAISS**, **HuggingFace embeddings**, and a **local Ollama LLM**.

This service allows you to upload a resume PDF, index it locally, and query it using natural language — all **without paid APIs or external services**.

---

## 🚀 Features

- ✅ 100% Free & Local (No OpenAI / paid APIs)
- ✅ Resume PDF upload & automatic re-indexing
- ✅ Semantic search using FAISS
- ✅ Local embeddings (`BAAI/bge-small-en`)
- ✅ Local LLM via Ollama (`qwen2.5:0.5b`)
- ✅ Source document chunks returned with answers
- ✅ Simple REST API with FastAPI

---

## 🧠 Tech Stack

- **Backend**: FastAPI
- **RAG Framework**: LangChain
- **Vector Store**: FAISS
- **Embeddings**: HuggingFace (`BAAI/bge-small-en`)
- **LLM**: Ollama (`qwen2.5:0.5b`)
- **PDF Loader**: PyPDFLoader

---

## 📁 Project Structure

```bash
.
├── app.py                # Main FastAPI application
├── resume.pdf            # Uploaded resume (auto-generated)
├── vectorstore/          # FAISS vector index
├── docs/                 # Text chunks for inspection
└── README.md
