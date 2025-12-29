import os
import shutil
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn

# LangChain imports
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# FREE embeddings + FREE LLM
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

# Paths
PDF_PATH = "resume.pdf"+""
VECTORSTORE_DIR = "vectorstore"
DOCS_DIR = "docs"

# -----------------------------
# FREE Embeddings (local)
# -----------------------------
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")

# -----------------------------
# FREE Local LLM (Ollama)
# Run:   ollama pull qwen2.5:0.5b
# -----------------------------
llm = Ollama(model="qwen2.5:0.5b", temperature=0.1)

app = FastAPI(title="Resume RAG API - FREE VERSION")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 4

class QueryResponse(BaseModel):
    answer: str
    source_chunks: List[Dict[str, Any]]

# Helper functions
def ensure_dirs():
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)

def load_pdf_to_docs(pdf_path: str):
    """Load the PDF into document chunks."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )
    docs = splitter.split_documents(pages)
    return docs

def build_vectorstore_from_pdf(pdf_path: str):
    ensure_dirs()

    docs = load_pdf_to_docs(pdf_path)

    # Save chunks (optional inspection)
    for i, d in enumerate(docs):
        with open(os.path.join(DOCS_DIR, f"chunk_{i}.txt"), "w", encoding="utf-8") as f:
            f.write(d.page_content)

    # Remove old vectorstore
    if os.path.exists(os.path.join(VECTORSTORE_DIR, "index.faiss")):
        try:
            shutil.rmtree(VECTORSTORE_DIR)
        except Exception:
            pass
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)

    # Build FAISS store
    vs = FAISS.from_documents(documents=docs, embedding=embeddings)
    vs.save_local(VECTORSTORE_DIR)

    return vs

def load_vectorstore():
    if not os.path.exists(VECTORSTORE_DIR):
        return None
    try:
        vs = FAISS.load_local(VECTORSTORE_DIR, embeddings)
        return vs
    except Exception:
        return None

vectorstore = None
qa_chain = None

@app.on_event("startup")
def startup_event():
    global vectorstore, qa_chain
    ensure_dirs()

    if os.path.exists(PDF_PATH):
        print("Found resume.pdf — loading/building vectorstore...")

        vs = load_vectorstore()
        if vs is None:
            vs = build_vectorstore_from_pdf(PDF_PATH)

        vectorstore = vs

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 8}
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )

        print("FREE RAG system ready.")
    else:
        print("No resume.pdf found. Please upload using POST /upload")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a new resume PDF and rebuild vectorstore."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file")

    with open(PDF_PATH, "wb") as f:
        f.write(await file.read())

    try:
        vs = build_vectorstore_from_pdf(PDF_PATH)
        global vectorstore, qa_chain
        vectorstore = vs

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 8}
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {e}")

    return {"detail": "PDF uploaded and vectorstore rebuilt successfully (FREE local version)."}

@app.post("/query", response_model=QueryResponse)
async def query_resume(req: QueryRequest):
    if qa_chain is None:
        raise HTTPException(status_code=400, detail="Vectorstore not ready. Upload resume using /upload")

    qa_chain.retriever.search_kwargs["k"] = req.top_k

    result = qa_chain(req.query)
    answer = result.get("result") or ""

    source_chunks = []
    for i, d in enumerate(result.get("source_documents", [])):
        source_chunks.append({
            "id": f"chunk_{i}",
            "text": d.page_content[:1000],
            "metadata": d.metadata
        })

    return QueryResponse(
        answer=answer,
        source_chunks=source_chunks
    )

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
