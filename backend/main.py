import logging

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

import db
import tfidf
from chunking import chunk_text
from extractors import extract_text, SUPPORTED_EXTENSIONS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="IDP API",
    description="Intelligent Document Processing — algorithmic search over uploaded documents (TF-IDF + cosine similarity, no external AI service)",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local MVP only; lock down before any real deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    db.init_db()


class SearchQuery(BaseModel):
    query: str
    top_k: Optional[int] = 5


class SearchResultItem(BaseModel):
    document_id: int
    filename: str
    chunk_text: str
    score: float
    matched_terms: List[str]


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultItem]


@app.get("/")
async def root():
    documents = db.list_documents()
    return {
        "message": "IDP — Intelligent Document Processing API",
        "status": "active",
        "algorithm": "hand-written TF-IDF + cosine similarity (no external AI service)",
        "supported_formats": SUPPORTED_EXTENSIONS,
        "endpoints": {
            "upload": "/api/upload",
            "search": "/api/search",
            "documents": "/api/documents",
            "docs": "/docs",
        },
        "system_state": {"documents_indexed": len(documents)},
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "untitled"

    if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read()

    try:
        text = extract_text(filename, content)
    except Exception as e:
        logger.error(f"Text extraction failed for '{filename}': {e}")
        raise HTTPException(status_code=400, detail=f"Failed to extract text: {e}")

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in document")

    document_id = db.insert_document(filename)
    db.insert_chunks(document_id, chunks)

    logger.info(f"Uploaded '{filename}' as document {document_id} with {len(chunks)} chunks")
    return {
        "message": "Document uploaded and indexed successfully",
        "document_id": document_id,
        "chunk_count": len(chunks),
    }


@app.get("/api/documents")
async def list_documents():
    return {"documents": db.list_documents()}


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: int):
    deleted = db.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document deleted"}


@app.post("/api/search", response_model=SearchResponse)
async def search(query: SearchQuery):
    if not query.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")

    rows = db.get_all_chunks()
    if not rows:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed for search. Please upload documents first.",
        )

    document_ids = [r[0] for r in rows]
    filenames = [r[1] for r in rows]
    chunk_texts = [r[2] for r in rows]

    token_lists = [tfidf.tokenize(text) for text in chunk_texts]
    vocab = tfidf.build_vocabulary(token_lists)
    idf = tfidf.compute_idf(token_lists, vocab)
    matrix = tfidf.build_tfidf_matrix(token_lists, vocab, idf)

    query_tokens = tfidf.tokenize(query.query)
    query_vector = tfidf.vectorize_query(query_tokens, vocab, idf)
    scores = tfidf.rank(query_vector, matrix)

    top_k = max(1, query.top_k or 5)
    ranked_indices = scores.argsort()[::-1][:top_k]

    query_token_set = set(query_tokens)
    results = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score <= 0:
            continue
        matched_terms = sorted(query_token_set & set(token_lists[idx]))
        results.append(
            SearchResultItem(
                document_id=document_ids[idx],
                filename=filenames[idx],
                chunk_text=chunk_texts[idx],
                score=score,
                matched_terms=matched_terms,
            )
        )

    return SearchResponse(query=query.query, results=results)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
