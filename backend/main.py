import logging

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal, Optional

import db
import tfidf
import translator
from query_dsl import QueryDSL, execute as execute_dsl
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


class DSLSearchResponse(BaseModel):
    query: QueryDSL  # normalized/canonical form of the submitted query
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
            "search_dsl": "/api/search/dsl",
            "search_nl": "/api/search/nl",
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


def _require_rows():
    rows = db.get_all_chunks()
    if not rows:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed for search. Please upload documents first.",
        )
    return rows


def keyword_search(query_text: str, top_k: int, rows) -> List[SearchResultItem]:
    index = tfidf.build_index([r[2] for r in rows])
    query_tokens = tfidf.tokenize(query_text)
    scores = index.score(query_tokens)

    query_token_set = set(query_tokens)
    results = []
    for idx in scores.argsort()[::-1][: max(1, top_k)]:
        score = float(scores[idx])
        if score <= 0:
            continue
        document_id, filename, chunk_text = rows[idx]
        results.append(
            SearchResultItem(
                document_id=document_id,
                filename=filename,
                chunk_text=chunk_text,
                score=score,
                matched_terms=sorted(query_token_set & set(index.token_lists[idx])),
            )
        )
    return results


@app.post("/api/search", response_model=SearchResponse)
async def search(query: SearchQuery):
    if not query.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")
    rows = _require_rows()
    return SearchResponse(query=query.query, results=keyword_search(query.query, query.top_k or 5, rows))


@app.post("/api/search/dsl", response_model=DSLSearchResponse)
async def search_dsl(query: QueryDSL):
    rows = _require_rows()
    results = [SearchResultItem(**r) for r in execute_dsl(query, rows)]
    return DSLSearchResponse(query=query, results=results)


class NLSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class NLSearchResponse(BaseModel):
    query: str
    mode: Literal["dsl", "keyword_fallback"]
    dsl: Optional[QueryDSL] = None
    fallback_reason: Optional[Literal["translator_unavailable", "invalid_translation"]] = None
    results: List[SearchResultItem]


@app.post("/api/search/nl", response_model=NLSearchResponse)
def search_nl(req: NLSearchRequest):
    # Sync handler on purpose: model generation is blocking, so FastAPI runs it in a worker thread.
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")
    rows = _require_rows()

    generate = translator.get_translator()
    reason = "translator_unavailable"
    if generate is not None:
        dsl, errors = translator.translate(req.query, generate)
        if dsl is not None:
            if errors:
                logger.info("Translation succeeded on retry after: %s", errors[0])
            results = [SearchResultItem(**r) for r in execute_dsl(dsl, rows)]
            return NLSearchResponse(query=req.query, mode="dsl", dsl=dsl, results=results)
        logger.warning("Translation rejected twice, falling back to keyword search: %s", errors)
        reason = "invalid_translation"

    return NLSearchResponse(
        query=req.query,
        mode="keyword_fallback",
        fallback_reason=reason,
        results=keyword_search(req.query, 5, rows),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
