"""Upload, list, delete documents, and ask questions about them."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from documind.documents.loader import EmptyDocument, UnsupportedDocument

router = APIRouter()


class DocumentOut(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: str


class UploadOut(BaseModel):
    document: DocumentOut
    preview: str


class DocumentsOut(BaseModel):
    count: int
    documents: list[DocumentOut]


class QueryIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceOut(BaseModel):
    marker: int
    document: str
    page: int | None
    chunk_id: str
    score: float
    bm25: float
    vector: float
    text: str


class AnswerOut(BaseModel):
    question: str
    answer: str
    found: bool
    mode: str
    took_ms: int
    sources: list[SourceOut]


def _pipeline(request: Request):
    return request.app.state.pipeline


@router.post(
    "/documents",
    response_model=UploadOut,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document and index it",
)
async def upload_document(request: Request, file: UploadFile = File(...)):
    data = await file.read()
    try:
        result = _pipeline(request).ingest(
            filename=file.filename or "upload",
            data=data,
            content_type=file.content_type or "",
        )
    except (UnsupportedDocument, EmptyDocument) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return result


@router.get("/documents", response_model=DocumentsOut, summary="List indexed documents")
async def list_documents(request: Request):
    documents = [record.as_dict() for record in _pipeline(request).store.list_documents()]
    return {"count": len(documents), "documents": documents}


@router.delete("/documents/{document_id}", summary="Remove a document and its vectors")
async def delete_document(request: Request, document_id: str):
    if not _pipeline(request).store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": document_id}


@router.post("/query", response_model=AnswerOut, summary="Ask a question about the documents")
async def query(request: Request, body: QueryIn):
    try:
        answer = _pipeline(request).ask(body.question, top_k=body.top_k)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return answer.as_dict()
