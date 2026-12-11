# DocuMind AI

Upload a document, ask a question in plain language, and get an answer built from that document with the passage it came from. This is a working retrieval-augmented generation service, not a scaffold: PDF, DOCX, TXT, MD, HTML and CSV files are parsed, chunked, indexed, searched and answered.

![DocuMind AI answering a question about an uploaded handbook](docs/screenshot.png)

## What it does

1. **Ingest.** `POST /api/v1/documents` takes a file, extracts its text (page by page for PDFs), splits it into overlapping chunks, and stores every chunk with its vector.
2. **Retrieve.** `POST /api/v1/query` ranks the chunks against the question with a hybrid of BM25 and hashed TF-IDF cosine similarity, then keeps the ones that clear a coverage gate.
3. **Answer.** The best sentences in those chunks are returned as the answer, each tagged with the source it came from. Ask something the documents do not cover and the service says so instead of guessing.
4. **Cite.** Every response carries a `sources` list: document name, page number, chunk id, the hybrid score, and the passage text.

## How it works

```
file bytes
   |
   v
loader.py     pypdf / python-docx / plain text  ->  pages
   |
   v
loader.py     sentence-aware split with overlap  ->  chunks (+ page number)
   |
   v
embeddings.py signed feature hashing + IDF, L2 normalised  ->  one vector per chunk
   |
   v
store.py      SQLite: documents, chunks, vectors; in-memory BM25 index
   |
   v
store.py      query -> BM25 (0.6) + cosine (0.4) -> ranked chunks + coverage
   |
   v
pipeline.py   sentence scoring by rare-term weight -> answer with [n] citations
```

**Retrieval is a hybrid on purpose.** BM25 is exact and strong on rare words; the vector side is smoother and survives a different word form. Both run over the same tokens: words, word bigrams, and 4-character prefixes that act as a cheap stemmer, so "cancel" still finds "cancellation".

**The coverage gate is what keeps it honest.** The query reports how much of the question's weight appears anywhere in the corpus. Below `MIN_COVERAGE` the service returns "I could not find this in the uploaded documents" instead of the nearest chunk. That is the difference between a demo and something you can leave running.

**Embeddings without a model download.** The default backend is signed feature hashing with corpus IDF, written in numpy. It needs no model file, no API key and no network, and it is deterministic. Set `EMBEDDING_BACKEND=sentence-transformers` to swap in a small neural encoder if you want better paraphrase matching.

**Answering.** By default the answer is composed from the strongest sentences in the retrieved chunks, so every word is traceable to the source. If `GEMINI_API_KEY` is set, the same retrieved context is passed to Gemini and the model writes the answer with the same citation markers; any failure falls back to the extractive answer, so the endpoint never depends on the network being up.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src uvicorn documind.main:app --reload
```

Open <http://127.0.0.1:8000/> for the web UI, or <http://127.0.0.1:8000/docs> for the OpenAPI docs.

```bash
curl -F "file=@samples/northwind-handbook.pdf" http://127.0.0.1:8000/api/v1/documents

curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many days of annual leave do I get, and how many can I carry over?"}'
```

```json
{
  "question": "How many days of annual leave do I get, and how many can I carry over?",
  "answer": "Every employee receives 21 working days of paid annual leave each calendar year, in addition to public holidays. [1] Leave accrues monthly at 1.75 days. [1]",
  "found": true,
  "mode": "extractive",
  "took_ms": 1,
  "sources": [
    {
      "marker": 1,
      "document": "northwind-handbook.pdf",
      "page": 1,
      "chunk_id": "…",
      "score": 0.661,
      "bm25": 1.0,
      "vector": 0.149,
      "text": "Annual leave Every employee receives 21 working days of paid annual leave…"
    }
  ]
}
```

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/` | the web UI |
| `GET` | `/api/v1/info` | version, embedding backend, answer mode, document and chunk counts |
| `GET` | `/api/v1/health/health` | liveness check |
| `POST` | `/api/v1/documents` | upload and index a file (multipart `file`) |
| `GET` | `/api/v1/documents` | list indexed documents with page and chunk counts |
| `DELETE` | `/api/v1/documents/{id}` | remove a document and its vectors |
| `POST` | `/api/v1/query` | `{"question": str, "top_k": int}` → answer with sources |

Unsupported file types, empty files and files over the size limit come back as `422` with a readable reason.

## Settings

Every value can come from the environment or a `.env` file.

| Setting | Default | Meaning |
| --- | --- | --- |
| `DATA_DIR` | `data` | where uploads and the SQLite index live |
| `MAX_UPLOAD_MB` | `20` | upload size limit |
| `CHUNK_SIZE` | `900` | target characters per chunk |
| `CHUNK_OVERLAP` | `150` | characters of overlap between chunks |
| `TOP_K` | `5` | chunks retrieved per question |
| `MIN_COVERAGE` | `0.3` | how much of the question must exist in the corpus before it answers |
| `EMBEDDING_BACKEND` | `hashed-tfidf` | `hashed-tfidf` or `sentence-transformers` |
| `EMBEDDING_DIM` | `4096` | hashing width |
| `GEMINI_API_KEY` | empty | set it to have Gemini write the answers |
| `GEMINI_MODEL` | `gemini-2.5-flash` | model used when a key is set |

## Tests

```bash
PYTHONPATH=src python -m pytest -q
```

Nine tests cover ingestion and chunking, answers that must come from the document, the refusal path for questions the documents do not cover, unsupported file types, deletion, index persistence across a restart, DOCX parsing and the HTTP endpoints.

## Layout

| Path | What is in it |
| --- | --- |
| `src/documind/main.py` | app, lifespan, static UI, info route |
| `src/documind/core/config.py` | settings |
| `src/documind/api/routes/` | `health.py`, `rag.py` (upload, list, delete, query) |
| `src/documind/documents/loader.py` | parsing to pages, chunking with overlap |
| `src/documind/rag/embeddings.py` | hashed TF-IDF, optional sentence-transformers |
| `src/documind/rag/store.py` | SQLite store, BM25 index, hybrid search, coverage |
| `src/documind/rag/pipeline.py` | ingest, retrieve, answer, citations |
| `static/index.html` | the web UI, no build step |
| `samples/` | a handbook PDF and a vendor agreement DOCX to try |
| `tests/` | pytest suite |

## Limits

- No OCR: a scanned PDF with no text layer is rejected with a clear message instead of indexed as noise.
- The index is rebuilt in memory on every ingest, which is fine for a handful of documents and would need incremental indexing for thousands.
- Answers are sentences lifted from the document, not prose. Set `GEMINI_API_KEY` for written answers, and remember the citations still come from the retrieval step, so a wrong citation means a wrong retrieval.
- No authentication, no per-user separation, single process. It is a service to build on, not a deployment.
- Hashed TF-IDF matches words, not meaning: a question phrased with completely different vocabulary can miss. That is what the optional neural backend is for.
