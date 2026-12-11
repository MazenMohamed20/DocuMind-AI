# DocuMind AI

Upload a document, ask a question in plain language, and get an answer built from that document with the passage it came from. This is a working retrieval-augmented generation service, not a scaffold: PDF, DOCX, TXT, MD, HTML and CSV files are parsed, chunked, indexed, searched and answered. Scanned PDFs and photos of paper are read with OCR, and the index grows with each upload instead of being rebuilt from scratch.

![DocuMind AI answering a question about an uploaded handbook](docs/screenshot.png)

## What it does

1. **Ingest.** `POST /api/v1/documents` takes a file, extracts its text (page by page for PDFs), splits it into overlapping chunks, and stores every chunk with its vector. Pages with no text layer, and image uploads, are read with OCR.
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
ocr.py        pages with no text layer: PyMuPDF render + RapidOCR  ->  text
   |
   v
loader.py     sentence-aware split with overlap  ->  chunks (+ page number)
   |
   v
embeddings.py signed feature hashing, raw term frequencies  ->  one vector per chunk
   |
   v
store.py      SQLite: documents, chunks, raw vectors; in-memory BM25 index
   |
   v
store.py      query -> IDF rescale -> BM25 (0.6) + cosine (0.4) -> ranked chunks + coverage
   |
   v
pipeline.py   sentence scoring by rare-term weight -> answer with [n] citations
```

**Retrieval is a hybrid on purpose.** BM25 is exact and strong on rare words; the vector side is smoother and survives a different word form. Both run over the same tokens: words, word bigrams, and 4-character prefixes that act as a cheap stemmer, so "cancel" still finds "cancellation".

**The coverage gate is what keeps it honest.** The query reports how much of the question's weight appears anywhere in the corpus. Below `MIN_COVERAGE` the service returns "I could not find this in the uploaded documents" instead of the nearest chunk. That is the difference between a demo and something you can leave running.

**Embeddings without a model download.** The default backend is signed feature hashing with corpus IDF, written in numpy. It needs no model file, no API key and no network, and it is deterministic. Set `EMBEDDING_BACKEND=sentence-transformers` to swap in a small neural encoder if you want better paraphrase matching.

**Answering.** By default the answer is composed from the strongest sentences in the retrieved chunks, so every word is traceable to the source. If `GEMINI_API_KEY` is set, the same retrieved context is passed to Gemini and the model writes the answer with the same citation markers; any failure falls back to the extractive answer, so the endpoint never depends on the network being up.

## Scanned documents

A PDF from a scanner is a picture of text: `pypdf` returns an empty string for every page. DocuMind renders those pages and recognises the characters instead, so a scan and a digital file can sit in the same index.

```bash
pip install -r requirements-ocr.txt   # PyMuPDF + RapidOCR, ~40 MB, no model download
```

- Every PDF page with less than `OCR_MIN_CHARS` characters of text is re-read with OCR; pages that already have a text layer are left alone. Uploaded images (`.png`, `.jpg`, `.tif`, `.bmp`, `.webp`) go straight to OCR.
- The response tells you what happened: `ocr_pages` on the document, a badge in the UI, and `ocr: {available, reason}` on `/api/v1/info`.
- Without the OCR packages installed, a scan is rejected with the install command in the message, and a mixed PDF keeps the pages that did have text.
- Recognition runs locally on bundled ONNX models. It reads Latin script well and does not need an API key. Arabic needs a different recognition model, so an Arabic scan will come back thin or empty for now.

## The index grows instead of rebuilding

The old version re-tokenised and re-embedded the whole corpus on every upload. Now each chunk stores its raw term-frequency vector, which depends on that chunk alone and is written once. The corpus-wide IDF weighting is applied in memory and refreshed lazily after a change.

- Adding a document encodes only its own chunks; existing rows are never rewritten. A test asserts the stored vectors of an earlier document are byte-identical after a later upload.
- Deleting a document removes its rows and its share of the term statistics, nothing else.
- Ingest time per document stays flat as the corpus grows: a five-document run held at about 2 ms per upload while the index grew to 20 chunks.
- `POST /api/v1/index/rebuild` exists for the one case that really needs it: changing the embedding backend or its width. A database written by the previous version is detected and rebuilt once, automatically.
- `GET /api/v1/index` reports documents, chunks, OCR pages, average chunk size, database size, and whether a vector refresh is pending.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src uvicorn documind.main:app --reload
```

Open <http://127.0.0.1:8000/> for the web UI, or <http://127.0.0.1:8000/docs> for the OpenAPI docs.

With Docker (includes OCR):

```bash
docker build -t documind .
docker run --rm -p 8000:8000 documind
```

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
| `GET` | `/api/v1/info` | version, embedding backend, answer mode, counts, whether OCR is available |
| `GET` | `/api/v1/health/health` | liveness check |
| `POST` | `/api/v1/documents` | upload and index a file (multipart `file`) |
| `GET` | `/api/v1/documents` | list indexed documents with page, chunk and OCR page counts |
| `DELETE` | `/api/v1/documents/{id}` | remove a document and its vectors |
| `POST` | `/api/v1/query` | `{"question": str, "top_k": int}` → answer with sources |
| `GET` | `/api/v1/index` | index statistics |
| `POST` | `/api/v1/index/rebuild` | re-encode every chunk (only after changing the embedding backend) |

Unsupported file types, empty files, unreadable scans and files over the size limit come back as `422` with a readable reason.

## Settings

Every value can come from the environment or a `.env` file.

| Setting | Default | Meaning |
| --- | --- | --- |
| `DATA_DIR` | `data` | where uploads and the SQLite index live |
| `MAX_UPLOAD_MB` | `20` | upload size limit |
| `CHUNK_SIZE` | `900` | target characters per chunk |
| `CHUNK_OVERLAP` | `150` | characters of overlap between chunks |
| `OCR_ENABLED` | `true` | read scanned pages and images |
| `OCR_MIN_CHARS` | `24` | a PDF page with less text than this is treated as a scan |
| `OCR_DPI` | `200` | resolution the page is rendered at before recognition |
| `OCR_MAX_PAGES` | `60` | OCR page cap per file, so one huge scan cannot hang an upload |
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

Seventeen tests cover ingestion and chunking, answers that must come from the document, the refusal path for questions the documents do not cover, unsupported file types, deletion, index persistence across a restart, DOCX parsing, the HTTP endpoints, OCR on a generated scanned PDF and on an image, the message a scan gets when OCR is missing, a mixed digital/scanned PDF, and the incremental index (an earlier document's vectors stay byte-identical after a later upload, deletion leaves the rest searchable, stats and rebuild). The OCR tests skip themselves if the optional packages are not installed.

## Layout

| Path | What is in it |
| --- | --- |
| `src/documind/main.py` | app, lifespan, static UI, info route |
| `src/documind/core/config.py` | settings |
| `src/documind/api/routes/` | `health.py`, `rag.py` (upload, list, delete, query, index) |
| `src/documind/documents/loader.py` | parsing to pages, chunking with overlap |
| `src/documind/documents/ocr.py` | OCR for scanned pages and images |
| `src/documind/rag/embeddings.py` | hashed TF-IDF, optional sentence-transformers |
| `src/documind/rag/store.py` | SQLite store, BM25 index, incremental vectors, hybrid search |
| `src/documind/rag/pipeline.py` | ingest, retrieve, answer, citations |
| `static/index.html` | the web UI, no build step |
| `samples/` | a handbook PDF and a vendor agreement DOCX to try |
| `tests/` | pytest suite |
| `Dockerfile` | container image with the OCR extras installed |

## Limits

- OCR reads printed Latin script. Handwriting, unusual fonts and complex layouts (multi-column scans, tables) will lose text, and a misread digit is a misread answer. Arabic script needs a recognition model this build does not ship.
- OCR costs about a second per page, so a large scan is slower than a digital file; `OCR_MAX_PAGES` caps the work per upload.
- The index is incremental, but the IDF weighting still touches every vector in memory when the corpus changes, and BM25 scores every chunk per query. That is fine for thousands of chunks, not for millions; a real deployment would move retrieval into a vector store.
- Answers are sentences lifted from the document, not prose. Set `GEMINI_API_KEY` for written answers, and remember the citations still come from the retrieval step, so a wrong citation means a wrong retrieval.
- No authentication, no per-user separation, single process, and the SQLite file is the only state. It is a service to build on, not a multi-tenant deployment.
- Hashed TF-IDF matches words, not meaning: a question phrased with completely different vocabulary can miss. That is what the optional neural backend is for.
