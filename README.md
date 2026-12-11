# DocuMind AI

A FastAPI backend for document intelligence, at the scaffolding stage. What runs today is the application shell: a root route, a health route, and settings loaded from the environment. The document, RAG, database and AI packages exist but are empty.

## What runs

| Endpoint | What it returns |
| --- | --- |
| `GET /` | `message` with the app name, `status: running`, `version` |
| `GET /api/v1/health/health` | `status: healthy` and the application name |

`src/documind/main.py` builds the app with the title, version and debug flag from settings, registers the health router under the `/api/v1/health` prefix, and defines the root route.

## Settings

`src/documind/core/config.py` uses `pydantic-settings`. Three values, each overridable from the environment or from a `.env` file in the working directory:

| Setting | Default |
| --- | --- |
| `APP_NAME` | `DocuMind AI` |
| `APP_VERSION` | `1.0.0` |
| `DEBUG` | `False` |

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src uvicorn documind.main:app --reload
```

The package imports as `documind`, so `src` has to be on the path. Changing into `src` and running `uvicorn documind.main:app --reload` works too.

## Layout

| Path | What is in it |
| --- | --- |
| `src/documind/main.py` | the app, the root route, router registration |
| `src/documind/core/config.py` | settings from the environment |
| `src/documind/api/routes/health.py` | the health route |
| `src/documind/ai/`, `database/`, `documents/`, `rag/` | empty packages, reserved for the next phases |
| `tests/` | empty |
| `requirements.txt` | fastapi, uvicorn[standard], pydantic-settings |

## Limits

- No upload, parsing, OCR, chunking, embedding, retrieval or answer generation. `src/documind/rag/` is an empty `__init__.py`.
- No database, no migrations, no models.
- No tests: `tests/` holds an empty `__init__.py`.
- `__pycache__` directories with `.pyc` files are committed.
