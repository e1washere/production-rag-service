# Retrieval-augmented generation service

A Python/FastAPI reference project for querying a document corpus with vector retrieval and configurable language-model providers.

## Architecture

```mermaid
flowchart LR
    A["Text / MD / PDF"] --> B["Chunking"]
    B --> C["Sentence Transformer"]
    C --> D["FAISS index"]
    Q["POST /query"] --> E["Retrieve top-k"]
    D --> E
    E --> F["LLM adapter"]
    F --> G["Answer + context + timing"]
```

The API's main execution path uses dense FAISS retrieval. The separate `app/search/` directory contains experimental hybrid search and reranking components that are not integrated into this path.

## Quick start

Python 3.11 is recommended. An embedding model must be downloaded on the first full ingestion.

```bash
git clone https://github.com/e1washere/production-rag-service.git
cd production-rag-service
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m scripts.ingest_docs --docs_dir data/sample --index_dir .cache/index
LLM_PROVIDER=mock uvicorn app.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is machine learning?","top_k":3}'
```

Mock mode returns a labelled retrieved excerpt, not an actual LLM answer. Set `LLM_PROVIDER` to `openai`, `groq` or `ollama` and configure the corresponding environment variables in [app/config.py](app/config.py) for real generation. Do not put credentials in the repository.

## Verification

```bash
python -m pytest -q tests/test_portfolio_regression.py
```

These focused offline tests exercise actual FAISS retrieval with mocked embeddings, score isolation, configuration and provider behavior. The full model integration and deployment are separate checks.

## Project map

| Path | Responsibility |
| --- | --- |
| `app/api.py` | HTTP API |
| `app/rag_pipeline.py` | Ingestion, retrieval, generation |
| `app/llm_providers.py` | Explicit mock and HTTP provider adapters |
| `app/search/` | Experimental hybrid retrieval |
| `infra/terraform/` | Azure infrastructure examples |
| `tests/` | Regression and integration tests |

**Status:** portfolio reference implementation, not a verified production deployment. Authentication, cloud infrastructure, observability and end-to-end evaluation require independent validation before public exposure. No quality, coverage, or latency benchmark is claimed without a reproducible measurement.
