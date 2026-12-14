# RFC RAG

A production-quality Retrieval-Augmented Generation system over **65 IETF RFCs** covering HTTP, OAuth 2.0, JOSE/JWT, and TLS. The POC can be extended to accommodate all the RFCs or any sort of similarly formatted text documents.

But why do all this?
Learn by doing...

And I had AWS free credits.


## Features

- **Hybrid Search** — Dense embeddings + version-aware metadata filtering to exclude obsoleted RFCs
- **Inline Citations** — Every claim is cited as `[RFC XXXX, Sec Y.Z]` and programmatically verified against retrieved context
- **Pluggable Backends** — Swap LLM, embedding model, reranker, and vector DB via config (local or AWS Bedrock). Why waste money on a POC. Alhough I ended up using Bedrock(FREE CREDITS FTW!!!). You do you.
- **Automated Evaluation** — Hit Rate@5, MRR, Citation Precision, and LLM-as-judge Faithfulness scoring
- **FastAPI** — I could have used TypeScript and ExpressJS but its POC and why not use Python 🐍. Query endpoint with structured responses including citations, sources, and latency. 
- **AWS-Ready** — Since I had free credits, I also added Dockerfile + EC2 setup script for free-tier deployment

## Architecture

```
65 RFCs (.txt) ──► Parser ──► 3,735 Chunks ──► Embeddings ──► ChromaDB
                                                                │
User Query ──► FastAPI ──► Embed Query ──► Vector Search ──► Rerank ──► LLM + Citations ──► Response
```

It's easy to create `──►`, just use - and - and ►. Done!
## Quick Start

Two setup paths — pick the one that fits your environment:

### Path A: AWS Bedrock  

```bash
uv venv --python python3.11
uv sync --extra bedrock --extra api --extra dev

python -m scripts.download_rfcs
cp .env.example .env
# Edit .env: set PROVIDER_EMBEDDINGS=bedrock, PROVIDER_LLM=bedrock, PROVIDER_RERANKER=bedrock

python -m pytest tests/ -v
python -m src.ingestion.indexer
uvicorn src.api.main:app --reload
```

### Path B: Local (free, requires HuggingFace access + Ollama)

```bash
uv venv --python python3.11
uv sync --extra local --extra dev

python -m scripts.download_rfcs
cp .env.example .env

# Download and start Ollama (https://ollama.ai)
ollama pull llama3.2

python -m pytest tests/ -v
python -m src.ingestion.indexer
uvicorn src.api.main:app --reload
```

## API Endpoints

```
GET  /health  — Provider configuration and status
POST /query   — { "question": "...", "include_obsolete": false, "rfc_filter": [9110] }
```

Response includes: `answer`, `citations` (with verified flag), `sources`, `latency_ms`.

## Providers

| Component | Local (Free) | AWS Bedrock (Paid) |
|-----------|-------------|---------------------|
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, 384d) | Titan Embed v2 (1024d) |
| LLM | Ollama (`llama3.2`) | Claude Haiku / Sonnet |
| Reranker | cross-encoder (`ms-marco-MiniLM-L-6-v2`) | Cohere Rerank v3.5 |
| Vector DB | ChromaDB (local, persistent) | ChromaDB (same) |

Set providers in `.env` — see [.env.example](.env.example) for all options.

## Project Structure

```
src/
├── config.py                  # Pydantic Settings v2, provider enums
├── ingestion/
│   ├── parser.py              # RFC text parsing, section splitting, chunking
│   └── indexer.py             # Embed chunks and store in vector DB
├── providers/
│   ├── base.py                # Abstract interfaces
│   ├── local.py               # sentence-transformers, Ollama, ChromaDB
│   ├── bedrock.py             # AWS Bedrock implementations
│   └── factory.py             # Provider creation from config
├── retrieval/
│   ├── engine.py              # Vector search + reranking + filtering
│   └── citations.py           # Citation extraction, verification, LLM generation
├── evaluation/
│   ├── generate_eval.py       # Golden QA dataset generator
│   └── run_eval.py            # Metric computation + reporting
└── api/
    └── main.py                # FastAPI application
docs/
└── AWS_SETUP.md               # Bedrock setup, IAM policy, cost estimates
deploy/
├── Dockerfile                 # Multi-stage build
├── docker-compose.yml         # Volume mounts for index + data
└── ec2-setup.sh               # EC2 instance setup script
```

## Evaluation

```bash
# Generate hand-curated golden QA dataset (no LLM needed)
python -m src.evaluation.generate_eval --manual

# Or generate with LLM (costs ~$0.10–0.50 depending on model)
python -m src.evaluation.generate_eval

# Run evaluation
python -m src.evaluation.run_eval

# Skip faithfulness scoring to save LLM costs
python -m src.evaluation.run_eval --no-faithfulness
```

## AWS Deployment (Free Tier)

```bash
# On EC2 t2.micro (Amazon Linux 2023):
sudo bash deploy/ec2-setup.sh

# Upload pre-built index + RFCs, then:
cd /opt/rfc-rag && docker-compose up -d
```

Uses pre-indexed ChromaDB (built locally) so the t2.micro only handles query-time inference. Free credits are finite.

## License

You use this code, you own the outcome. Don't sue me. 
