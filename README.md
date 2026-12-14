# RFC RAG

A production-grade Retrieval-Augmented Generation system over **65 IETF RFCs** covering HTTP, OAuth 2.0, JOSE/JWT, and TLS. Built as a proof-of-concept, though it easily scales to the entire RFC catalog—or any other soul-crushing wall of monospace technical text you dare throw at it.

**Why did I build this?**
1. To learn by doing (the noblest of developer excuses).
2. I had AWS free credits ticking down like a movie bomb and refused to let Jeff Bezos keep a single cent.

---

## Features

- **Hybrid Search** — Dense embeddings paired with version-aware metadata filtering so deprecated RFCs from 1999 stop crashing the party and giving terrible advice.
- **Verified Inline Citations** — Every single claim is cited as `[RFC XXXX, Sec Y.Z]` and programmatically cross-examined against the retrieved context. If the LLM hallucinates, it gets thrown out of the club.
- **Pluggable Backends** — Swap your LLM, embedding model, reranker, and vector DB via config (Local vs. AWS Bedrock). Why burn real cash on a POC when you can run it on a toaster? *(Full disclosure: I used Bedrock anyway. FREE CREDITS FTW! You do you.)*
- **Automated Evaluation** — Tracks Hit Rate@5, MRR, Citation Precision, and LLM-as-a-judge Faithfulness scoring so you have hard numbers to back up your bragging rights.
- **FastAPI Backend** — Could I have used TypeScript and Express? Sure. Did I want to wrestle with `node_modules` for a weekend project? Absolutely not. Python 🐍 for the win. Serves a snappy `/query` endpoint returning answers, verified citations, sources, and latency.
- **AWS-Ready** — Comes with a multi-stage `Dockerfile` and an EC2 setup script for free-tier deployment, proudly sponsored by those expiring AWS credits.

---

## Architecture

```text
65 RFCs (.txt) ──► Parser ──► 3,735 Chunks ──► Embeddings ──► ChromaDB
                                                                │
User Query ──► FastAPI ──► Embed Query ──► Vector Search ──► Rerank ──► LLM + Citations ──► Response
```

*(Pro-tip: Crafting `──►` doesn't require dark magic—just type `-`, `-`, and `►`. Congrats, you are now an ASCII artist.)*

---

## Quick Start

Pick whichever setup path matches your hardware and your bank account:

### Path A: AWS Bedrock (Cloud / Free Credits Edition)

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

### Path B: Local (100% Free / "I Refuse to Pay for Tokens" Edition)

Requires HuggingFace access, Ollama, and a laptop fan ready for takeoff.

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

---

## API Endpoints

- `GET /health` — Confirms the server is alive and shows which providers are currently plugged in.
- `POST /query` — Interrogate the RFCs.

**Sample Request:**

```json
{
  "question": "What are the idempotent HTTP methods?",
  "include_obsolete": false,
  "rfc_filter": [9110]
}
```

*Response returns: `answer`, `citations` (complete with verification flags), `sources`, and `latency_ms`.*

---

## Providers

Configure your active stack in `.env` — check out `.env.example` for all the knobs, dials, and switches:

| Component | Local (Broke / Smart) | AWS Bedrock (Rich / Free Credits) |
| :--- | :--- | :--- |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384d) | Titan Embed v2 (1024d) |
| **LLM** | Ollama (`llama3.2`) | Claude Haiku / Sonnet or Ergo(I used Ergo) |
| **Reranker** | `cross-encoder` (`ms-marco-MiniLM-L-6-v2`) | Cohere Rerank v3.5 or amazon.rerank-v1:0 |
| **Vector DB** | ChromaDB (local, persistent) | ChromaDB (same, no need to overcomplicate) |

---

## Project Structure

```text
src/
├── config.py                  # Pydantic Settings v2, provider enums
├── ingestion/
│   ├── parser.py              # RFC text parsing, section splitting, chunking
│   └── indexer.py             # Embed chunks and stuff them into the vector DB
├── providers/
│   ├── base.py                # Abstract interfaces (for clean architecture points)
│   ├── local.py               # sentence-transformers, Ollama, ChromaDB
│   ├── bedrock.py             # AWS Bedrock implementations
│   └── factory.py             # Provider creation from config
├── retrieval/
│   ├── engine.py              # Vector search + reranking + metadata filtering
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

---

## Evaluation

Verify that your RAG actually retrieves facts instead of creative fiction:

```bash
# Generate a hand-curated golden QA dataset ($0.00 in LLM costs)
python -m src.evaluation.generate_eval --manual

# Or let an LLM generate it (costs ~$0.10–0.50 depending on how fancy you feel)
python -m src.evaluation.generate_eval

# Run the full evaluation suite
python -m src.evaluation.run_eval

# Skip faithfulness scoring if your free credits are running dangerously low
python -m src.evaluation.run_eval --no-faithfulness
```

---

## AWS Deployment (Free Tier)

```bash
# On EC2 t2.micro (Amazon Linux 2023):
sudo bash deploy/ec2-setup.sh

# Upload your pre-built index + RFCs, then fire it up:
cd /opt/rfc-rag && docker-compose up -d
```

> **Survival Tip:** This uses a pre-indexed ChromaDB (built locally) so the tiny `t2.micro` only has to survive query-time inference without bursting into flames. Free credits are finite, and AWS billing alerts hit hard.

---

## License

You use this code, you own the outcome. Don't sue me.
