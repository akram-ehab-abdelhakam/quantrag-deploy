# QuantRAG

**A citation-grounded question-answering system for Quantitative Finance, deployed on AWS.**

QuantRAG answers questions about option pricing, risk, trading and ML-in-finance
**only from a curated knowledge base** of lecture notes, textbooks and research
papers, and cites the source of every answer. If the answer is not in the
sources, it says so instead of making one up.

It is exposed both as a **REST API (FastAPI)** and as an **MCP server**, so it can
be used by applications and by AI agents (Claude Desktop, Claude Code, ...).

| | |
|---|---|
| Knowledge base | 377 chunks from curated quant-finance sources (lecture notes, arXiv papers, textbooks) |
| Retrieval | Hybrid: BM25 + TF-IDF vectors, min-max fused (`alpha = 0.5`) |
| Answering | LLM via OpenRouter, grounded prompt with numbered citations |
| Interfaces | REST (`/health`, `/search`, `/ask`) + MCP (`/mcp`, stdio) |
| Cloud | AWS: S3 (artifact storage) + EC2 (API hosting) |
| Tests | 25 offline test modules (pytest), no credentials needed |

---

## Team

| Member | Contribution |
|---|---|
| **Akram Ehab Abdelhakam** | Cloud deployment on AWS (S3 + EC2), FastAPI REST service, LLM selection and evaluation of the deployed model on the cloud, applying the cloud-computing concepts from our university course |
| **Youssef Magdy** | Originator of the idea, MCP server, contributed to the RAG pipeline |
| **Soliman Walid** | Contributed to the RAG pipeline |
| **Ahmed** | Collected the knowledge-base data from references and lecture notes |

---

## Architecture

```mermaid
flowchart LR
    subgraph Dev["Source"]
        GH["GitHub repository"]
    end
    subgraph AWS["AWS (us-east-2)"]
        S3["Amazon S3<br/>private, SSE-S3 encrypted,<br/>versioned, SHA-256 verified"]
        EC2["Amazon EC2<br/>Amazon Linux 2023<br/>systemd + uvicorn :8080"]
    end
    subgraph App["QuantRAG service"]
        API["FastAPI<br/>/health /search /ask /mcp"]
        RET["Hybrid retriever<br/>BM25 + TF-IDF"]
        KB[("Knowledge base<br/>377 chunks")]
    end
    LLM["LLM via OpenRouter"]
    USER["Client<br/>PowerShell / curl / MCP agent"]

    GH -->|"verified upload"| S3
    GH -->|"deploy"| EC2
    EC2 --> API
    USER -->|"HTTP + X-API-Key"| API
    API --> RET --> KB
    API -->|"/ask only"| LLM
```

| Module | Responsibility |
|---|---|
| `src/quantrag/api.py` | FastAPI app: `/health`, `/search`, `/ask`, and the MCP endpoint at `/mcp`; API-key auth |
| `src/quantrag/service.py` | `RagService`: one retrieval + answering pipeline shared by REST and MCP |
| `src/quantrag/bm25.py`, `hybrid_retriever.py`, `retriever.py` | Lexical, vector and hybrid retrieval |
| `src/quantrag/rag.py` | Grounded prompt construction and citation checking |
| `src/quantrag/server.py` | FastMCP server (`ask_quant_question`, `search_quant_kb`) |
| `src/quantrag/openrouter.py` | OpenRouter HTTP client with error, timeout and rate-limit handling |
| `src/quantrag/ingest/` | Offline pipeline: fetch, extract (formula-aware), chunk |
| `src/quantrag/config.py`, `errors.py` | Validated configuration and credential redaction |

---

## Cloud deployment on AWS

The project was deployed on AWS to apply the cloud-computing concepts from our
course: **separating storage from compute**, **least exposure**, **encryption at
rest** and **verifiable data integrity**.

### 1. Storage: Amazon S3

The project artifacts (source, tests, docs, configs and an upload manifest)
are stored in a dedicated S3 bucket under `research/quantrag-rag/`:

- **Block all public access:** on. Object ownership is bucket-owner-enforced, so ACLs are disabled.
- **Default encryption:** SSE-S3 (AES-256)
- **Bucket versioning:** enabled
- **Integrity:** a SHA-256 manifest was generated locally, every object was uploaded with the
  S3 SHA-256 additional checksum, and **71/71 objects matched**. ETags were not used as checksums.
- **Secrets excluded:** `.env` files and keys are never uploaded.

### 2. Compute: Amazon EC2

The API runs on an EC2 instance (Amazon Linux 2023, t3 family) as a `systemd`
service, started automatically by [`deploy/aws/ec2-user-data.sh`](deploy/aws/ec2-user-data.sh):

- **Security group:** only inbound TCP `8080` is open. There is no SSH.
- **IMDSv2:** required
- **Application auth:** `QUANTRAG_REQUIRE_AUTH=1`. `/search`, `/ask` and `/mcp` need an
  `X-API-Key`. Only `/health` is public.
- **Secrets:** stored in a root-only `/etc/quantrag.env` on the instance, never in the repo or the image.
- **Restart policy:** `Restart=always`

### 3. Testing the live service

```powershell
# Health check (public)
Invoke-RestMethod http://<EC2_PUBLIC_IP>:8080/health
# status
# ------
# ok

# Search the knowledge base (needs the API key)
$h = @{ "X-API-Key" = "<YOUR_QUANTRAG_API_KEY>" }
$body = @{ query = "What is the Black-Scholes PDE?"; k = 3 } | ConvertTo-Json
Invoke-RestMethod http://<EC2_PUBLIC_IP>:8080/search -Method Post -Headers $h -ContentType application/json -Body $body

# Grounded answer with citations (also needs OPENROUTER_API_KEY on the server)
$body = @{ question = "Explain delta hedging"; k = 3 } | ConvertTo-Json
Invoke-RestMethod http://<EC2_PUBLIC_IP>:8080/ask -Method Post -Headers $h -ContentType application/json -Body $body
```

Example questions:
`How is Value at Risk calculated?`, `How is Monte Carlo simulation used to price options?`,
`What is pairs trading and how is cointegration used?`,
`How is reinforcement learning used for portfolio management?`.
An out-of-scope question, such as `Who won the 2022 World Cup?`, returns an explicit
"not found in the sources" answer.

Container deployment to other platforms, such as Cloud Run, is described in [`DEPLOY.md`](DEPLOY.md).

---

## Knowledge-base ingestion (offline)

The ingestion pipeline is separate from the server runtime (`server.py` never
imports it). It turns the source CSVs into `data/chunks.jsonl`.

```bash
# install the optional heavy dependencies (pypdf, trafilatura, tiktoken, ...)
uv sync --extra ingest

# preview selection without any network access
uv run python -m quantrag.ingest --dry-run --profile core
uv run python -m quantrag.ingest --dry-run --profile all

# real run (respects robots.txt, caches downloads under data/raw/)
uv run python -m quantrag.ingest --profile core --max-tier 1 --limit 10
```

Key flags: `--profile {core,all}` (default `core`: tier <= 2 or a core
finance category), `--max-tier N`, `--limit N`, `--only-category TEXT`,
`--include-unreviewed`, `--target-tokens`, `--max-tokens` (hard cap, default
900), `--manual-csv`, `--manual-dir`.

Outputs: `data/chunks.jsonl`, `data/ingest_report.json`,
`data/ingest_report.csv`. A `--dry-run` writes
`data/ingest_report.dryrun.json` / `.dryrun.csv` instead, so previewing a
profile never overwrites the artifacts of the last real run. The report records a reason code for every skipped
or failed source (`not_extractable`, `access_blocked`,
`unsupported_resource_type`, `unsupported_content_type`, `needs_review`,
`needs_manual_review`, `landing_or_marketing`, `outside_core_profile`,
`duplicate_url`, `not_found`, `thin_page`, `empty_extraction`, `http_*`,
`robots_disallowed`, `extract_error: ...`, `manual_file_missing`).

### Manually downloaded sources

Some sources block crawlers via `robots.txt`. Download those by hand and list
them in `data/manual_sources.csv`:

```csv
title,url,category,file,priority_tier
Black-Scholes Notes,https://www.columbia.edu/~ks20/6712-14/6712-14-Notes-B-Scholes.pdf,Black–Scholes and Option Pricing,6712-14-Notes-B-Scholes.pdf,1
```

`file` is resolved relative to `data/manual/`. Manual files go through the
same extract/chunk path and are cited by their original `url`; no network
request is made for them. The manual directory is git-ignored except for its
README.

---

## Requirements

* Python >= 3.12
* [uv](https://docs.astral.sh/uv/) (recommended; a plain `pip` install works too)
* An OpenRouter API key and a model id that is available on your account

---

## Installation

```bash
git clone https://github.com/akram-ehab-abdelhakam/quantrag-deploy
cd quantrag-deploy

# with uv (creates .venv and installs the project in editable mode)
uv sync --extra dev

# or, with plain pip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Configuration

Configuration comes from environment variables. For local development, put them
in a `.env` file (git-ignored) — copy the template:

```bash
cp .env.example .env
```

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | yes | — | OpenRouter API key, sent as `Authorization: Bearer …` |
| `OPENROUTER_MODEL` | yes | — | Model id, e.g. `openai/gpt-4o-mini` (never hardcoded) |
| `OPENROUTER_BASE_URL` | no | `https://openrouter.ai/api/v1` | API base URL (proxy/testing) |
| `OPENROUTER_TIMEOUT_SECONDS` | no | `60` | Per-request timeout |
| `OPENROUTER_MAX_TOKENS` | no | `1024` | Cap on the completion length; bounding it caps the credit reserved per request |
| `OPENROUTER_APP_NAME` | no | `QuantRAG` | Sent as `X-Title` |
| `OPENROUTER_APP_URL` | no | — | Sent as `HTTP-Referer` |

Real environment variables always take precedence over the `.env` file.

> `.env` is excluded by `.gitignore`; only `.env.example` (placeholders) is
> committed. API keys are never written to logs or error messages — upstream
> payloads are passed through `redact()` before being surfaced.

---

## Running the server

The server uses **stdio** transport, so it is normally launched by an MCP
client rather than by hand:

```bash
uv run quantrag            # console script
# or
uv run python -m quantrag  # module entry point
```

For a quick manual smoke test (the server waits for MCP messages on stdin):

```bash
OPENROUTER_API_KEY=<your-openrouter-key> OPENROUTER_MODEL=openai/gpt-4o-mini uv run quantrag
```

`stdout` is reserved for the MCP protocol; all diagnostics are written to
`stderr`.

---

## Connecting an MCP client

### Claude Desktop / Claude Code (stdio)

Add to your client configuration (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "quantrag": {
      "command": "uv",
      "args": [
        "--directory", "/path/to/quantrag-deploy",
        "run", "quantrag"
      ],
      "env": {
        "OPENROUTER_API_KEY": "<your-openrouter-key>",
        "OPENROUTER_MODEL": "openai/gpt-4o-mini"
      }
    }
  }
}
```

### Any MCP client (generic JSON)

```json
{
  "mcpServers": {
    "quantrag": {
      "command": "/path/to/quantrag-deploy/.venv/bin/python",
      "args": ["-m", "quantrag"],
      "env": {
        "OPENROUTER_API_KEY": "<your-openrouter-key>",
        "OPENROUTER_MODEL": "openai/gpt-4o-mini"
      }
    }
  }
}
```

After connecting, the client can:

1. discover the tool — `tools/list` returns `ask_quant_question` with schema
   `{ "question": { "type": "string" } }`;
2. call it — `tools/call` with `{"question": "How do I compute a rolling Sharpe ratio?"}`
   returns the model's text answer.

`tests/test_integration_stdio.py` performs exactly this handshake against a
local mock OpenRouter, so the flow is verified offline.

---

## Tests, linting and type checks

The whole suite is offline and credential-free by default:

```bash
uv run pytest -q            # full suite (includes an end-to-end stdio MCP test)
uv run ruff check .         # lint
uv run ruff format --check .
uvx pyright                 # type check (pyright is run through uvx, not installed in .venv)
```

Optional live smoke test against the real OpenRouter API — never run by
default, and skipped unless explicitly enabled *and* credentials are present:

```bash
QUANTRAG_SMOKE=1 uv run pytest -m smoke -q
```

It reads the same `.env` as the server. Two account-side conditions make it
skip or fail even though the code is fine:

* **Free models** (`…:free`) are limited to 50 requests/day on a free-tier
  account; once exhausted the API answers `429` until the daily reset at
  00:00 UTC.
* **Paid models** reserve credit against `max_tokens`. With a near-empty
  balance OpenRouter answers `402`; keep `OPENROUTER_MAX_TOKENS` low.

What each layer covers:

| Area | File |
|---|---|
| Environment / `.env` configuration | `tests/test_config.py` |
| Error classes and credential redaction | `tests/test_errors.py` |
| OpenRouter HTTP client (mocked) | `tests/test_openrouter.py` |
| MCP tool handler (mocked backend) | `tests/test_server.py` |
| MCP protocol over stdio (real subprocess, mock backend) | `tests/test_integration_stdio.py` |
| Live OpenRouter round-trip (opt-in) | `tests/test_smoke_openrouter.py` |

The suite covers configuration validation, request construction (model id,
auth header, payload), and every failure mode: 401/403, 429 (with
`Retry-After`, including a non-numeric header), 4xx/5xx, timeouts, connection
errors, malformed JSON, missing `choices`, missing `content`, and credential
redaction in both exceptions and log records. The stdio tests additionally
assert that every line the server writes to stdout is a valid JSON-RPC
message and that the API key never appears on stdout or stderr.

---

---

## Project layout

```
quantrag-deploy/
├── .env.example              # placeholder configuration (no real keys)
├── Dockerfile                # container image (no secrets baked in)
├── DEPLOY.md                 # container / Cloud Run deployment notes
├── deploy/aws/
│   └── ec2-user-data.sh      # EC2 bootstrap: install, systemd service, auth
├── data/
│   ├── index/                # prebuilt index: chunks, TF-IDF vectors, manifest
│   └── *.csv                 # curated source lists
├── docs/                     # corpus notes and audit
├── scripts/                  # index build, retrieval evaluation, ground truth
├── src/quantrag/
│   ├── api.py                # FastAPI app (+ MCP at /mcp)
│   ├── service.py            # shared RAG pipeline
│   ├── bm25.py / hybrid_retriever.py / retriever.py
│   ├── rag.py                # grounded prompt + citations
│   ├── server.py             # FastMCP server
│   ├── openrouter.py         # LLM client
│   ├── ingest/               # fetch / extract / chunk pipeline
│   └── providers/            # LLM provider factory
└── tests/                    # 25 offline test modules
```

---

## Limitations

* Vector storage is an in-memory JSON index (no external vector database).
* The bundled index uses a local TF-IDF embedder (lexical vectors, not neural embeddings).
* Authentication is a static API-key list, not per-user identity.
* No streaming or multi-turn conversation state.
* The model id must exist on your OpenRouter account.
* The EC2 public IP changes when the instance is stopped and started (no Elastic IP is attached).

---

## Acknowledgements

Built as a university Cloud Computing project. Thanks to our instructor for the
guidance and feedback.
