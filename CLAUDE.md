# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent finance/risk analysis system built on **LangGraph**. Six specialist agents (data, sentiment, valuation, fundamental, risk, writer) run sequentially in a "chain" workflow, then a separate "debate" workflow runs round-robin debate rounds (fundamental/sentiment/valuation) supervised by a `debate_manager` that converges on a buy/hold/sell recommendation. Flask backend ([backend/app.py](backend/app.py)) exposes a React frontend in [frontend/](frontend/).

## Common commands

### Run the full stack locally
```bash
# Terminal 1 — Ollama (only needed when MODEL_PROVIDER=ollama, the default when no OPENAI_API_KEY)
ollama serve

# Terminal 2 — Flask backend on port 8000 (NOT 5000, despite older docs)
source .venv/bin/activate
python -m backend.app

# Terminal 3 — Worker: runs queued pipeline jobs + refreshes stale snapshots.
# Required for cache-miss requests to ever resolve (the API only enqueues).
python -m src.worker

# Terminal 4 — React frontend on port 3000 (proxies /api → http://localhost:8000)
cd frontend && npm start
```

### Run the multi-agent workflow directly (no UI)
```bash
python -m src.main          # runs chain → debate, writes final_state.json, final_state_with_debate.json, and AnalysisReport_<TICKER>.pdf
```

### Tests
```bash
# Integration test using pre-saved JSON outputs in src/tests/json/
cd src/tests && pytest integration_test.py -v -s

# Single parametrized case
cd src/tests && pytest integration_test.py -v -s -k "GOOGL_1mo_2025-4-1"

# Regenerate the five JSON fixtures by re-running the full workflow, then run pytest
bash test_program.sh
```

The integration test compares the debate's BUY/SELL/HOLD recommendation against the actual average close-price delta over `horizon_days` after `end_date` — it only passes if the recommendation aligned with what subsequently happened in the market.

### Eval suite

```bash
python -m src.evals.eval_suite --ticker AAPL --runs 3
```

[src/evals/eval_suite.py](src/evals/eval_suite.py) is a standalone measurement script (not pytest — these are slow, non-deterministic quality metrics). It runs the full pipeline N times and reports: (a) structured-output success rate, (b) number grounding (fundamental-analysis numbers vs. retrieved filing chunks — an approximate hallucination signal), (c) BUY/HOLD/SELL recommendation stability across runs. Needs Postgres + an LLM provider; minutes per run.

### Setup
```bash
bash setup.sh               # installs frontend (npm), backend, and root Python deps
```

### Streamlit alternative UI (separate from the React app)
```bash
streamlit run chatgpt_ui.py
```

## Architecture

### Two LangGraph workflows in [src/main.py](src/main.py)

1. **`build_chain_graph()`** — `data → (sentiment ‖ valuation ‖ fundamental) → risk → writer → END`. `data` fans out to the three independent analyst agents, which run in parallel; `risk` has three incoming edges so LangGraph runs it once, after all three finish. Each node is a function in [src/agents.py](src/agents.py) taking a `State` (pydantic model with optional `MarketData`, `NewsBundle`, `SentimentSummary`, `ValuationMetrics`, `FundamentalAnalysis`, `RiskMetrics`, `RiskReport`, `DebateReport` fields).
2. **`build_final_recommendation_graph()`** — debate loop: `debate_manager` is the entry and the hub; `route_debate` conditionally dispatches to whichever specialist (`debate_fundamental`, `debate_sentiment`, `debate_valuation`) has the lowest turn count, until either consensus is reached (`terminated == "END"`) or `agent_max_turn` (default 5) is hit (`terminated == "ENDMAX"`), then routes to `writer`.

The backend's `/api/analyze` endpoint runs the chain graph, then constructs a `DebateReport`, attaches it to the resulting `State`, and runs the debate graph on top of it (with `recursion_limit=100`). The full run executes inside a watchdog thread with `ANALYZE_TIMEOUT_SECS` (default 900s).

### Horizon presets + snapshots

The product surface no longer accepts a user-supplied `period` / `horizon_days`. Every pipeline run is parameterised by one of three baked-in **horizon presets** defined in [src/utils/horizons.py](src/utils/horizons.py): `SHORT` (1mo lookback / 7d forecast / 24h freshness), `MID` (6mo / 30d / 72h), `LONG` (2y / 90d / 168h). The `HORIZONS` dict is the single source of truth — agents still read `state.period` / `state.horizon_days` as before; only the *caller* (worker / API) maps a horizon name into those fields.

`src/main.py:run_pipeline_for_horizon(ticker, horizon_name)` is the programmatic entry point for the worker and the on-demand API — it reuses the chain + debate graphs, times the run, persists a row to the `snapshots` table, and produces no file IO (unlike `run_all_graphs`, which is kept as the file-writing script for test-data generation).

Two DB tables live alongside `filings`/`filing_chunks` in [src/utils/db.py](src/utils/db.py) `SCHEMA_DDL`: `snapshots` (append-only — `(ticker, horizon, generated_at)`; "latest" is just `ORDER BY generated_at DESC LIMIT 1`, the same table drives the run/risk history timeseries) and `jobs` (queued on-demand requests + worker coordination; status `queued | running | ready | failed`, with a partial unique index `jobs_pending_uniq` ensuring at most one in-flight job per ticker+horizon). [src/utils/snapshots.py](src/utils/snapshots.py) holds the CRUD + queue helpers (`save_snapshot`, `get_latest_snapshot`, `is_fresh`, `list_snapshot_history`, `list_tracked_tickers`, `create_job`/`get_or_create_pending_job`/`claim_next_job`/`enqueue_stale_refreshes`, `update_job_status`) — that file is storage-only and never invokes the pipeline.

### Worker + async request flow

Computing a snapshot (chain + debate) takes minutes, so it runs out of the request path. The Flask backend ([backend/app.py](backend/app.py)) only **reads or enqueues**: `GET /api/snapshot/<ticker>/<horizon>` (and the legacy `POST /api/analyze`) return `200` + snapshot on a fresh cache hit, otherwise `get_or_create_pending_job` and return `202 {status, job_id}`. The client polls the same URL (or `GET /api/jobs/<id>`) until it flips to `200`. No SSE.

The worker ([src/worker.py](src/worker.py), `python -m src.worker`) is a separate serial loop: `claim_next_job()` (atomic `FOR UPDATE SKIP LOCKED`) → `run_pipeline_for_horizon(..., progress_cb=...)` (the callback writes coarse `"analyzing"`/`"debating"` phases into `jobs.progress`) → `update_job_status(ready|failed)`. When idle it periodically calls `enqueue_stale_refreshes()` to re-queue any `(ticker, horizon)` whose latest snapshot is past its freshness target (cron-replaceable in prod). Tune with `WORKER_POLL_SECONDS` (3) / `WORKER_REFRESH_SCAN_SECONDS` (300).

### LLM provider abstraction

[src/utils/config.py](src/utils/config.py) `get_llm()` auto-selects a provider in priority order: OpenAI (`OPENAI_API_KEY` → `gpt-4o`) → Anthropic → Google → Ollama (default `llama3.2:3b`, or `OLLAMA_MODEL`) → `MockLLM` fallback. Override with `MODEL_PROVIDER` env var. **AWS Bedrock** is an explicit-only provider (`MODEL_PROVIDER=bedrock`, via `langchain-aws` `ChatBedrockConverse`) — it is never chosen by `auto`, so the default priority is unchanged; it keeps inference inside the user's AWS account/region (pairs with the Bedrock task role in `deploy/iam/bedrock-task-role-policy.json`). The backend's `_detect_model_provider()` mirrors this logic at the HTTP layer (and resolves `MODEL_PROVIDER=auto` to either openai or ollama based on key presence; `bedrock` passes through as-is).

`get_embeddings()` follows the same pattern for RAG (OpenAI embeddings or Ollama `nomic-embed-text`).

### Fundamental RAG

[src/utils/rag_utils.py](src/utils/rag_utils.py) `FundamentalRAG` stores filings in **Postgres + pgvector** (not Chroma anymore): filing metadata in the `filings` table, chunk text + embeddings in `filing_chunks`. Connection and schema live in [src/utils/db.py](src/utils/db.py); `ensure_schema()` creates the `vector` extension and tables idempotently. Configure via `DATABASE_URL` (a `postgresql://` URL — a `postgresql+psycopg://` prefix is also accepted). A local Postgres with pgvector is required: `docker run -e POSTGRES_USER=finance -e POSTGRES_PASSWORD=finance -e POSTGRES_DB=finance_rag -p 5432:5432 pgvector/pgvector:pg16`.

The fundamental agent calls the `query_10k_documents` tool ([src/utils/tools.py](src/utils/tools.py)) via a LangGraph `create_react_agent`; that tool calls `retrieve_relevant_chunks()`, which does a cosine-distance (`<=>`) search filtered by ticker and filing date range. Chunks are namespaced by an `embedding_model` tag (provider + vector dimension), so OpenAI/Ollama/mock embeddings can coexist without a dimension clash — retrieval only ever compares same-dimension vectors. Ingestion is idempotent **per embedding model**: a filing already ingested under the active embedding model is skipped, but re-running ingest under a different provider adds that provider's chunks alongside the existing ones (one `filings` row, multiple providers' vectors in `filing_chunks`). To rebuild, `DROP TABLE filings, filing_chunks` (the `ON DELETE CASCADE` clears chunks with the parent filing).

Ingestion is **SEC EDGAR only** — the legacy local-PDF path (`data/filings/` + `batch_ingest_documents()`) has been retired. The fundamental agent, if a ticker has no stored filings, calls `edgar_ingest.ensure_filings(ticker)` rather than reading any local directory.

- **SEC EDGAR auto-ingest** — `python -m src.utils.edgar_ingest --tickers AAPL,MSFT --forms 10-K,10-Q --limit 4` downloads filings straight from the free EDGAR API, extracts text, and ingests via `ingest_text()`. Extracted text is archived to `FILINGS_RAW_DIR` (default `./data/filings_raw`, gitignored, regenerated on each ingest — retrieval reads from Postgres regardless). Cron-safe (idempotent by accession number — skips already-stored filings). Set `SEC_USER_AGENT` to a real contact string or SEC throttles requests. This is no longer only a manual CLI step: `edgar_ingest.ensure_filings(ticker)` runs **on-demand inside the worker pipeline** (`run_pipeline_for_horizon` calls it before the chain graph, so a fresh ticker on AWS gets its filings pulled — no-op with no network call when the ticker already has chunks under the **active embedding namespace**; a ticker ingested under a different provider's embeddings falls through and is re-embedded, and a broken embedder (dimension probe failed, e.g. an IAM denial) skips ingest instead of hammering EDGAR every run), and `edgar_ingest.refresh_tracked_filings(tickers)` runs as a **weekly worker sweep** over `list_tracked_tickers()` to pick up newly-released filings. Both swallow EDGAR/network errors so a flaky SEC API can never fail a pipeline run or kill the worker loop. Forms/limit are env-tunable via `EDGAR_FORMS` (default `10-K,10-Q`) / `EDGAR_LIMIT` (default `4`); the sweep interval is `WORKER_FILING_SCAN_SECONDS` (default `604800` = 7 days).

### Public-analyzer insights (N2)

[src/utils/insights.py](src/utils/insights.py) `build_insights()` produces a `PublicInsights` object ([schemas.py](src/utils/schemas.py)) with three best-effort sections: **technical/momentum** (SMA 50/200, RSI-14, 52-week range, trailing returns — computed from the persisted Polygon daily series), **valuation ratios** (P/E, P/S, net margin, ROE, debt/equity — from **SEC XBRL companyfacts** `data.sec.gov/api/xbrl/companyfacts/CIK…`, combined with the latest price), and a short **analyst-style LLM summary** grounded on those numbers. It's computed in the worker (`run_pipeline_for_horizon`, off the request path), persisted in the `snapshots.insights` JSONB column, and rendered by the frontend `InsightsPanel`. Every section swallows its own errors and returns `None`/`""` for missing inputs, so insights can never fail a pipeline run (no XBRL for a ticker → valuation omitted; degraded/mock LLM → summary skipped). Peer comparison was intentionally scoped out (needs a peer-universe data source).

### Agent structured output

The `sentiment` and `fundamental` agents are LangGraph `create_react_agent`s built with `response_format=(structuring_prompt, ExtractSchema)` — after the ReAct loop, langgraph runs a separate constrained-decoding call (`model.with_structured_output(...)`) and the parsed pydantic object lands in `result["structured_response"]`. This works identically for GPT-4o and small local models (e.g. llama3.x) because the schema is enforced by the decoder, not by prompt instructions.

The structuring step uses dedicated **`SentimentExtract` / `FundamentalExtract`** schemas ([src/utils/schemas.py](src/utils/schemas.py)) whose fields are **all required (no defaults)**. This is load-bearing: a field with a default is *optional* in the generated JSON schema, and smaller models silently skip optional fields — so the storage schemas (`SentimentSummary` / `FundamentalAnalysis`, whose fields all have defaults) cannot be used directly as the response format. The agent functions in [src/agents.py](src/agents.py) read `result.get("structured_response")`, fall back to an empty storage schema if it is absent (agent/structuring error), otherwise map the `*Extract` object into the storage schema while filling the system-owned fields (`ticker`, `methodology`, `filing_*`, `analysis_date`, `news_items_analyzed`) themselves. Schema list fields use the `StrList` type ([schemas.py](src/utils/schemas.py) `_coerce_str_list`), which flattens dict-shaped list items as defense-in-depth. When adding a field the model should produce, add it to both the `*Extract` schema and its storage counterpart, and extend the mapping in [src/agents.py](src/agents.py).

### State update pattern

Each chain agent returns a **partial dict** of only the field(s) it produces (e.g. `sentiment_agent` returns `{"sentiment": ...}`) — LangGraph merges that into the graph state, leaving every other field intact. This is what makes the parallel fan-out safe: the three parallel agents write disjoint keys, so there is no channel-write conflict. Do **not** return a full `State(...)` from a chain agent — two parallel nodes writing the same key (`ticker`, etc.) would raise `InvalidUpdateError`, and a partial `State(...)` construction silently drops the unset fields. `graph.invoke()` returns a plain dict; callers wrap it with `State(**result)`.

## Environment

Required env vars (set in `.env`, loaded via `python-dotenv`):
- `OPENAI_API_KEY` *or* run Ollama locally (one of the two)
- **AWS Bedrock** (opt-in): set `MODEL_PROVIDER=bedrock` to run inference through Bedrock via `langchain-aws`. `BEDROCK_MODEL_ID` selects the model (default `us.anthropic.claude-haiku-4-5-20251001-v1:0` — a cross-region Claude inference profile; the id must be enabled in your account), region from `AWS_REGION` / `AWS_DEFAULT_REGION`, credentials from the default AWS chain (ECS task role in prod — no keys in env). Optional Bedrock embeddings via `BEDROCK_EMBED_MODEL_ID` (default `amazon.titan-embed-text-v2:0`). Requires `pip install langchain-aws`; falls back to `MockLLM` if the package is missing or the client can't initialise.
- `DATABASE_URL` — Postgres+pgvector connection for the RAG store (default `postgresql://finance:finance@localhost:5432/finance_rag`)
- `SEC_USER_AGENT` — contact string for SEC EDGAR auto-ingest; `FILINGS_RAW_DIR` — where extracted filing text is archived (default `./data/filings_raw`)
- `USE_SEC_MCP` — set `1` to give the fundamental agent a self-hosted **SEC EDGAR MCP** server ([src/utils/mcp_tools.py](src/utils/mcp_tools.py)) exposing **exact XBRL financials** (`get_financials`, `get_company_facts`, `get_key_metrics`, …) *alongside* `query_10k_documents` (RAG is narrative-only, weak on exact numbers). Off by default; any failure degrades to RAG-only. Server is env-configurable: `SEC_MCP_URL` (connect to a running HTTP endpoint) **or** `SEC_MCP_COMMAND`/`SEC_MCP_ARGS` (spawn via stdio, default `uvx sec-edgar-mcp`); `SEC_MCP_TOOLS` narrows the exposed tools (default: the financials subset; `all` = every tool). The server reads `SEC_EDGAR_USER_AGENT`, auto-populated from `SEC_USER_AGENT`. Needs `langchain-mcp-adapters` + `uvx` (or a reachable HTTP server).
- `POLYGON_API_KEY` — for real news; falls back to synthetic briefs if missing
- `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_PROJECT` — for LangSmith tracing (optional)
- `ANALYSIS_MODE` — `chain` (default) or `debate`; can also be passed per-request as `mode` in the `/api/analyze` body
- `ANALYZE_TIMEOUT_SECS` — backend watchdog (default 900)
- `HOST`, `PORT` — Flask bind (defaults 127.0.0.1:8000)
- **API auth + enqueue rate limiting (I1)** — `API_KEYS` (comma-separated valid keys) and `ENQUEUE_RATE_LIMIT_PER_HOUR` (default `30`, `0` disables). Both gate **only the job-creation path** in `_resolve_snapshot` — reads/polls of cached snapshots stay open, so route-level limiting (which would throttle the 3s poll) is deliberately avoided. Auth is **opt-in**: with no `API_KEYS` set (local dev) enqueues are allowed unauthenticated; the rate limit still applies, keyed by API key when it is one of `API_KEYS`, else client IP. The client IP is the entry our own proxies added to `X-Forwarded-For`, `TRUSTED_PROXY_HOPS` from the right (default `2` = CloudFront → ALB; `0` ignores the header); with fewer entries, as in local dev, it is the connection's address. Callers send the key as `Authorization: Bearer <k>` or `X-API-Key: <k>`. The frontend attaches `X-API-Key` from build-time `REACT_APP_API_KEY` (unset locally). A 401 (`code: unauthorized`) or 429 (`code: rate_limited`, with `retry_after`) surfaces immediately in the UI. Note: the in-process rate-limit counter is per-server-process — fine for the single gthread backend; a shared store (Redis) would be needed across replicas.
- **Manual snapshot refresh** — `POST /api/snapshot/<ticker>/<horizon>/refresh` ([backend/app.py](backend/app.py)) enqueues a new run even while the current snapshot is still fresh (the read path only auto-enqueues once `freshness_hours` pass). Guards: requires an existing snapshot (404 `no_snapshot`), a min-age gate `REFRESH_MIN_AGE_HOURS` (default `1`, `0` disables — job dedup only stops *concurrent* duplicates; this stops chained back-to-back paid runs, 409 `too_fresh` + `retry_after_minutes`), and the same `_authorize_enqueue` gate as normal enqueues. Frontend: the "Refresh analysis" button on TickerView (`useAllSnapshots.refresh()`). Because the backend keeps serving the old still-fresh snapshot with 200 while the job runs, the poll loop carries a `refreshCtx` watermark: a 200 whose `generated_at` isn't newer than the pre-refresh snapshot counts as "still waiting" (the job row is polled for progress/failure instead) until a newer snapshot lands.
- **Bedrock tuning (N3)** — `BEDROCK_READ_TIMEOUT` (default `300`s; botocore's 60s default is too short for large-context Converse generations → `ReadTimeoutError`), `BEDROCK_CONNECT_TIMEOUT` (default `10`s), `BEDROCK_MAX_RETRIES` (default `3`, adaptive mode). Applied to both the Bedrock chat + embeddings clients in [config.py](src/utils/config.py).
- **Speed knobs (Bedrock/Claude latency)** — `DEBATE_MAX_TURNS` (per-specialist debate turn cap, default `2` — measured: 3 turns on Bedrock/Sonnet = 1274s / ~$1.43 for one MID run). The fundamental agent's RAG tool-call cap (**at most 3 batched `query_10k_documents` calls**) is baked into its prompt in [src/agents.py](src/agents.py) — not env-gated; each call batches many comma-separated sub-queries, and GPT-4o only made 1–2 calls anyway so it's a no-op there. Output length is governed by the `max_tokens` default in `get_llm()` ([config.py](src/utils/config.py)) — adjust it there.
- **LLM cost metering + budgets** — [src/utils/cost_meter.py](src/utils/cost_meter.py). Every chat model built by `get_llm()` gets a `UsageCallback` attached at construction (survives `create_agent`/`with_structured_output`, no config propagation needed) that accumulates exact `usage_metadata` token counts into the process-global `RUN_METER`, priced by a $/Mtok table keyed on the model id (`LLM_PRICE_INPUT_PER_MTOK`/`OUTPUT` override for unknown models). `run_pipeline_for_horizon` resets the meter per run and persists the total into `snapshots.cost_usd` (the column previously always NULL). Ceilings (`0` = off): `RUN_TOKEN_BUDGET` — hard per-run token ceiling, opt-in (unset = off); the callback raises `RunBudgetExceeded` *before* the next LLM call, failing the job with that reason via the existing failed-job UX; `DAILY_COST_BUDGET_USD` — **default `100`** — the worker checks `total_cost_last_24h()` (rolling window, cached 60s, fails open) before claiming and pauses while over budget (jobs stay queued, resumes as spend rolls off). Caveat: failed runs' spend is never persisted, so the daily gate under-counts; the per-run ceiling is the hard stop. The worker is serial, so the global meter is safe (a `Lock` covers the chain graph's parallel fan-out).

## Notes for editing

- The backend serializes `State` into a large hand-rolled dict in `/api/analyze` — when adding fields to a schema, also extend the `safe_get` block in [backend/app.py](backend/app.py) or the frontend won't see them.
- [langgraph.json](langgraph.json) registers two graph entrypoints (`chain` and `debate`) for the LangGraph CLI / Studio; `debate` points at `src/debate_agents.py:build_debate_graph` (separate from the `build_final_recommendation_graph` used at runtime by the backend).
- The writer agent renders a fixed Markdown template; it is not LLM-generated. The `## Investment Final Recommendation` section is appended only when `state.debate.consensus_summary` is present.
- Docker: `Dockerfile.backend` + `Dockerfile.frontend` + `docker-compose.yml` run backend on 8000 and frontend on 3000. AWS deployment is via ECS Express Mode (Fargate + ALB) for the backend/worker and S3/CloudFront for the frontend, documented in [AWS_DEPLOYMENT.md](AWS_DEPLOYMENT.md). The backend image serves gunicorn (gthread); the old App Runner setup is retired.
