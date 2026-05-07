# PLAN 
# Vector Lens — Project Plan

---

## 1. Idea & Vision

### The Problem

Vector databases are the backbone of every RAG pipeline, but debugging them is painful and primitive. When retrieval goes wrong — wrong chunks returned, scores unexpectedly low, latency spikes at scale — developers have almost no tooling to understand *why*. The current options are:

- **Print statements and manual score inspection** — tedious, unscalable, and gives no vector-space intuition
- **DB-specific admin UIs** (Qdrant Web UI, Milvus Attu) — locked to one database, no cross-backend comparison, no retrieval diagnostics
- **LLM observability tools** (Arize Phoenix, LangSmith) — trace the full pipeline but treat the vector DB as a black box; no index health, no embedding distribution, no query-level explanation
- **One-off Streamlit scripts** — not reusable, not packaged, not maintained

There is no tool that goes deep on the vector database layer itself — across multiple databases, with a real debugging interface, as a packaged product developers can just install and run.

### The Solution

**Vector Lens is a vector database debugger and visualizer** — a packaged deal of a Python SDK and a local debug UI that works across Qdrant, Pinecone, pgvector, and Milvus without changing your application code.

Think of it as a browser devtools panel, but for your vector database. You install it once, point it at your database, and get:

- **Query debugger** — fire a query, see scores, filter translations, and cross-backend diffs
- **3D vector explorer** — UMAP/t-SNE projection of your embedding space with query highlighting
- **Index health** — opinionated diagnostics on HNSW params, payload indexes, segment count, indexing lag
- **Eval runner** — nDCG, MRR, Recall, latency percentiles, MRL dimension sweep — all in the browser

### Design Principles

**DB-agnostic by design.** Every feature works the same way regardless of which vector database you're running. The same `debug_query()` call, the same health report format, the same UI — whether you're on Qdrant locally or Pinecone in production.

**Zero friction to install.** `pip install vector-lens[qdrant]` and `vlens serve`. No Docker required, no account, no API key for Vector Lens itself. Opens in the browser automatically.

**SDK + UI as one package.** The Python library and the React UI ship together. The built UI assets are bundled into the Python wheel — users never run `npm` commands.

**Importable in your pipeline.** Vector Lens is not just a CLI tool. You can call `debug_query()`, `health_check()`, and `diagnose_retrieval()` directly inside your RAG pipeline code for programmatic debugging and CI-integrated eval.

**Async-first, production-safe.** All DB calls are `async`. The library adds zero synchronous blocking to your pipeline. The local server runs independently and never touches your application's event loop.

### Who Is It For

- RAG engineers building and iterating on retrieval pipelines
- Platform teams managing self-hosted vector databases at scale
- Developers switching between vector DB vendors who need a neutral debugging layer
- Anyone who has ever asked "why did my vector search return the wrong chunk"

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     React UI                            │
│  QueryDebugger │ VectorExplorer │ IndexHealth │ EvalRunner │
└────────────────────────┬────────────────────────────────┘
                         │ REST + WebSocket
┌────────────────────────▼────────────────────────────────┐
│              FastAPI Server  (vlens serve)               │
│   /api/query  /api/health  /api/eval  /ws/projection    │
└────────────────────────┬────────────────────────────────┘
                         │ Python calls
┌────────────────────────▼────────────────────────────────┐
│                  Core Debug Engine                       │
│  debug_query()  health_check()  diagnose_retrieval()    │
│  compare_backends()  run_eval()                         │
└────────────────────────┬────────────────────────────────┘
                         │ Adapter interface
┌────────────┬───────────┼───────────┬────────────────────┐
│   Qdrant   │  Pinecone │ pgvector  │      Milvus        │
└────────────┴───────────┴───────────┴────────────────────┘
```

**Key architectural decisions:**
- Adapters are isolated — no adapter imports another, no native SDK types leak upward
- All inter-layer data uses Pydantic models defined in `adapters/base.py`
- `native_query` is populated per-adapter to show exact filter translations in the UI
- UMAP projection runs as an async background job, pushes coordinates over WebSocket
- The React `dist/` is bundled into the Python wheel — `pip install` gives the full UI

---

## 3. Phased Plan

---

### Phase 0 — Project Scaffolding ✅
*Goal: complete skeleton that compiles, imports cleanly, and has the full dev workflow in place before any logic is written.*

- [ ] Repository structure — all directories and stub files
- [ ] `pyproject.toml` — metadata, optional dependency groups (`vector-lens[qdrant]`, `vector-lens[all]`), CLI entry point, ruff + mypy config
- [ ] `.gitignore`, `README.md`, `LICENSE`
- [ ] `vlens.yaml.example` — documented config template
- [ ] `Makefile` — `make dev`, `make build`, `make test`, `make lint`, `make check`
- [ ] `docker-compose.dev.yml` — Qdrant, pgvector, Milvus containers for local dev and integration tests
- [ ] GitHub Actions — `ci.yml` (lint + unit tests on every push), `integration.yml` (full suite on main)
- [ ] Python stubs — every module with docstrings, `__all__`, and `NotImplementedError` bodies
- [ ] Frontend scaffold — Vite + React + TypeScript, proxy config, panel stubs, Zustand store stub
- [ ] First unit tests (`test_imports.py`) — verify public API surface, config validation, adapter registry

**Deliverable:** `pip install -e .` works, `python -m pytest -m unit` passes (5/5), full directory tree in place.

---

### Phase 1 — Adapter Layer
*Goal: real DB connections, real queries. The core abstraction that everything else builds on.*

#### Step 1.1 — Base models & ABC (`adapters/base.py`) ✅
All Pydantic models that flow between adapters and the core engine:
- `AdapterConfig`, `QdrantConfig`, `PineconeConfig`, `PgvectorConfig`, `MilvusConfig`
- `CollectionInfo`, `CollectionStats`
- `QueryRequest`, `QueryResult`, `QueryHit`
- `VectorRecord`
- `HealthFinding`, `HealthReport`
- `VecDBAdapter` ABC — `connect`, `disconnect`, `list_collections`, `collection_stats`, `query`, `get_vectors`, `health`

#### Step 1.2 — Qdrant adapter (`adapters/qdrant.py`) ✅
Full implementation using `AsyncQdrantClient`:
- `connect()` — HTTP and gRPC transport, Qdrant Cloud support via `api_key`
- `list_collections()` — handles both single and named vector configs
- `collection_stats()` — HNSW params, payload indexes, segment count, optimizer status
- `query()` — canonical filter → Qdrant `Filter` translation (`$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$and`, `$or`, `$not`), populates `native_query` for UI display
- `get_vectors()` — by ID, handles both UUID and integer IDs
- `health()` — 7 checks: reachability, collection status, ef_construct thresholds, m parameter, segment count, indexing lag %, payload index coverage

#### Step 1.3 — Adapter registry (`adapters/__init__.py`) ✅
`build_adapter(config)` factory with lazy imports — missing optional dependencies only raise at instantiation time, not at `import vlens`.

#### Step 1.4 — Pinecone adapter (`adapters/pinecone.py`) ⬜ *post-v1*
*Detailed plan in "Post-v1: Adapter Expansion" section below.*

#### Step 1.5 — pgvector adapter (`adapters/pgvector.py`) ✅

#### Step 1.6 — Milvus adapter (`adapters/milvus.py`) ⬜ *post-v1*
*Detailed plan in "Post-v1: Adapter Expansion" section below.*

**Deliverable:** `from vlens.adapters import build_adapter` + a `vlens.yaml` pointing at a real Qdrant instance → working queries and health reports.

---

### Phase 2 — Core Debug Engine
*Goal: the four public SDK functions, fully implemented.*

#### Step 2.1 — `core/rules.py` ⬜
Health check rule codes and severity thresholds as constants — decoupled from adapters so rules are testable in isolation and consistent across backends.

```python
# Example rule codes
HNSW_EF_CONSTRUCT_TOO_LOW = "hnsw_ef_construct_too_low"
MISSING_PAYLOAD_INDEX     = "no_payload_indexes"
HIGH_SEGMENT_COUNT        = "high_segment_count"
INDEXING_LAG              = "indexing_lag"
```

#### Step 2.2 — `core/debug.py` — `debug_query()` and `compare_backends()` ⬜

`debug_query(query_vector, collection, backends, top_k, filters)`:
- Fans out to all specified backends in parallel via `asyncio.gather`
- Returns `DebugQueryResult` — per-backend hits, scores, native queries, timing
- Cross-backend alignment: matches results by document ID, flags documents present in one backend but not another

`compare_backends(query_vector, collection, backend_a, backend_b)`:
- Wrapper around `debug_query` for two-backend diff
- Computes Jaccard similarity of top-k result sets
- Spearman rank correlation of scores
- Returns structured diff for the UI's side-by-side view

#### Step 2.3 — `core/health.py` — `health_check()` ⬜

`health_check(collection, backend)`:
- Calls `adapter.health(collection)` and enriches with cross-cutting logic
- Formats `HealthReport` with Rich for CLI output (`vlens check`)
- Returns the same model for both CLI and server/UI use

#### Step 2.4 — `core/diagnose.py` — `diagnose_retrieval()` ⬜

`diagnose_retrieval(query_vector, collection, backend, expected_ids)`:
- Retrieves top-k results (k = max(50, len(expected_ids) * 5))
- For each expected doc: finds its rank, score, score gap vs. top result
- Runs heuristic diagnosis: embedding distance issue vs. filter exclusion vs. index parameter issue
- Returns `DiagnosisResult` with per-doc findings and a plain-English summary

**Deliverable:** All four public SDK functions work end-to-end against a real Qdrant instance. `vlens check` prints a health report in the terminal.

---

### Phase 3 — Eval Harness
*Goal: reproducible, UI-driven evaluation with the metrics from the FiQA work.*

#### Step 3.1 — `eval/metrics.py` ⬜
Pure Python implementations (no external eval framework dependency):
- `ndcg_at_k(retrieved_ids, relevant_ids, k)` → float
- `mrr_at_k(retrieved_ids, relevant_ids, k)` → float
- `recall_at_k(retrieved_ids, relevant_ids, k)` → float
- `latency_percentiles(latencies_ms, percentiles)` → dict

#### Step 3.2 — `eval/cache.py` ⬜
Numpy memmap disk cache for corpus embeddings — prevents OOM on large datasets (learned from FiQA). Chunked cosine scoring against the memmap.

#### Step 3.3 — `eval/loaders.py` ⬜
Dataset loaders:
- `FiQALoader` — built-in, pre-validated
- `BEIRLoader` — standard benchmark format (BEIR covers 18 retrieval datasets)
- `CSVLoader` — `query, relevant_ids` columns, flexible delimiter

#### Step 3.4 — `eval/runner.py` — `run_eval()` ⬜

`run_eval(dataset, collection, backend, metrics, dim_truncations, latency_percentiles)`:
- Streams partial results via async generator (for WebSocket live updates)
- Sweeps MRL dimension truncations (1024/512/256/128) in a single pass
- Writes results to JSON (for `vlens eval` CLI output)

**Deliverable:** `vlens eval --dataset fiqa --backend local-qdrant --collection my_docs` produces a full evaluation report.

---

### Phase 4 — Projection Service
*Goal: interactive 3D vector space — DB-agnostic, incremental, no full rebuild on new docs.*

#### Step 4.1 — `projection/jobs.py` ⬜
Job state machine: `pending → running → complete | error`
- Job ID generation
- Result storage (coordinates + metadata per point)
- Async-safe state updates

#### Step 4.2 — `projection/worker.py` ⬜
- Fetches vectors from adapter via `get_vectors()`
- Runs `umap-learn` with configurable `n_neighbors`, `min_dist`, metric
- **Incremental projection**: new vectors use UMAP `transform()` on the fitted model — no full refit
- t-SNE option for smaller collections
- Pushes coordinate batches over WebSocket as they complete

**Deliverable:** Vector Explorer panel shows a real 3D point cloud from a Qdrant collection, with incremental updates working.

---

### Phase 5 — FastAPI Server
*Goal: the thin HTTP/WebSocket layer that connects the Python core to the React UI.*

#### Step 5.1 — `server/app.py` — FastAPI factory ⬜
- CORS middleware (always allows `localhost:7842` + `localhost:5173` + `vlens.yaml cors_origins`)
- Lifespan handler: connect all adapters on startup, disconnect on shutdown
- Static file serving from `vlens/server/static/` (the bundled React app)
- Adapter registry injected via FastAPI dependency

#### Step 5.2 — Routes ⬜

```
GET  /api/collections                     → list_collections (all backends)
GET  /api/collections/{name}/health       → health_check()
POST /api/query/debug                     → debug_query()
POST /api/query/diagnose                  → diagnose_retrieval()
POST /api/query/compare                   → compare_backends()
POST /api/eval/run                        → starts eval job, returns job_id
WS   /ws/eval/{job_id}                    → streams eval progress
WS   /ws/projection/{job_id}              → streams UMAP coordinates
GET  /api/config                          → current backend names + connection status
```

#### Step 5.3 — CLI implementation ⬜
`vlens serve`:
- Loads `vlens.yaml`, connects adapters, starts uvicorn
- Opens browser automatically (unless `--no-browser`)
- Prints connection status table with Rich

`vlens check`:
- Loads config, runs `health_check()` on all backends, prints Rich report

`vlens dev`:
- Starts Python server with `--reload` and Vite dev server in parallel via `subprocess`

**Deliverable:** `vlens serve` starts, browser opens at `localhost:7842`, collections load, health check API responds.

---

### Phase 6 — React UI
*Goal: four panels that actually work, with real data from the Python server.*

#### Step 6.1 — Layout & routing ⬜
- Top navigation: panel tabs
- Left sidebar: backend selector + collection selector (persists across panels, syncs to Zustand store)
- Connection status indicator

#### Step 6.2 — Query Debugger panel ⬜
- Query input (text → embedding, or raw vector paste)
- Filter builder (CodeMirror JSON editor)
- Backend multi-select + top-k slider
- Results: ranked list per backend side-by-side
- Each result card: rank, score, payload preview, expandable native query
- Diff toggle: highlights docs in one backend but not another

#### Step 6.3 — Vector Explorer panel ⬜
- Three.js canvas via `@react-three/fiber`
- UMAP/t-SNE toggle + parameter sliders (`n_neighbors`, `min_dist`)
- Points colored by document source; color-by-score mode when query is active
- Query vector rendered as a distinct shape (not a dot) when a query fires
- Hover tooltip: chunk text preview
- Incremental update: new points appear without full redraw

#### Step 6.4 — Index Health panel ⬜
- Card per backend
- Severity-rated findings list (error / warning / info) with icons
- Expandable detail per finding: raw metric + recommended action
- Re-check button

#### Step 6.5 — Eval Runner panel ⬜
- Dataset upload (CSV or BEIR format)
- Metric checkboxes, dim truncation multi-select
- Live progress bar (WebSocket)
- Charts update in real time: nDCG@10 bar chart, latency percentile chart, MRL dimension curve
- Export results as JSON

**Deliverable:** Full working UI — all four panels functional with real Qdrant data.

---

### Pre-v1 Feature Enhancements
*Features identified before the first release to make the core workflow complete and actionable. Ordered by priority.*

#### Step 6.6 — Result diff table [P1] ⬜
Fills the gap in compare mode: aggregate statistics already exist (Jaccard, Spearman ρ) but there is no per-result breakdown.

**Data already in API:** `alignments[].ranks` (per-backend rank dict), `alignments[].scores`, `present_in`, `missing_from` — no backend changes needed.

**New UI component** — table in compare mode results:
- Columns: `ID · rank in A · rank in B · rank delta (Δ) · score in A · score in B · score diff · missing flag`
- Rows for every unique ID across both backends
- Missing flag highlights IDs present in only one backend
- Rank delta: `rank_a − rank_b`; colour-coded positive (A ranked higher) / negative (B ranked higher)

#### Step 6.7 — Query summary/verdict [P1] ⬜
The existing `DiagnosisResult.summary` just counts ("2/3 retrieved; 1 not found"). A verdict classifies the likely root cause.

**Backend change** (`vlens/core/diagnose.py`): extend `_summarize()` to aggregate `findings[].code` across all diagnosed documents and produce a dominant-pattern verdict:
- If majority have `POSSIBLE_INDEX_RECALL_ISSUE` → "Most likely: HNSW index recall too low"
- If majority have `POSSIBLE_EMBEDDING_MISMATCH` → "Most likely: embedding mismatch"
- If majority are `EXPECTED_DOCUMENT_NOT_FOUND` → "Most likely: documents missing from index or ID format mismatch"
- If majority have `POSSIBLE_FILTER_EXCLUSION` → "Most likely: active filter is excluding expected documents"

**UI change** (`QueryDebugger.tsx`): render verdict as a prominent coloured banner above the per-document breakdown, not a plain `<p>` tag.

#### Step 6.8 — Query → Vector Explorer jump [P1] ⬜
Ties the typical workflow together: debug → diagnose → visualise. Without this, users must manually re-enter IDs in the explorer.

**State management**: add `explorerSeedIds` and `explorerQueryVector` fields to Zustand store. VectorExplorer reads these on mount and auto-triggers a projection when they are non-empty.

**UI in QueryDebugger**: add a "View in Explorer" button on debug and diagnose results that:
1. Populates `explorerSeedIds` with: retrieved IDs + expected IDs (if diagnose mode)
2. Populates `explorerQueryVector` with the query vector
3. Navigates to the Vector Explorer panel

**UI in VectorExplorer**: on load, if seed state is present, pre-fill the ID input, fire the projection automatically, and render the query vector as a distinct marker (different shape/colour) among the projected points.

#### Step 6.9 — Ground truth metric per query [P2] ⬜
The Eval Runner computes nDCG/MRR/Recall across many queries in bulk. The QueryDebugger in diagnose mode shows per-doc rank and found/retrieved status, but no single-query aggregate metrics.

**Backend change** (`vlens/core/diagnose.py` or route): when `expected_ids` are provided, compute and return:
- `recall_at_k`: how many expected IDs appeared in top-k
- `mrr`: reciprocal rank of the first hit
- `hit_count` / `total_expected`

**UI change** (`QueryDebugger.tsx`): render three metric tiles (Recall@k, MRR, Hits) directly below the summary card in diagnose mode — same tile style as EvalRunner.

---

### Post-v1: Adapter Expansion
*Milvus and Pinecone adapters are stubs today. Both require significant implementation and real-world testing before being included in a release.*

#### Step 1.4 — Pinecone adapter (`adapters/pinecone.py`) ⬜ *post-v1*
- Pinecone REST SDK (`pinecone-client`), serverless and pod index support
- Namespace handling (maps to Vector Lens's collection concept)
- Metadata filter translation (`$eq`, `$in`, `$gt`, `$gte`, `$lt`, `$lte`)
- `get_vectors()` via fetch-by-ID endpoint
- Health: index readiness, vector count vs. capacity, replicas

#### Step 1.6 — Milvus adapter (`adapters/milvus.py`) ⬜ *post-v1*
- PyMilvus async client, schema-defined collections, partition keys
- HNSW and IVF_FLAT index type detection for health checks
- Filter translation (Milvus boolean expression syntax)
- `get_vectors()` via primary-key query

---

### Phase 7 — Packaging & Distribution
*Goal: `pip install vector-lens[qdrant]` gives a complete, working tool with no extra steps.*

#### Step 7.1 — Build pipeline ⬜
- `make build-ui` → `npm run build` → copy `ui/dist/` → `vlens/server/static/`
- `make build` → build Python wheel with static assets bundled
- Automated in CI: build step runs before PyPI publish

#### Step 7.2 — PyPI publish workflow ⬜
- GitHub Actions `release.yml` — triggers on git tag `v*`
- Builds wheel + sdist, publishes to PyPI via trusted publisher (OIDC, no stored secrets)

#### Step 7.3 — Documentation ⬜
- `docs/` — MkDocs or plain Markdown
- Getting started guide
- vlens.yaml reference
- SDK API reference (auto-generated from docstrings)
- "How to debug a bad retrieval" tutorial

---

---

## 5. Stack Summary

| Layer | Technology | Why |
|-------|-----------|-----|
| Python version | 3.10+ | `match` statements, native `X \| Y` unions |
| Package manager | pip + pyproject.toml (hatchling) | Standard, no extra tooling |
| Web framework | FastAPI + uvicorn | Async-native, WebSocket support, auto OpenAPI docs |
| CLI | Typer | Clean `--help`, subcommands, Rich integration |
| Validation | Pydantic v2 | Fast, strict, great error messages |
| DB clients | qdrant-client (async), pinecone, asyncpg+pgvector, pymilvus | Official SDKs, lazy-imported |
| Projection | umap-learn + scikit-learn | Best-in-class UMAP, `transform()` for incremental |
| Eval math | numpy + scipy | ndcg/MRR from scratch, memmap for OOM prevention |
| Lint + format | ruff | Replaces flake8 + black + isort, dramatically faster |
| Type checking | mypy (strict on core) | Catches bugs before runtime |
| Testing | pytest + pytest-asyncio | Async test support, marker-based unit/integration split |
| Frontend | React 18 + TypeScript | Type-safe, component model |
| Build tool | Vite | Fast HMR, simple proxy config |
| 3D rendering | Three.js via @react-three/fiber | React-friendly Three.js wrapper |
| Charts | Recharts | Composable, TypeScript-native |
| State | Zustand | Lightweight, no boilerplate |
| CI | GitHub Actions | Free for open source, Docker support |




## Progress 

# Vector Lens Progress Tracker

Last updated: 2026-05-07 (packaging verification in progress)

## Current Status

Vector Lens's Python backend and React UI are both functionally complete. Phases 0–6
are done. All pre-v1 feature enhancements (6.6–6.9), adapter completions,
UI redesign steps, and pre-packaging verification checks are complete. Phase 7
packaging is underway: local wheel/sdist builds and fresh-venv install checks
are verified; release automation is next.

## Done

### Phase 0 - Scaffolding

| File or Directory | Status |
|-------------------|--------|
| `pyproject.toml` | Package metadata, optional dependencies, CLI entry point, ruff/mypy/pytest config |
| `Makefile` | Developer command targets defined |
| `LICENSE` | Present |
| `.gitignore` | Python, Node, editor, credential, and generated asset ignores |
| `README.md` | Basic project overview, quick start, and adapter status |
| `vlens.yaml.example` | Documented starter config with Qdrant active and planned adapters commented |
| `docker-compose.dev.yml` | Local Qdrant, pgvector/Postgres, and Milvus stack |
| `.github/workflows/ci.yml` | Python and UI checks workflow |
| `.github/workflows/integration.yml` | Live DB integration workflow |
| `tests/` | Initial pytest fixtures, import smoke tests, pgvector init fixture |
| `ui/` | Minimal Vite + React + TypeScript scaffold and panel placeholders |
| `vlens/server/static/.gitkeep` | Placeholder for bundled UI assets |
| Python package skeleton | Empty modules replaced with import-clean stubs/placeholders |

Notes:

- Root-level `ci.yml` and `integration.yml` draft files deleted (canonical versions are in `.github/workflows/`).

### Phase 1 - Adapter Layer, Qdrant Complete

| File | Status |
|------|--------|
| `vlens/adapters/base.py` | Full shared Pydantic model set and `VecDBAdapter` ABC |
| `vlens/adapters/__init__.py` | `build_adapter()` factory with lazy imports |
| `vlens/adapters/qdrant.py` | Async Qdrant adapter with connect, query, stats, vector fetch, filter translation, and health checks |
| `vlens/adapters/pinecone.py` | Import-clean planned adapter placeholder |
| `vlens/adapters/pgvector.py` | Full asyncpg + pgvector adapter: connect/disconnect with pool, metric auto-detection from pg_indexes, list_collections, collection_stats, query, get_vectors, health (5 checks), filter translation, vector parsing |
| `vlens/adapters/milvus.py` | Import-clean planned adapter placeholder |

### Config Layer

| File | Status |
|------|--------|
| `vlens/config/schema.py` | `VlensSettings`, `BackendConfig`, `VlensConfig`, validation helpers |
| `vlens/config/loader.py` | YAML loading, env interpolation, adapter config resolution |
| `vlens/config/__init__.py` | Public config exports |

### Phase 2 - Core Debug Engine, First Pass Complete

| File | Status |
|------|--------|
| `vlens/core/__init__.py` | Exports core SDK functions |
| `vlens/core/rules.py` | Shared severity/status constants, rule codes, thresholds, finding helpers |
| `vlens/core/debug.py` | Multi-backend `debug_query()`, two-backend `compare_backends()`, hit alignment, Jaccard and Spearman metrics |
| `vlens/core/health.py` | `health_check()` and concurrent `health_check_many()` wrapper |
| `vlens/core/diagnose.py` | `diagnose_retrieval()` with heuristic per-document findings |

### Phase 3 - Eval Harness, Complete

| File | Status |
|------|--------|
| `vlens/eval/metrics.py` | Implemented binary nDCG@k, MRR@k, recall@k, and latency percentiles |
| `tests/unit/test_eval_metrics.py` | Unit coverage for ranking metrics, duplicate handling, invalid k, and percentile edge cases |
| `vlens/eval/loaders.py` | Implemented `EvalQuery`, `EvalDataset`, and strict `CSVLoader` requiring query text, vector, and relevant IDs |
| `tests/unit/test_eval_loaders.py` | Unit coverage for CSV aliases, JSON/delimited values, and validation errors |
| `vlens/eval/cache.py` | Implemented numpy memmap-backed `EmbeddingCache` with open/close/get/set and context manager |
| `vlens/eval/runner.py` | Implemented async `run_eval` generator streaming `EvalProgress` with running-mean metrics, latency percentiles, and optional dim truncations |
| `tests/unit/test_eval_cache.py` | Unit coverage for round-trip, persistence across reopen, overflow, dimension mismatch, and context manager |
| `tests/unit/test_eval_runner.py` | Unit coverage via fake adapter: event count, metric accumulation, dim truncations, latency tracking, unknown metric error |

### Phase 4 - Projection Service, Complete

| File | Status |
|------|--------|
| `vlens/projection/jobs.py` | `ProjectionParams`, extended `ProjectionJob` (progress, timestamps), async-safe `ProjectionJobStore` with state transitions and fitted-model cache |
| `vlens/projection/worker.py` | `run_projection` async generator — fetches vectors, runs UMAP/t-SNE in thread-pool executor, streams `ProjectionPoint` batches, updates job store; incremental UMAP via `transform()` using `base_job_id` |

### Phase 5 - FastAPI Server, Complete

| File | Status |
|------|--------|
| `vlens/server/deps.py` | Shared FastAPI dependency helpers: `get_adapters`, `get_job_store`, `get_eval_jobs`, `get_vlens_config`, `require_adapter` |
| `vlens/server/app.py` | Lifespan connects all adapters + initialises stores; CORS with extra origins from config; REST routers + WebSocket routes registered; React SPA served from `static/` when present |
| `vlens/server/routes/config.py` | `GET /api/config` — backend names and types |
| `vlens/server/routes/collections.py` | `GET /api/collections` (fan-out, fault-tolerant) + `GET /api/collections/{backend}/{collection}/health` |
| `vlens/server/routes/query.py` | `POST /api/query/debug`, `compare`, `diagnose` — typed request models, calls core engine |
| `vlens/server/routes/eval.py` | `POST /api/eval/run` — loads CSV dataset, starts background task, returns `job_id` immediately |
| `vlens/server/websocket/eval_stream.py` | `WS /ws/eval/{job_id}` — drains asyncio Queue, forwards `EvalProgress` as JSON until sentinel or error |
| `vlens/server/websocket/projection_stream.py` | `WS /ws/projection` — accepts params in first JSON message, creates job, streams `ProjectionPoint` batches, supports incremental `base_job_id` |
| `vlens/cli.py` | `vlens serve` (uvicorn + auto browser-open), `vlens check` (Rich health table), `vlens eval` (CLI eval → JSON file), `vlens dev` (uvicorn --reload + Vite subprocess) |

## Verification

- No empty Python modules remain under `vlens/`.
- Python syntax compilation passed for the `vlens/` package with Python 3.11.
- Project dependencies installed successfully with `pip install -e ".[all,dev]"`.
- Unit test suite passed: `pytest -m unit -v` -> 24 passed (pre Phase 3 additions).
- Ruff passed: `ruff check vlens/ tests/`.
- Mypy passed: `mypy vlens/`.
- Mypy currently prints a harmless note about unused overrides for optional third-party module sections.
- All Phase 5 server and CLI imports verified clean against project venv.

### Live Backend Verification (against real Qdrant, 800k vectors, dim=768)

| Endpoint | Result |
|----------|--------|
| `GET /api/config` | ✅ |
| `GET /api/collections` | ✅ (fixed qdrant-client 1.9 compat: `query_points`, `points_count`, `_extract_vec_params`) |
| `GET /api/collections/{backend}/{collection}/health` | ✅ |
| `POST /api/query/debug` | ✅ real hits returned |
| `POST /api/query/compare` | ✅ correct 404 with single backend |
| `POST /api/query/diagnose` | ✅ found/not-found paths both exercised |
| `POST /api/eval/run` + `WS /ws/eval/{job_id}` | ✅ ndcg=0.53, mrr=1.0, recall=0.4, p50=18ms |
| `WS /ws/projection` | ✅ UMAP 50 vectors → 5 batches of x/y/z coordinates |

### pgvector Adapter — Live Verification (800k vectors, dim=768, same dataset as Qdrant)

| Feature | Status |
|---------|--------|
| asyncpg connection pool (per-operation acquire) | ✅ |
| Distance metric auto-detection from `pg_indexes.indexdef` | ✅ |
| `_build_where` — Vector Lens canonical filter → parameterised SQL (`$1` reserved for vector) | ✅ |
| `list_collections` — `atttypmod` for dimension, single `CollectionInfo` | ✅ |
| `collection_stats` — `pg_total_relation_size`, index type from `pg_indexes` | ✅ |
| `query` — vector passed as string for asyncpg (`$1` fix), filter params `$2+` | ✅ (fixed: asyncpg needs string not list) |
| `get_vectors` — `WHERE id = ANY($1)`, `vector::text` cast, `_parse_vector` | ✅ |
| `health` — 5 checks: reachability, pgvector ext, table exists, HNSW/IVFFlat index, empty table | ✅ |
| Cross-backend compare (Qdrant vs pgvector, real vector) | ✅ Jaccard=1.0, rank_spearman=0.988, score_spearman=1.0 |

**Note:** Jaccard=0.0 with random query vectors is expected behaviour — random 768-dim queries hit a flat cosine similarity landscape where ANN indexes diverge. Verified correct with real stored vectors.

### Phase 6 - React UI (Complete)

Theme: dark + indigo-violet. Full design spec in `UI.md`.

| Step | Task | Status |
|------|------|--------|
| 1 | Deps: tailwindcss, react-router-dom, lucide-react, @react-three/drei | ✅ |
| 2 | Tailwind config, design tokens, index.css, font import | ✅ |
| 3 | Layout — TopBar + Sidebar + router shell | ✅ |
| 4 | API client + TypeScript types | ✅ |
| 5 | Shared components | ✅ |
| 6 | IndexHealth panel | ✅ |
| 7 | QueryDebugger panel | ✅ |
| 8 | EvalRunner panel | ✅ |
| 9 | VectorExplorer panel (Three.js point cloud + WS streaming) | ✅ |
| 10 | VectorExplorer enhancements — bloom, payload coloring, click-select, neighbour lines, auto-rotate, HUD, color legend | ✅ |
| 11 | VectorExplorer — 2D/3D projection toggle (`n_components` wired backend → frontend) | ✅ |
| 12 | VectorExplorer — HDBSCAN clustering (`POST /api/projection/{job_id}/cluster`, color-mode toggle, noise points) | ✅ |
| 13 | EvalRunner — multi-source dataset input: CSV, JSON/JSONL, Collection sample (`JSONLoader`, `sample_collection`) | ✅ |

### Pre-v1 Feature Enhancements

| Step | Task | Status |
|------|------|--------|
| 6.6 | Result diff table in compare mode — ID, rank A/B, Δ rank, score A/B, Δ score, missing flag | ✅ |
| 6.7 | Query summary/verdict — dominant root-cause classification banner in diagnose mode | ✅ |
| 6.8 | Query → Explorer jump — "View in Explorer" button seeds VectorExplorer with result IDs, auto-projects on arrival | ✅ |
| 6.9 | Ground truth metric per query — Recall@k, MRR tiles in diagnose mode | ✅ |

### Post-launch Fixes

| Fix | Status |
|-----|--------|
| t-SNE perplexity auto-clamped to `max(1, min(perplexity, n_samples - 1))` — prevents crash on small point sets | ✅ |
| `BEIRLoader` stub removed from `vlens/eval/__init__.py` export — replaced by `JSONLoader` + `sample_collection` | ✅ |

### UI Redesign

Redesign plan in `UI.md` (Improvements section). Three.js kept for Vector Explorer. Navbar/topbar left as-is. Dramatic mode only for Explorer (no calm/dramatic toggle).

| Step | Task | Status |
|------|------|--------|
| R0 | Design tokens — ink palette, Geist/Geist Mono fonts, CSS variables (`--grad`, `--vio-soft`, `--cy-soft`), `::selection`, focus ring | ✅ |
| R1 | Component library — Button (gradient primary + glow), Badge (dot + vio/cy variants), ScoreBar (gradient fill + mount animation), CodeBlock (deeper bg + cyan text), Card (inset highlight), Input/Textarea/Select (kicker labels + vio focus ring), EmptyState (icon tile + radial glow), SegmentedControl (new), Kicker (new) | ✅ |
| R2 | QueryDebugger — two-column sticky workbench; backend chip-checkboxes; top-k slider; native query preview in input column; N-backend debug grid; N-way diff table; compare mode supports 2–4 backends; pairwise Spearman kept for 2-backend case; redesigned HitCard rows with rank color + 2px left border highlight; verdict banner upgrade; conic-gradient truth tiles; color-coded per-doc rank badges | ✅ |
| R3 | Index Health — status grid (auto-fill, min 360px), recommendation blocks | ✅ |
| R4 | Eval Runner — live telemetry dashboard, streaming sparkline | ✅ |
| R5 | Vector Explorer — glass overlays, dramatic mode (Three.js bloom) | ✅ |
| R6 | Empty states + copy pass | ✅ |

### Adapter Completions (Pre-v1)

| Adapter | Status |
|---------|--------|
| Milvus (`vlens/adapters/milvus.py`) | ✅ Full implementation — pymilvus 2.4 MilvusClient, HNSW/IVF health checks, Vector Lens filter → expr string, async via executor |
| Pinecone (`vlens/adapters/pinecone.py`) | ✅ Full implementation — pinecone SDK v3+, serverless/pod specs, Vector Lens filter → metadata filter, fullness/readiness health checks |

### Pre-Packaging Verification

Before Phase 7 packaging, run a stabilization pass to prove the repo matches the
README/progress claims and that the built artifact will work from a clean install.

| Step | Command / Check | Status |
|------|-----------------|--------|
| V1 | `make check` | ✅ |
| V2 | `make test-unit` | ✅ |
| V3 | `cd ui && npm run type-check` | ✅ |
| V4 | `cd ui && npm run build` | ✅ |
| V5 | `make build-ui` | ✅ |
| V6 | `make build` | ✅ |
| V7 | Install built wheel in a clean venv and run `vlens --help` / `vlens serve --help` | ✅ |
| V8 | Verify `vlens serve` serves bundled React assets from `vlens/server/static/` | ✅ |
| V9 | Run a Qdrant live smoke test after wheel install | ✅ all 4 backends returned live data |
| V10 | Remove root-level `ci.yml` / `integration.yml` drafts | ✅ deleted |
| V11 | Drop placeholder lint step from CI `ui` job — rely on type-check + build | ✅ |

### Phase 7 - Packaging

| Step | Task | Status |
|------|------|--------|
| P1 | Confirm release metadata: repository URLs and non-empty MIT license | ✅ |
| P2 | Document local packaging flow in README | ✅ |
| P3 | Clean build pipeline: `make clean` → `make build` | ✅ |
| P4 | Install built wheel in a fresh Python 3.11 venv and verify `vlens --help` / `vlens serve --help` | ✅ |
| P5 | Verify bundled React assets are present inside the wheel | ✅ |
| P6 | Add PyPI publish GitHub Action on `v*` tags | ✅ |
| P7 | Add final release docs (`CHANGELOG.md`, release checklist) | ✅ |


## UI
# Vector Lens UI Plan

## Stack

| Concern | Choice | Status |
|---------|--------|--------|
| Framework | React 18 + TypeScript | ✅ installed |
| Build | Vite 5 | ✅ installed |
| Styling | Tailwind CSS v3 | ✅ installed + configured |
| Routing | React Router v6 (react-router-dom v7) | ✅ installed |
| State | Zustand | ✅ installed |
| Charts | Recharts | ✅ installed |
| 3D | @react-three/fiber v8 + @react-three/drei v9 + Three.js | ✅ installed |
| Post-processing | @react-three/postprocessing | ✅ installed |
| Icons | lucide-react | ✅ installed |
| Fonts | geist (npm, self-hosted variable woff2) | ✅ installed |
| WebSocket | Native browser WebSocket | no dep needed |

**No component library** — custom components only. Keeps the design coherent and bundle small.

---

## Design Tokens

### Colors

Token names are unchanged so all components continue to work without edits. Only the hex values were updated to the ink scale.

```ts
colors: {
  bg: {
    base:    '#0B0D12',              // app background (near-black)
    surface: '#11141B',              // cards, panels, sidebar
    raised:  '#161A22',              // inputs, hover states
    border:  '#1F2330',              // dividers, borders
  },
  accent: {
    DEFAULT: '#8B7DFF',              // violet — primary CTA, active states
    hover:   '#9D90FF',
    muted:   'rgba(139,125,255,0.14)', // transparent tint for hover/focus
  },
  cy: {
    DEFAULT: '#5DE3FF',              // cyan — second accent, code text
    soft:    'rgba(93,227,255,0.12)',
  },
  tx: {
    primary:   '#ECEDEF',            // warm off-white (not pure white)
    secondary: '#A8AEBB',
    muted:     '#6E7689',
    code:      '#5DE3FF',            // cyan — IDs, vectors, SQL (= cy.DEFAULT)
  },
  sev: {
    error:   '#F47272',
    warning: '#F2B45A',
    healthy: '#5BD6A8',
    info:    '#7AB8FF',
  },
}
```

CSS custom properties (`:root`):
```css
--grad:     linear-gradient(135deg, #8B7DFF 0%, #5DE3FF 100%);
--vio-soft: rgba(139, 125, 255, 0.14);
--cy-soft:  rgba(93, 227, 255, 0.12);
```

Used directly in components where Tailwind utility classes can't express the value (gradient fills, conic rings, glow shadows).

### Typography

```ts
fontFamily: {
  sans:  ['Geist', 'Inter', 'system-ui', 'sans-serif'],
  mono:  ['Geist Mono', 'JetBrains Mono', 'monospace'],
  serif: ['Instrument Serif', 'Georgia', 'serif'],   // wordmark only
}
fontSize: {
  xs:   ['11px', { lineHeight: '16px', letterSpacing: '0.04em' }],
  sm:   ['12px', { lineHeight: '18px' }],
  base: ['13px', { lineHeight: '20px' }],
  lg:   ['16px', { lineHeight: '24px' }],
  xl:   ['22px', { lineHeight: '28px' }],
}
```

- Geist and Geist Mono are self-hosted variable woff2 files from the `geist` npm package, served from `public/fonts/`. No Google Fonts dependency for body text.
- Instrument Serif loaded via Google Fonts (`@import` in `index.css`) — used only for the wordmark.
- Body size tightened to 13px (was 14px) — denser feels more devtool-appropriate.

### Spacing & Shape

- Base unit: `4px` (Tailwind default)
- Card border radius: `rounded-lg` (8px)
- Input border radius: `rounded-md` (6px)
- Button border radius: `rounded-md` (6px)
- Panel gap: `16px`
- Sidebar width: `220px` (collapsed: `52px`)
- Box shadow: `shadow-lg` with `bg-border` color, no white glow

---

## Layout

```
┌─────────────────────────────────────────────────────────┐
│  TopBar  [Vector Lens logo]  [backend selector]  [status dot]  │
├──────────┬──────────────────────────────────────────────┤
│          │                                              │
│ Sidebar  │           Panel Content Area                 │
│          │                                              │
│ • Debug  │  (routed per panel, fills remaining height)  │
│ • Health │                                              │
│ • Eval   │                                              │
│ • Explore│                                              │
│          │                                              │
└──────────┴──────────────────────────────────────────────┘
```

- TopBar: fixed, 48px tall
- Sidebar: fixed left, 220px, scrollable nav
- Content: `margin-left: 220px`, `margin-top: 48px`, fills viewport

### Routes

```
/               → redirect to /debug
/debug          → QueryDebugger
/health         → IndexHealth
/eval           → EvalRunner
/explore        → VectorExplorer
```

---

## Global State (Zustand)

Extend the existing store:

```ts
type VlensState = {
  // Backend/collection selection
  backendName: string
  collectionName: string
  setBackendName: (name: string) => void
  setCollectionName: (name: string) => void

  // Available backends loaded from /api/config on mount
  backends: BackendStatus[]
  collections: CollectionInfo[]
  setBackends: (backends: BackendStatus[]) => void
  setCollections: (collections: CollectionInfo[]) => void

  // Explorer jump seed — set by QueryDebugger, consumed by VectorExplorer on mount
  explorerSeedIds: string[]
  explorerSeedBackend: string
  setExplorerSeed: (ids: string[], backend: string) => void
  clearExplorerSeed: () => void
}
```

Backends and collections are fetched once on app mount and stored globally so every panel can read them via the sidebar selector. The explorer seed fields are written by QueryDebugger and cleared by VectorExplorer on arrival.

---

## API Client (`src/api/client.ts`)

Already stubbed. Implement typed functions for every backend endpoint:

```ts
getConfig()                          → ConfigResponse
getCollections()                     → CollectionInfo[]
getHealth(backend, collection)       → HealthReport
debugQuery(req)                      → DebugQueryResponse
compareQuery(req)                    → CompareQueryResponse
diagnoseQuery(req)                   → DiagnoseResponse
startEval(req)                       → { job_id, total_queries }
connectEvalWS(job_id, onProgress, onComplete, onError)  → () => void (close fn)
connectProjectionWS(params, onBatch, onComplete, onError) → () => void (close fn)
```

All functions use `fetch` with `Content-Type: application/json`. WS helpers wrap native `WebSocket` and return a teardown function.

---

## Shared Components

```
src/components/
  layout/
    TopBar.tsx          — logo + connection status dot (backend/collection selection is panel-local)
    Sidebar.tsx         — nav links with icons, active highlight in accent color
  ui/
    Card.tsx            — bg-surface border rounded-lg, inset top-edge highlight
    Badge.tsx           — colored dot + mono text; variants: error/warning/info/healthy/degraded/unhealthy/vio/cy/default
    Button.tsx          — primary (gradient + glow shadow + inset highlight + kbd hint slot) + ghost
    Input.tsx           — kicker label (mono uppercase), vio focus ring; exports Input, Textarea, Select
    Spinner.tsx         — animated accent ring
    EmptyState.tsx      — icon tile with radial glow + readable sub-text
    CodeBlock.tsx       — bg-base (deeper), cyan text, 11.5px mono, copy button
    ScoreBar.tsx        — 4px bar, --grad fill, scaleX mount animation
    SegmentedControl.tsx — tab/mode switcher; active segment has inset shadow
    Kicker.tsx          — mono uppercase 11px tracking label for section headers
  data/
    HitCard.tsx         — compact row: rank (color-coded) · id + payload preview · score + ScoreBar;
                          2px left border for common (green) / unique (violet) highlight
    FindingCard.tsx     — severity icon + badge + code + message + recommendation
```

---

## Panels

### 1. QueryDebugger (`/debug`)

**Purpose:** Run a vector query against 1–4 backends, inspect hits side by side, compare or diagnose retrieval.

**Layout:**
```
┌─ Input column (380px, sticky) ──┬─ Results column (flex-1, scrolls) ──┐
│  [title]  [Debug|Compare|Diagnose]  │                                       │
│                                  │  Debug:   stats strip + N-col hit grid   │
│  VECTOR                          │  Compare: similarity tiles (pairwise) or │
│  [textarea]                      │           stats strip (N-way) + diff     │
│                                  │           table + N hit columns           │
│  BACKENDS                        │  Diagnose: verdict banner + truth tiles  │
│  [chip] [chip] [chip]            │           + per-doc cards                │
│                                  │                                           │
│  COLLECTION                      │                                           │
│  [select]                        │                                           │
│                                  │                                           │
│  TOP-K          [slider]  [10]   │                                           │
│                                  │                                           │
│  FILTERS (JSON, optional)        │                                           │
│  [textarea]                      │                                           │
│                                  │                                           │
│  [Run ↵]                         │                                           │
│                                  │                                           │
│  NATIVE QUERY (after first run)  │                                           │
│  [CodeBlock]                     │                                           │
└──────────────────────────────────┴───────────────────────────────────────────┘
```

**State (local):**
- `vectorText: string` — raw JSON text from textarea
- `topK: number` — driven by slider (1–100)
- `filtersText: string` — raw JSON
- `selectedBackends: string[]`
- `collectionName: string` — panel-local (not from global store)
- `mode: 'debug' | 'compare' | 'diagnose'`
- `expectedIds: string` — comma-separated, diagnose mode only
- `result: DebugQueryResult | BackendComparison | DiagnosisResult | null`
- `loading: boolean`
- `error: string | null`

**Key UX details:**
- Two-column sticky layout — input always visible while results scroll
- Mode switcher is a `SegmentedControl`; compare enabled when ≥ 2 backends selected
- Backend selectors are chip-buttons with active violet tint + inline type tag
- Top-K uses a range slider with live mono value display
- Field labels use `Kicker` component (mono uppercase)
- Native query preview (`CodeBlock`) pinned to bottom of input column, appears after first run
- **Debug mode**: stats strip (latency + hit count per backend); grid adapts 1→2→3→4 columns; `HitCard` rows with color-coded rank, payload preview, score + ScoreBar
- **Compare mode (2 backends)**: calls `compareQuery`; Jaccard, rank ρ, score ρ, common-hits tiles; N-way diff table (best rank = green, worst = amber, spread column); side-by-side hit lists
- **Compare mode (3–4 backends)**: calls `debugQuery`; stats strip instead of pairwise metrics; same N-way diff table generalised to N columns
- **HitCard highlight**: 2px left border — `border-sev-healthy` for common hits, `border-accent` for unique-to-this-backend
- **Diagnose mode**: amber gradient verdict banner with icon tile; three truth tiles (Recall@k / MRR / Hits) each with a conic-gradient donut ring; per-doc rank badges color-coded (green ≤3, amber ≤8, red otherwise)
- **"View in Explorer" button**: appears on debug and diagnose results; seeds `explorerSeedIds` in store and navigates to `/explore`

---

### 2. IndexHealth (`/health`)

**Purpose:** Show health status for each backend/collection with actionable findings.

**Layout:**
```
┌─ Backend cards (one per backend) ─────────────────────┐
│  [●] local-qdrant   bench_vectors   healthy   [Check]  │
│      latency: 4ms                                       │
│                                                         │
│  [●] local-pgvector bench_vectors   degraded  [Check]  │
│      latency: 8ms                                       │
│      ⚠ no_vector_index — Create an HNSW index...       │
└────────────────────────────────────────────────────────┘
```

**State (local):**
- `reports: Record<string, HealthReport>` — keyed by backend name
- `loading: Record<string, boolean>`

**Key UX details:**
- Status dot: green (healthy) / amber (degraded) / red (unhealthy)
- Findings rendered as `FindingCard` components below each backend card
- "Check" button re-fetches health for that backend only
- "Check All" button in panel header re-fetches all in parallel
- Stats sub-section (collapsible): vector_count, dimension, disk_bytes, index_type

---

### 3. EvalRunner (`/eval`)

**Layout:**
```
┌─ Config ───────────────────────────────────────────────┐
│  dataset path  [____________________]                   │
│  backend       [dropdown]  k [___]                      │
│                            [Run Eval]                   │
└────────────────────────────────────────────────────────┘
┌─ Live Progress ────────────────────────────────────────┐
│  ndcg@k: 0.53  mrr@k: 1.0  recall@k: 0.40             │
│  p50: 18ms  p95: 34ms  p99: 51ms                       │
│  [===========================-------]  35/50 queries    │
│  [Recharts line chart — metrics over queries]           │
└────────────────────────────────────────────────────────┘
┌─ Results (after complete) ─────────────────────────────┐
│  final metrics table  +  [Export JSON]                  │
└────────────────────────────────────────────────────────┘
```

**State (local):**
- `datasetPath: string`
- `backend: string`
- `k: number`
- `jobId: string | null`
- `progress: EvalProgress[]` — accumulates WS events
- `status: 'idle' | 'running' | 'complete' | 'error'`

**Key UX details:**
- WS connection opened after `POST /api/eval/run` returns `job_id`
- Recharts `LineChart` streams metric values per query index
- Progress bar uses `processed / total_queries`
- Export button serialises final `EvalProgress[]` to JSON and triggers download
- WS closed automatically on complete or error

---

### 4. VectorExplorer (`/explore`)

**Layout:**
```
┌─ Controls ─────────────────────────────────────────────┐
│  IDs (comma-sep) [_______]  algo [UMAP|t-SNE]          │
│  n_neighbors [10]  min_dist [0.1]  color-by [field]    │
│  [Project]  [Add More IDs]                              │
└────────────────────────────────────────────────────────┘
┌─ 3D Canvas (fills remaining height) ──────────────────┐
│                                                         │
│   Bloom/glow post-processing (EffectComposer)           │
│   Points colored by payload field (palette per group)   │
│   Auto-rotate when idle, stops on user drag             │
│   Click to select → side detail panel                   │
│   Hover → K nearest-neighbour lines in projected space  │
│   HUD overlay: point count, algorithm, elapsed time     │
│                                                         │
│  ┌─ Selected point drawer (right side, slide-in) ─────┐ │
│  │  ID (mono)  payload fields  [Deselect]             │ │
│  └────────────────────────────────────────────────────┘ │
└─ Color legend (bottom-left)  ─ progress bar ───────────┘
```

**State (local):**
- `idsText: string`
- `params: ProjectionParams`
- `points: ProjectionPoint[]` — accumulated from WS batches
- `status: 'idle' | 'running' | 'complete' | 'error'`
- `hoveredId: string | null`
- `selectedId: string | null` — clicked/locked point
- `colorByField: string` — payload field used for group coloring
- `groupColorMap: Record<string, string>` — derived palette per unique field value

**Key UX details:**
- Geometry: fully imperative `THREE.Points` via `<primitive>`, coordinates normalised to `[-2, 2]` cube; camera auto-fit to bounding sphere on first render
- OrbitControls for pan/rotate/zoom; auto-rotate (`autoRotate`) when idle, paused on pointer-down
- **Bloom**: `@react-three/postprocessing` `EffectComposer` + `Bloom` pass — points glow with luminanceThreshold tuned to accent colors
- **Payload coloring**: derive unique values of `colorByField` from loaded points, assign a color from a fixed palette (indigo, emerald, amber, sky, rose, violet…); fallback to accent indigo if field absent
- **Color legend**: bottom-left overlay listing group → color swatches
- **Hover**: raycaster picks nearest point, shows tooltip (id + 3 payload fields); draws `THREE.LineSegments` to K=5 nearest neighbours in projected space
- **Click to select**: locks point, slides in right-side detail panel with full payload; selected point rendered larger + white ring
- **HUD**: top-right corner overlay — point count, algorithm name, projection elapsed time
- **"Add more IDs"** button triggers incremental projection via `base_job_id`
- **2D/3D toggle**: `n_components` wired through to backend; 2D disables orbit rotate and auto-rotate
- **HDBSCAN clustering**: `POST /api/projection/{job_id}/cluster`; color-by-cluster mode with noise points in gray
- **Explorer jump (from QueryDebugger)**: if `explorerSeedIds` is set in store on mount, `idsText` and `backendName` are pre-populated and projection fires automatically; seed is cleared after consumption

**New dependency:** `@react-three/postprocessing` (wraps `postprocessing` library, compatible with fiber v8)

---

## Implementation Progress

| Step | Task | Status |
|------|------|--------|
| 1 | Install deps (`tailwindcss`, `react-router-dom`, `lucide-react`, `@react-three/drei`) | ✅ done |
| 2 | Tailwind config + design tokens + `index.css` + font import | ✅ done |
| 3 | Layout — TopBar + Sidebar + router shell, store wired to backend/collection selector | ✅ done |
| 4 | API client — typed functions + WS helpers in `client.ts`, `types.ts` | ✅ done |
| 5 | Shared components — Card, Badge, Button, Input, CodeBlock, HitCard, FindingCard, ScoreBar | ✅ done |
| 6 | IndexHealth panel | ✅ done |
| 7 | QueryDebugger panel (debug + compare + diagnose modes) | ✅ done |
| 8 | EvalRunner panel (WS streaming + Recharts chart) | ✅ done |
| 9 | VectorExplorer panel (Three.js point cloud + WS streaming) | ✅ done |
| 10 | VectorExplorer enhancements — bloom, payload coloring, click-select, neighbour lines, auto-rotate, HUD, color legend | ✅ done |
| 11 | VectorExplorer — 2D/3D toggle, t-SNE perplexity clamp | ✅ done |
| 12 | VectorExplorer — HDBSCAN clustering, color-by-cluster mode | ✅ done |
| 13 | EvalRunner — multi-source input: CSV, JSON/JSONL, Collection sample | ✅ done |
| 14 | QueryDebugger — result diff table (compare mode) | ✅ done |
| 15 | QueryDebugger — verdict banner (diagnose mode) | ✅ done |
| 16 | QueryDebugger → VectorExplorer jump via Zustand seed + auto-project | ✅ done |
| 17 | QueryDebugger — ground truth metric tiles (Recall@k, MRR, Hits) in diagnose mode | ✅ done |
| 18 | UI redesign R0 — ink palette, Geist fonts, CSS vars, ::selection, focus ring | ✅ done |
| 19 | UI redesign R1 — full component library upgrade (Button, Badge, ScoreBar, CodeBlock, Card, Input, EmptyState, Spinner, SegmentedControl, Kicker) | ✅ done |
| 20 | UI redesign R2 — QueryDebugger two-column workbench, N-backend compare, HitCard row redesign | ✅ done |
| 21 | UI redesign R3 — Index Health grid | ⬜ |
| 22 | UI redesign R4 — Eval Runner live dashboard + sparkline | ⬜ |
| 23 | UI redesign R5 — Vector Explorer glass overlays + Three.js dramatic mode | ⬜ |
| 24 | UI redesign R6 — empty states + copy pass | ⬜ |

### Notes
- Pinned `@react-three/drei@^9` (not v10) — fiber v8 requires React 18; drei v10 requires fiber v9 + React 19
- Tailwind color keys: `bg-*`, `accent-*`, `tx-*`, `sev-*`, `cy-*` — token names unchanged from original; only values updated
- Geist + Geist Mono: variable woff2 files copied from `geist` npm package to `public/fonts/`, loaded via `@font-face` in `index.css`; preloaded in `index.html`
- Instrument Serif: loaded via Google Fonts for wordmark use only
- TopBar: logo + connection status dot only; backend/collection selection is panel-local in each panel
- Global store (`store/index.ts`): `backendName`/`collectionName`/`setBackendName`/`setCollectionName` removed; each panel manages its own selection with local `useState`
- `SegmentedControl` is generic over `T extends string` — works for any set of string options
- `Kicker` renders `font-mono text-xs uppercase tracking-[0.08em] text-tx-muted` — use for all section headers
- Compare mode: 2 backends → `compareQuery` (Spearman ρ available); 3–4 backends → `debugQuery` (no Spearman, but N-way diff table still works via `HitAlignment.ranks: Record<string,number>`)
- VectorExplorer geometry: fully imperative `primitive` approach with coordinate normalisation; declarative `bufferAttribute args` does not update in r3f v8

---

## File Structure (target)

```
ui/src/
  main.tsx
  App.tsx                    — router setup
  api/
    client.ts                — all API + WS helpers
    types.ts                 — TypeScript mirrors of backend Pydantic models
  store/
    index.ts                 — extended Zustand store
  components/
    layout/
      TopBar.tsx
      Sidebar.tsx
    ui/
      Card.tsx  Badge.tsx  Button.tsx  Input.tsx
      Spinner.tsx  EmptyState.tsx  CodeBlock.tsx  ScoreBar.tsx
    data/
      HitCard.tsx  FindingCard.tsx
  panels/
    QueryDebugger.tsx
    IndexHealth.tsx
    EvalRunner.tsx
    VectorExplorer.tsx
```
