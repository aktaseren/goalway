# Goalway

[![CI](https://github.com/aktaseren/goalway/actions/workflows/ci.yml/badge.svg)](https://github.com/aktaseren/goalway/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-368%20passing-brightgreen)](#tests)
[![OpenShift](https://img.shields.io/badge/OpenShift-4.x-red)](https://www.redhat.com/en/technologies/cloud-computing/openshift)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**An enterprise AI gateway — demonstrated on football news.**

Goalway is a production-shaped AI platform: multi-model routing with three
free CPU-run LLMs (TinyLlama, Granite, Llama 3.2 via Ollama), hybrid RAG
with citations and claim-level hallucination checking, long-term agent
memory with offline consolidation ("dreaming"), an MCP server, tool calling,
multi-agent orchestration, OIDC auth with per-key quotas, Redis caching,
OpenTelemetry tracing — deployable to OpenShift with one command, or to any
machine with Docker.

The demo theme is football news: real match reports, transfers and awards
are ingested through the RAG pipeline, searched with highlighted citations,
and fact-checked claim by claim — a concrete domain on which every layer of
the architecture is visible.

**⚡ Try it now:** `docker compose up --build` → open **http://localhost:8080/ui**
*(first start downloads ~4 GB of model weights into a volume — cached after that)*

**📡 Live news:** click **Fetch live news** in the UI (or `POST /v1/news/refresh`, or MCP `tools/call news_fetch`) to pull today's headlines from trusted sources — BBC Sport, Sky Sports, CNN Sport, TRT Spor, and UEFA.com's Champions League / Europa League news (delivered via Google News RSS; UEFA's site blocks automated clients and no longer publishes RSS) — into the knowledge base. Items are source-tagged and dated, repeated fetches never duplicate, and the recency horizon reflects real publication dates. Sources are configurable via `NEWS_SOURCES`; `NEWS_REFRESH_MINUTES` schedules automatic refresh.

```mermaid
flowchart LR
    C[Clients<br/>API key / OIDC] --> GW[FastAPI Gateway<br/>auth · RBAC · quotas<br/>rate limits · Redis cache]
    GW --> B1[rag<br/>built-in, cited]
    GW --> B2[echo / granite / vLLM<br/>Ollama · plugins]
    N[BBC · Sky · CNN · TRT<br/>RSS feeds] -->|news_fetch<br/>+ scheduler| RAG[RAG pipeline<br/>chunk → embed → hybrid retrieve<br/>→ rerank → citations]
    RAG --> G[Groundedness<br/>+ LLM-as-judge]
    GW --> T[Tool registry<br/>K8s · GitHub · ArgoCD · news]
    T --> MCP[MCP server /mcp]
    GW --> A[Agent orchestration<br/>planner → researcher<br/>→ executor → reviewer]
    A -.-> T
    A -.-> RAG
```

## Demo

### Interactive console (built-in UI)

Goalway serves a self-contained demo console at **`/ui`** — one static
page, no build tooling, talking to the gateway's own APIs:

| Tab | What it shows |
|---|---|
| 💬 Chat | Three-panel dashboard — **live headlines (left) · assistant (middle) · this week's fixtures in London time (right)**. Ask *"Tell me who is last champion in champions league?"* (cited answer + freshness disclosure), *"tell me top 5 todays sport news"*, *"who do I support?"* (answered from memory), or *"how is Manchester United this season?"* (live table stats), or *"I support galatasaray, any news?"* (topic-aware decline). Assistant-style UI: avatars, typing dots, citation chips, technical badges behind ⓘ |
| 📚 RAG | **One-click seed of 18 real football articles** or **live fetch from BBC Sport / Sky Sports / CNN Sport / TRT Spor / UEFA.com**, then hybrid search with **highlighted citation spans**, rerank scores, recency horizon + "no info found for \<year\>" warnings, 👍/👎 feedback |
| 🧠 Memory | Long-term agent memory in four layers — transcripts → notes → topic index → injected digest — with a **Dream now** consolidation pass (dedupe, supersede, prune); remember/recall/forget from chat, scoped per API key |
| 🛡️ Groundedness | Claim-by-claim fact checking with a **freshness verdict**: true claims green, *true-but-outdated* yellow, fabricated claims ("Barcelona won the final 7-0 on the moon") red — and "who won the **last** final" answered with 2024 gets flagged **wrong answer (out of date)** with the expected 2025 answer shown |
| 🔌 MCP | Initialize → list tools → call tools (JSON-RPC 2.0), e.g. `news_fetch` |
| ⚙️ Admin | API keys, per-key quota meters, model health, hot reload |

```bash
docker compose up --build       # gateway + rag + echo backend + redis
open http://localhost:8080/ui   # demo console → click "Load sample football news"
```

<details>
<summary><b>Try the demo without a UI</b> (curl)</summary>

```bash
# seed the football knowledge base (18 articles)
python3 examples/seed_football.py http://localhost:8080

# chat — answered from the knowledge base, with citations
curl -s localhost:8080/v1/chat/completions \
  -H "X-API-Key: redhat-demo-key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "who is the last champions league winner"}]}'

# RAG search with citations + reranking
curl -s localhost:8080/v1/rag/search -H "X-API-Key: redhat-demo-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "who won the champions league final", "include_stats": true}'

# chat — enumeration: today's headlines as numbered, cited items
curl -s localhost:8080/v1/chat/completions \
  -H "X-API-Key: redhat-demo-key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "tell me top 5 todays sport news"}]}'

# source-aware: Turkish headlines filter by feed, not by text
curl -s localhost:8080/v1/chat/completions \
  -H "X-API-Key: redhat-demo-key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "tell me top 3 turkish football news"}]}'

# live news refresh (same as the MCP news_fetch tool)
curl -s -X POST localhost:8080/v1/news/refresh -H "X-API-Key: redhat-demo-key"

# hallucination detection — the moon-match claim gets flagged
curl -s localhost:8080/v1/rag/groundedness -H "X-API-Key: redhat-demo-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "who won the champions league finals", "answer": "Manchester City beat Inter Milan 1-0 in 2023. Real Madrid beat Dortmund 2-0 in 2024. Barcelona won the 2024 final 7-0 against Bayern Munich, a match played on the moon."}'

# long-term memory: remember, recall, consolidate
curl -s localhost:8080/v1/chat/completions \
  -H "X-API-Key: redhat-demo-key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "remember that I support Galatasaray"}]}'
curl -s localhost:8080/v1/chat/completions \
  -H "X-API-Key: redhat-demo-key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "who do I support?"}]}'
curl -s -X POST localhost:8080/v1/memory/dream -H "X-API-Key: redhat-demo-key"

# MCP: list the gateway tools
curl -s localhost:8080/mcp -H "X-API-Key: redhat-demo-key" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}'
```

Or run the scripted end-to-end demo: `examples/demo.sh`.
</details>

## What's inside

| Area | Capability |
|---|---|
| **Gateway** | OpenAI-compatible chat + streaming, intelligent routing (`model=auto`), health-aware failover, circuit breaker, retries, load balancing, provider plugins (vLLM, Ollama, any OpenAI-compatible server) |
| **Live news** | RSS ingestion from trusted sources (BBC Sport, Sky Sports, CNN Sport, TRT Spor, UEFA Champions League & Europa League — configurable via `NEWS_SOURCES`), source-tagged and dated documents, immutable-item dedup, on-demand fetch (REST + MCP tool + chat tool calling) and optional scheduled refresh, auto-fetch before declining on news questions |
| **RAG** | Document ingest with sentence-aware chunking, pluggable embeddings (Ollama, HuggingFace, TEI, OpenAI-compatible), hybrid retrieval (BM25 + vector + RRF), second-stage reranking (lexical + cross-encoder), citations with exact source spans, metadata filtering, **source-aware retrieval** ("turkish news" filters by feed across the language boundary) |
| **Answer quality** | Built-in extractive QA with citations and freshness disclosure, **question-shape awareness** (single-answer quotes / list questions answer with whole documents / enumerations return N numbered items), relevance gating with honest topic-aware declines, claim-level groundedness/hallucination detection (IDF-weighted), LLM-as-judge with deterministic fallback, evaluation harness (recall@k, precision@k, MRR, nDCG), user feedback loop |
| **Temporal honesty** | Recency-intent queries ("who won the last final") ordered newest-first, knowledge-horizon disclosure, explicit "No info found for \<year\>" warnings when the knowledge base is behind the present |
| **Agents & tools** | Tool registry with JSON-schema validation and RBAC gating — one registry serves OpenAI-style tool calling **and** the MCP server (`POST /mcp`, JSON-RPC 2.0); Kubernetes/OpenShift, GitHub, ArgoCD and news tools; planner→researcher→executor→reviewer orchestration with per-role metrics |
| **Long-term memory** | Agent memory distinct from the knowledge base: notes learned from sessions with provenance (`source_conversation`), explicit *remember*/*forget* instructions, preference extraction, dedupe + contradiction supersession, note budget pruning, topic index, and a budgeted injected digest — maintained by on-demand or scheduled **dreaming** over transcripts, per the Anthropic memory-hierarchy model |
| **Fixtures** | This week's matches across eight leagues (Premier League, Champions League, Europa League, La Liga, Serie A, Bundesliga, Ligue 1, Süper Lig) from the key-free ESPN scoreboard API — grouped by **Europe/London** date as Today / Tomorrow / weekday, with LIVE state and final scores, cached 30 minutes |
| **Team statistics** | Premier League table and per-team stats from ESPN's key-free standings API — *"how is Manchester United this season?"* answers with position, points, W/D/L, goals, goal difference, neighbours and the leader, stamped **as of <date>**; a 30-minute live cache, never embedded (standings change every matchday) |
| **Enterprise** | API keys with roles + per-key quotas (hot-reloadable), OIDC/Keycloak JWT auth via JWKS, RBAC, rate limiting, Redis-backed response cache that degrades gracefully on outage, conversation memory (Redis/PostgreSQL) |
| **Operations** | Prometheus metrics, OpenTelemetry tracing, Grafana dashboards, health/readiness probes, HPA, Helm chart, Tekton pipeline, one-command OpenShift deploy |

## Models

Three free, CPU-friendly language models ship with the demo, served by one
[Ollama](https://ollama.com) instance — no GPU needed:

| Registry name | Model | Params | License | Used by `model=auto` for |
|---|---|---|---|---|
| `tinyllama` | TinyLlama 1.1B Chat | 1.1B | Apache-2.0 | general chat (fallback) |
| `granite` | IBM Granite 3.1 Dense | 2B | Apache-2.0 | technical / domain questions |
| `llama32` | Meta Llama 3.2 Instruct | 1B | Llama 3.2 license | selectable in the UI |

Plus two backend-free models: **`rag`** (extractive, cited answers — no weights)
and **`echo`** (deterministic test backend for CI and smoke tests).

Weights download on first start (~4 GB) into a Docker volume / 15Gi PVC and
are cached afterwards. `model_id` in `config/models.json` maps registry names
to backend model names (`granite` → `granite3.1-dense:2b`), so pointing an
entry at vLLM or OpenShift AI model serving is a config change, not code.

### Hosted free providers (opt-in)

The registry also ships entries for free hosted inference — inert until you
supply a (free) API key, at which point they light up in the Admin tab:

| Registry name | Provider | Env var | Notes |
|---|---|---|---|
| `groq-llama` | Groq (Llama 3.1 8B) | `GROQ_API_KEY` | very fast LPU inference |
| `hf-llama` | Hugging Face Inference Providers | `HF_TOKEN` | OpenAI-compatible router |
| `openrouter-free` | OpenRouter `:free` models | `OPENROUTER_API_KEY` | daily caps apply |

```bash
export GROQ_API_KEY=gsk_...        # get one free at console.groq.com
docker compose up -d
```

Per-model auth is declarative: entries declare `api_key_env` and may carry
`headers` with `${ENV}` expansion (e.g. `{"Authorization": "Bearer ${GROQ_API_KEY}"}`).
A hosted model whose key is absent reports `configured: false` instead of
"unhealthy" — missing configuration is not a failure. The same header mechanism
authenticates private vLLM / OpenShift AI endpoints.

## Design notes

- **One tool registry, two protocols.** OpenAI tool calling and MCP are
  both views of the same registry — a new tool (like `news_fetch`) is
  instantly usable by chat clients, MCP clients and agents.
- **A cache is an optimization, never a dependency.** Redis outages degrade
  to cache misses (counted in `gateway_cache_errors_total`), never failed
  requests. Redis runs persistence-free: cached responses are disposable.
- **Rerankers must see a candidate pool.** Reranking an already-truncated
  top-k can only reorder; Goalway retrieves `top_k × multiplier` candidates
  and reranks down.
- **Distinctive terms decide groundedness.** Claim support is IDF-weighted:
  names and places dominate over common words, so "Barcelona won on the
  moon" scores 0.21 while true facts score 0.83+.
- **Questions have shapes.** A single-answer question wants quoted
  sentences; a list question ("names of all squad members") wants one whole
  document; an enumeration ("top 5 news") wants N numbered items. Treating
  them alike produces confident nonsense.
- **Answers disclose their horizon — and their gaps.** Extractive answers
  state the knowledge base's latest year, and for annual events a missing
  year is surfaced as "No info found for 2026" rather than silence. An
  answer that hides its cutoff is a hallucination with good manners.
- **Source questions cross language boundaries via metadata.** TRT's
  headlines are in Turkish and never contain the English word "turkish" —
  text-based retrieval cannot answer nationality questions across
  languages. Source references filter retrieval by feed metadata.
- **Memory knows the person, the knowledge base knows the world.** Notes are
  learned from conversations and scoped per user; news facts live in the KB.
  Mixing them ("who won the last final, and who do I support?") is the agent's
  job, not the store's.
- **Salience beats volume — and the injected layer stays small.** Notes are
  deduped and contradictions superseded (never two live 'favourite team'
  notes); the digest injected into answers is capped by a character budget,
  with overflow left below, searchable but not preloaded.
- **Live data stays live.** Standings and fixtures change constantly, so
  they are fetched live with a short cache and an explicit *as of* date —
  never embedded into the knowledge base, where they would be stale within
  hours. Memory is for what persists, the KB for news, live endpoints for
  the current table.
- **Honest no-answers.** Questions outside the knowledge base get a
  topic-aware decline that names what couldn't be found — after one live
  fetch attempt for news questions — instead of marginally-related quotes.

## Deploy to OpenShift

One command (needs `oc` logged in):

```bash
./deploy/deploy.sh                  # builds goalway + echo backend, deploys everything
./deploy/deploy.sh --with-keycloak  # also deploy a demo Keycloak for OIDC
./deploy/deploy.sh --skip-build     # reuse previously built images
```

Includes: BuildConfig builds, ConfigMaps (hot-reloadable model registry +
API keys), PVCs for the vector and model stores, Redis, the echo backend,
**Ollama with TinyLlama + Granite + Llama 3.2** (CPU, models pulled by a
bootstrap Job), HPA (1–5 replicas), Route, optional Keycloak and a Tekton
CI/CD pipeline (`cicd/`).

Or with Helm:

```bash
helm upgrade --install goalway deploy/helm/ -n goalway --create-namespace
```

### Configuration

Key environment variables (see `gateway/config.py` for the full list):

| Variable | Default | Purpose |
|---|---|---|
| `REDIS_URL` | *(empty)* | Shared response cache; empty → in-memory |
| `AUTH_PROVIDERS` | `api_key` | Comma-separated: `oidc,api_key` |
| `OIDC_ISSUER` / `OIDC_AUDIENCE` | *(empty)* | Keycloak realm URL / client audience |
| `API_KEYS_FILE` | `config/api_keys.json` | Key store (roles + quotas) |
| `QUOTA_ENABLED` / `DEFAULT_QUOTA_REQUESTS` | `true` / `1000` | Per-key daily quotas |
| `RAG_RERANKER` | `lexical` | `cross_encoder` needs `CROSS_ENCODER_URL` |
| `TOOLS_ENABLED` / `MCP_ENABLED` | `true` | Tool calling and MCP server |
| `NEWS_SOURCES` | BBC · Sky · CNN · TRT · UEFA (CL/EL) | JSON list of `{name, url}` RSS feeds |
| `NEWS_MAX_ITEMS` / `NEWS_REFRESH_MINUTES` | `10` / `0` | Items per fetch / scheduled refresh (0 = on demand) |
| `MATCH_LEAGUES` / `MATCH_CACHE_MINUTES` | 8 leagues / `30` | Fixtures panel sources and cache |
| `MEMORY_ENABLED` / `MEMORY_DB_PATH` | `true` / *(empty → in-memory)* | Long-term memory store |
| `MEMORY_DIGEST_CHARS` / `MEMORY_DREAM_MINUTES` | `1500` / `0` | Injected-layer budget / scheduled dreaming |
| `GROQ_API_KEY` / `HF_TOKEN` / `OPENROUTER_API_KEY` | *(empty)* | Enable the opt-in hosted free models |
| `KUBERNETES_API_URL`, `GITHUB_TOKEN`, `ARGOCD_URL/TOKEN` | *(empty)* | Enterprise tool credentials (mount from a Secret) |

## API surface

- `POST /v1/chat/completions` (+ `/stream`) — with `tools` for agentic tool calling
- `POST /v1/rag/ingest`, `POST /v1/rag/search` — citations + rerank + recency horizon
- `POST /v1/news/refresh`, `GET /v1/news/latest` — fetch live news / newest headlines from the sources
- `GET /v1/matches?days=7` — this week's fixtures grouped by London date
- `GET /v1/standings?team=...` — live league table / team statistics (ESPN, key-free)
- `POST /v1/rag/evaluate`, `POST /v1/rag/feedback`, `GET /v1/rag/feedback/stats`
- `POST /v1/rag/groundedness` — hallucination detection
- `POST /v1/agents/run` — multi-agent orchestration
- `/v1/memory` (+ `/digest`, `/index`, `/dream`) — long-term memory: list, remember, forget, consolidate
- `POST /mcp` — MCP server (initialize / tools/list / tools/call)
- `GET /admin/keys`, `GET /admin/quota`, `POST /admin/reload`
- `GET /health`, `GET /metrics`, `GET /docs` (OpenAPI), `GET /ui` (demo console)

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -q
```

368 tests, fully offline (all HTTP paths mocked, including RSS fixtures).
CI runs the suite on Python 3.12 + 3.13, builds both container images and
smoke-tests the composed stack live.

## Contributing

Contributions are welcome — and the codebase is built to be
approachable: one static UI file, a fully offline test suite (~25s),
and a `docker compose up` that runs everything. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup, the code layout, design
principles to preserve, and PR expectations. Good first issues are
labeled [`good first issue`](https://github.com/aktaseren/goalway/labels/good%20first%20issue).

## License

Apache-2.0

The UI background photograph ("Adidas soccer ball on a grass
pitch") is by Peter Glaser, via
[Unsplash](https://unsplash.com/photos/qWs_Wa1JrKM) /
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Adidas_soccer_ball_on_a_grass_pitch_(Unsplash).jpg),
dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
