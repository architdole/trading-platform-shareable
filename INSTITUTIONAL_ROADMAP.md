# Path to Institutional-Grade Architecture

## Where you are now (Path A done)

✅ **Single shared DB connection** via `data_layer.py` — cached with `@st.cache_resource`, thread-safe
✅ **Hot-reload mechanism** — dev-mode button to pick up code changes without process restart
✅ **Strategy plugins in git** — `strategies/*.py` and `configs/*.yaml` versioned
✅ **DuckDB persistence** — 9 tables, ~52K tickers
✅ **CLI runner + daily refresh** — scheduled jobs separate from UI
✅ **Strategy registry** with promotion lifecycle (research → paper → live)
✅ **Strategy + recipe-driven composition** (no-code rule builder + composed plugin)
✅ **Multi-timeframe indicators** with PIT-correct resampling
✅ **Backtest + paper trading + journal + market analysis** in modular UI
✅ **PIT-aware data loader** (first_listed / delisted respected)
✅ **Universe provider** with Wikipedia + stockanalysis.com fallbacks
✅ **CLI sweep / goal seek / Monte Carlo**

## What's missing for true institutional-grade (Path B)

### 1. Replace DuckDB with PostgreSQL/TimescaleDB (1-2 days)

**Why:** DuckDB is a single-file embedded DB — only one writer per file, and the file can't be safely shared across services. Postgres handles concurrent reads + writes across any number of processes (Streamlit, daily_refresh, paper tick loops, live trader, all at once).

**How:**
- Install Postgres + TimescaleDB extension (`brew install postgresql@16` + create `timescaledb` extension)
- Migrate schema: `pg_dump` from DuckDB-export → import to Postgres
- Replace `duckdb.connect(...)` in `data_layer.py` with `psycopg.connect(...)`
- All callers stay the same (they go through `data_layer.query()` / `execute()`)
- Add a connection pool (PgBouncer in front, or `psycopg_pool` in process)

### 2. Decouple compute from UI (1 day)

**Why:** Streamlit reruns the whole script on every interaction. Heavy work (backtests, screener over 50K tickers) blocks the UI.

**How:**
- Add a FastAPI app (`api/server.py`) that exposes:
  - `POST /backtest` — accepts a config_id, returns a run_id
  - `GET /backtest/{run_id}` — poll for status / results
  - `POST /paper/tick` — runs one paper tick
  - `POST /data/fetch` — queues a fetch job
- Use Celery or RQ for background workers
- Streamlit becomes a thin frontend that calls the API
- Same UI, but compute is offloaded → page reloads stay snappy

### 3. Structured logging + observability (½ day)

**Why:** Right now errors get swallowed in stdout / streamlit warnings.

**How:**
- Add `loguru` (10 lines of config) — every module logs to JSON
- Pipe to file + stdout + optionally Sentry
- Add a `/healthz` endpoint that returns DB stats + last job status
- Add Prometheus metrics if you want Grafana later

### 4. Config + secrets (½ day)

- `pydantic-settings` for env-based config (one `Settings` class, read once)
- API keys in `.env` (gitignored) or `~/.config/hf/secrets.json`
- Per-environment configs: `dev.env`, `prod.env`
- No more `st.session_state["eodhd_key"]` mixed with DB-persisted settings

### 5. Containerization (½ day)

- `Dockerfile.streamlit` (UI)
- `Dockerfile.api` (FastAPI)
- `Dockerfile.worker` (Celery/RQ)
- `Dockerfile.refresh` (daily refresh)
- `docker-compose.yml` orchestrates them all with Postgres
- One `docker compose up -d` brings the whole system up

### 6. Auth + audit (1 day)

- OIDC SSO (Auth0 / Authentik for self-hosted)
- Per-route auth in FastAPI
- Audit log table: who ran what backtest when, who promoted what strategy
- Read-only viewer role vs admin role

## Path C (out of scope for this iteration)

- Migrate frontend from Streamlit → React/Next.js (full SPA control, real-time WebSocket P&L)
- Production OMS via FIX gateway (vendor: Trayport, Calypso, or interactive-brokers via the `ib_insync` library)
- Risk service with circuit breakers (max position size, max gross exposure, max daily loss)
- Multi-region deployment with disaster recovery

## Realistic order of operations

1. **Postgres migration** — fixes the locking + concurrency ceiling once and for all
2. **FastAPI + worker** — decouples compute from UI
3. **Logging + healthz**
4. **Docker compose**
5. **Auth**

Each of these is a 1-2 day item. Total ~1-2 weeks of focused work to get to "true institutional-grade for a small fund / family office."

## What to do right now

Use the **Path A** improvements (data_layer + hot-reload). When you outgrow them — multi-process daily_refresh fighting Streamlit for the DB lock, or wanting concurrent backtests — start Path B with Postgres. Everything above the data layer stays the same.
