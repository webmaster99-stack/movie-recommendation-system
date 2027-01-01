# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A portfolio movie recommender built in phases (see the checklist in `README.md`). Five algorithms are compared on MovieLens 32M: Popularity, Item-kNN, iALS, EASE and SASRec, plus a recency variant of each personalised one. TMDB (posters, plot summaries) is used only by the web app, never by experiments. The winner is served by FastAPI on Render's free tier (512MB RAM) behind a Next.js frontend on Vercel, with Supabase for auth and Postgres. Ilian reviews each phase before the next one starts. Explain design choices as you go, and when a tool or approach decision comes up, present a pros/cons table with a recommendation.

**Hard requirement: full reproducibility.** A stranger who clones the repo and runs the pipeline must get the same metrics and artifacts. Every change must preserve this.

## Commands

All Python commands run through uv. Everything is pinned in `uv.lock`; DVC is a dev dependency, so run `uv run dvc`, never a global `dvc`.

```bash
uv sync                                   # install the locked environment (Python 3.12)
uv run ruff check . && uv run ruff format --check .
uv run mypy                               # strict; checks src/ only
uv run pytest                             # all tests
uv run pytest tests/test_seed.py::test_different_seeds_differ   # single test
uv run dvc repro                          # run the pipeline (stages defined in dvc.yaml from Phase 1)
uv run dvc repro evaluate@item_knn        # one model only; train/evaluate/train_final/test are per-model stages (`stage@model`)
uv run python -m recsys.tuning.tune ials  # Optuna search for one model -> tuning/ials.json (hours for all five)
uv run --env-file .env python -m recsys.feedback.snapshot   # app ratings -> data/app_feedback/ (then `uv run dvc add data/app_feedback`)
uv run python -m recsys.registry.promote  # manual gate: compare the challenger with the champion, then move `champion` (`--version N`, `--skip-gate`)
uv run python -m recsys.registry.pull --out bundle   # download the `champion` bundle from the registry, checked against its registered SHA256 (what the Deploy workflow bakes into the image)
uv run python scripts/repro_check.py      # whole pipeline twice on synthetic data in a throwaway copy; fails on any differing file (~25 min)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db        # browse local runs
uv run pytest api/tests                   # API tests only (in-memory SQLite, fake TMDB, six-movie bundle)
uv run uvicorn recsys_api.main:create_app --factory --app-dir api --reload   # API on :8000; needs bundle/, uses SQLite unless DATABASE_URL is set
TEST_POSTGRES_URL=postgresql://postgres:postgres@127.0.0.1:54330/test uv run pytest api/tests   # also the migration/view tests; needs a throwaway Postgres (skipped without)
docker compose -f monitoring/docker-compose.yml up -d   # local Postgres (:54330, migrations applied) + Grafana (:3001, admin/admin)
uv run python -m recsys.monitoring.drift --out site --no-mlflow   # drift report; needs MONITORING_DATABASE_URL and data/monitoring/reference
uv run --env-file .env python scripts/grafana_sync.py --check     # push monitoring/grafana/*.json to Grafana and run every panel's query
```

Frontend commands run in `web/` with npm (Node 24):

```bash
npm ci                                    # install exactly what package-lock.json says
npm run dev                               # http://localhost:3000; needs web/.env.local (see web/.env.example) and the API on :8000
npm run lint && npm run format:check      # eslint, prettier
npm run typecheck                         # `next typegen` (route types such as PageProps<"/movies/[id]">), then tsc
npm test                                  # vitest; `npx vitest run src/lib/api/client.test.ts` for one file
npm run build
uv run python scripts/export_openapi.py   # from the project root, after changing an endpoint or schemas.py; then `npm run gen:api` in web/
```

CI (`.github/workflows/ci.yml`) runs `uv sync --frozen`, ruff, mypy and pytest, and a `web` job with the npm checks above; `.github/workflows/repro-check.yml` runs `scripts/repro_check.py`. CI's Python job has a Postgres service container for `api/tests/test_postgres.py`. `.github/workflows/monitoring.yml` runs the drift report every Monday and publishes it to GitHub Pages. `.github/workflows/deploy.yml` runs after CI succeeds on `main` (and by hand after a promotion): it pulls the `champion` bundle, builds and pushes the API image to ghcr.io, calls Render's deploy hook with the image digest and waits for the deployed `/health` (`scripts/wait_for_health.py`).

**Windows performance caveat:** on this machine, Python imports are very slow because of Defender scanning and Docker Desktop CPU load (importing `mlflow` has taken 2–4 minutes). Use long timeouts or `run_in_background` for anything that imports mlflow/pandas, and don't misread slowness as a hang. A multi-line `python -c` fails through the Bash tool on Windows; write a script to the scratchpad instead. A `>` inside an argument can be treated as a redirect even when quoted (e.g. `uv add "pkg>=1.0"` created a stray empty file named `1.0`), so add packages without version specifiers and let uv pin them.

## Architecture and conventions

- **`params.yaml` is the single source of truth** for every tunable value: seed, thread counts, data URLs and checksums, filters, split dates, hyperparameters. Load it with `recsys.utils.config.load_params()`. Don't hardcode values in code. DVC tracks params per stage, so only the affected stages re-run.
- **Determinism:** every entry point calls `recsys.utils.seed.make_deterministic(seed, num_threads)` first. It seeds Python, NumPy and torch, pins BLAS/OpenMP threads, and returns a `np.random.Generator`; pass that generator around explicitly instead of using global NumPy random state.
- **MLflow:** wrap training/evaluation in `recsys.utils.mlflow_utils.tracked_run(name)`. It logs the git commit/dirty flag and `params.yaml`, `uv.lock` and `dvc.lock` as provenance. The tracking URI is `MLFLOW_TRACKING_URI` (`databricks`, with `DATABRICKS_HOST` and `DATABRICKS_TOKEN` in `.env`) when present; on Databricks the registry is Unity Catalog, the experiment is `/Shared/movie-recsys` and the model `workspace.default.movie_recsys` (`registered_model_name()`), and every version needs a signature (`register.write_package`). Otherwise a local `sqlite:///mlflow.db` with artifacts in `mlartifacts/`. MLflow 3.x rejects the file store, so don't reintroduce `./mlruns`. Mypy skips MLflow's source on purpose (see `pyproject.toml`).
- **Data:** data, models and metrics outputs are versioned by DVC and git-ignored. The remote is a Cloudflare R2 bucket (moved off DagsHub, which is shutting down in February 2027): `public` (default) reads it over HTTP with no credentials, `r2` writes it over S3, so push with `uv run dvc push -r r2`; its token is in git-ignored `.dvc/config.local`, not in `AWS_*` variables (this machine already has AWS ones, which would win). The pipeline downloads MovieLens from GroupLens and verifies the SHA256 in `params.yaml`. The ML-32M license allows redistribution, including transformations, under the same license, so its data is pushed to the DVC remote. The dataset's `README.txt`, which contains the license, is kept in `data/raw/ml-32m/` and pushed with it.
- **TMDB terms:** no caching TMDB data for more than 6 months, and no sharing TMDB datasets. So TMDB data must never enter the DVC pipeline, the DVC remote or git. Only the API fetches it, caching it in Postgres with refresh before 6 months, and the app shows the TMDB logo and the required notice.
- **Models:** every model subclasses `recsys.models.base.Recommender` and is registered in `recsys/models/__init__.py` under the name used in `params.yaml` (`models.<name>`) and in the `foreach` lists in `dvc.yaml`. Subclasses implement `fit`, `score`, `save`, `load`; masking seen items and picking the top k live in the base class (`top_k` uses a stable sort so ties never depend on the CPU). Save models with `save_arrays` (`.npy` + `meta.json`), never `.npz`: zip entries carry timestamps, which breaks byte-identical outputs.
- **Seeds in models:** a model with random steps sets `uses_seed = True` and takes a `seed` constructor argument; `build_model(name, params, seed)` passes the top-level `seed` from `params.yaml`, so it is not repeated under `models.<name>`.
- **Tuning:** `recsys.tuning.tune` is a command, not a DVC stage. It reads the search space from `tuning.models.<name>` in `params.yaml` and writes `tuning/<name>.json` (committed to git). The best values are then copied by hand into `models.<name>`, and `tests/test_tuning.py` fails if the two disagree. `dvc repro` therefore never re-runs a search. The objective is `tuning.metric` averaged over all validation users, warm and onboarding pooled.
- **Recency variants:** `<base>_recency` models (`recsys/models/recency.py`) wrap a fitted base model and add `weight` times a standardised time-decayed like count to its standardised scores. They are never trained or saved by the pipeline: `load_fitted` loads the base model from `models/<base>` and fits the prior from the interactions. `dvc.yaml`'s `scored_with` map (variant -> base model) drives the `evaluate` and `test` stages; `train` and `train_final` cover only the five base models. Tuning a variant needs its base model in `models/`.
- **EASE is stored pruned:** `models.ease.keep_per_item` keeps the largest-magnitude weights per movie as a sparse matrix. The dense matrix is 1.5 GB, which this machine's disk can't hold twice (workspace + DVC cache). The `ease_pruning` stage fits the full matrix in memory and writes the accuracy/size trade-off to `metrics/ease_pruning.json`; `tests/test_registry.py` fails if `keep_per_item` is not the value it recommends (smallest within `ease_pruning.max_relative_drop`).
- **SASRec on CPU:** about 2 minutes per epoch on this laptop, so `epochs` and the number of tuning trials are deliberately small. Dropout masks come from numpy (`_dropout`), not `nn.Dropout`, which was a third of the training time. Weights are saved as `.npy` files, not with `torch.save`.
- **Evaluation:** `recsys.evaluation.evaluate` scores a saved model on the validation split in two scenarios (`protocol.py`): `warm` (users with history before the cut-off) and `onboarding` (new users; their first `evaluation.onboarding.n_history` likes are the history). It writes `metrics/val_<model>.json` and per-user metrics to `data/evaluation/val/<model>.parquet`; each file also has an `all` scope pooling both scenarios. With `--split test` it scores the models refitted on train + val (`train --final` -> `models/final/<model>`) on the test split.
- **Selection and registry:** `compare@val|test` runs paired tests on the per-user parquet files (bootstrap CI of the mean difference, paired t-test, Holm correction). `select` picks the best validation `tuning.metric` over all users among models within `selection.max_model_size_mb`; test results never influence it. `export` writes `bundle/` (model, `items.json`, `metadata.json`, `model_card.md`); `register` uploads it to MLflow as a new `movie-recsys` version with the `challenger` alias. The git commit is a tag on the model version, not in the bundle, because the bundle is a DVC output and must be deterministic.
- **Retraining loop** (`src/recsys/feedback`, decided with Ilian on 2026-10-15): `snapshot` (a command, it reads live data) copies `monitoring.ratings` (hashed user ids, movie, stars, time) to `data/app_feedback/`, versioned with `dvc add` and pushed to the public DVC remote; the About page tells users. Stage `app_feedback` turns it into likes in the model's index (app users numbered after MovieLens users) and holds out each app user's latest likes (`retraining.app_feedback`). Stage `retrain` fits the selected model on train + val + the app's training likes into `models/retrained/`, which `export` and `monitoring_reference` use; the recency prior stays MovieLens-only (the app's 2026 ratings would otherwise dominate an 11-day half-life), and `models/final/` stays app-free so the test results stay clean. `promote` runs `recsys.registry.gate` first: both bundles from the registry score the same users; no worse than the champion on the MovieLens test split (CI lower bound >= -`retraining.gate.margin`), and ahead on the app holdout once there are `min_app_users` app users. Results go to `gate_*` tags on the version. Retraining is started by hand, not scheduled. `retrain`'s deps list the model files one by one (a directory dep would hash `__pycache__`); `tests/test_feedback.py` checks the list is complete.
- **Timings stay out of DVC files:** training time and latency vary run to run, so they go to MLflow only. Anything written to `metrics/`, `models/` or `data/` must be deterministic.
- **Don't edit a stage's dependencies casually:** `evaluate.py`, `protocol.py`, `models/__init__.py`, `base.py`, `preprocess.py` and `utils/io.py` are deps of the training and evaluation stages, so any edit to them makes `dvc repro` retrain for hours. New code that needs their helpers imports them (the `monitoring_reference` stage imports the private `protocol._per_user` for this reason).
- Layout: `src/recsys/{data,models,evaluation,tuning,registry,monitoring,utils}` for the pipeline; `api/recsys_api` for the API, with its tests in `api/tests`; `supabase/migrations` for the database schema (`supabase/local/auth_stub.sql` stands in for Supabase's `auth` schema on a plain Postgres); `web/` for the Next.js frontend; `monitoring/` for the Grafana dashboards and alert rules and the local Postgres + Grafana stack. `docker/train.Dockerfile` is the reference environment, where results should be byte-identical; `docker/api.Dockerfile` is the serving image.

### API (`api/recsys_api`)

- **Never import `recsys` from `recsys_api`.** The serving image installs only the `api` dependency group (`uv sync --only-group api`): no pandas, implicit, torch or mlflow. `uv sync` installs the `dev` and `api` groups by default, so both packages are importable in tests.
- **The scorer is a copy, held in step by a test.** `recsys_api/model.py` repeats the arithmetic of `recsys.models.ease` and `recsys.models.recency` (decided with Ilian on 2026-10-10). `api/tests/test_model_parity.py` requires identical scores and recommendations from the same saved model, and also checks the real `bundle/` when it is present. Change the two sides together. Only EASE, with or without recency, has a scorer; any other model fails at start-up with `UnsupportedModelError`.
- **Movies are identified by MovieLens `movie_id`** in the database and in every endpoint. `item_idx` changes when the catalog is rebuilt and must not leave `recsys_api`.
- **Schema:** `supabase/migrations/*.sql` owns the tables, RLS policies and the profile trigger. `recsys_api/db.py` mirrors the tables for queries, and `api/tests/test_db.py` fails if a table or column exists on one side only. Column types must also work on SQLite, which the tests and local runs use.
- **Recommendations:** the history is the user's ratings >= the bundle's `positive_threshold`, oldest first by `updated_at`; every rated movie is excluded from the result. A user with no likes gets the popularity order (`strategy: "popular"`). "Popularity" in the API (search order, onboarding list, fallback) is the recency prior from the bundle.
- **Auth:** `TokenVerifier` checks Supabase access tokens against the project's JWKS (`SUPABASE_URL`), or the legacy HS256 secret when `SUPABASE_JWT_SECRET` is set. Tests and the load test use HS256.
- **TMDB:** fetched only by `recsys_api/tmdb.py`, cached in `movie_metadata`, refreshed after 150 days, deleted at 180. Log only the error type of a failed TMDB call: the message contains the URL with the API key.
- **Settings** are environment variables (`recsys_api/config.py`, `.env.example`), not `params.yaml`: the image has no `params.yaml`, and nothing there changes a pipeline result.
- **Deployment:** `render.yaml` is the Render Blueprint (an image-backed service; Render never builds the repo). `MODEL_VERSION` and `GIT_COMMIT` are build args baked into the image and reported by `/health` as `model_version` and `commit`; the Deploy workflow waits for both, because Render keeps the old instance answering during a deploy. The frontend is deployed by Vercel's Git integration (root directory `web`), not by a workflow.
- **Request log:** `RequestLogMiddleware` only queues a row; `RequestLogWriter`'s thread writes them in batches and deletes rows older than `REQUEST_LOG_DAYS`. Don't write to the database from the middleware itself: doing so after the response still held the connection and took the load test's median from 110 ms to 290 ms. Tests wait for the writer with `app.state.request_log.flush()`, and the test database is a SQLite file because the writer is a second thread.
- **Monitoring access:** Grafana and the drift job connect as `monitoring_reader`, which can only read the views in the `monitoring` schema. A view there must never expose `user_id` (users appear as `md5(user_id)`), TMDB data, or a raw request path. `test_db.py` reads `alter table ... add column` as well as `create table`, so later migrations can add columns.
- **Load test:** `api/loadtest/locustfile.py`, run with `uvx --with pyjwt locust` (not a project dependency), and with `SUPABASE_URL=` empty so the made-up tokens need no issuer. Use `127.0.0.1`, not `localhost`: on Windows each new connection to `localhost` waits ~2 s for IPv6 to fail.

### Monitoring (`src/recsys/monitoring`, `monitoring/`)

- **Reference:** the `monitoring_reference` stage writes `data/monitoring/reference/` (catalog with popularity places, 200,000 sampled training-period ratings, per-user rating and like counts, the selected model's lists for 2,000 training users). It is deterministic and DVC-tracked like any other output; the weekly workflow pulls only this stage.
- **Drift report:** `recsys.monitoring.drift` is a command, not a stage: it reads live data, so its output goes to MLflow (`monitoring-drift` runs) and GitHub Pages, never to `metrics/`. `build_frames` builds the compared tables the same way for the reference and for production; keep it that way. Wasserstein and Jensen-Shannon distances with one threshold (`monitoring.drift` in `params.yaml`); fewer than `min_rows` production rows is "not enough data", because small samples cross the threshold on noise alone.
- **Grafana:** `monitoring/grafana/*.json` is the source of truth and `scripts/grafana_sync.py` (standard library only) overwrites Grafana with it; the data source uid `recsys-postgres` and folder uid `movie-recsys` are referred to by the JSON. A panel's SQL may only use the `monitoring` views. After changing a view, run the script with `--check` against the local stack.
- Evidently takes over a minute to import on this machine; `tests/test_monitoring.py` pays that once.

### Frontend (`web/`)

- **Next.js 16 is not the Next.js in your training data.** Read the guide in `web/node_modules/next/dist/docs/` before using an API (see `web/AGENTS.md`). `cacheComponents` and `partialPrefetching` are on: `useSearchParams`, and `usePathname`/`useParams` anywhere above a dynamic route, need a `<Suspense>` boundary, and a page's own component must render on the server (an auth gate that drops the page gives an "instant navigation" error, which is why each account page wraps itself in `<RequireAuth>` instead of the layout doing it).
- **Pages are static shells; all data is fetched in the browser** with TanStack Query (`src/lib/api/hooks.ts`), decided with the Render sleep in mind: a server-side fetch would hang for up to a minute. Requests that fail the way a sleeping host fails (`isWakingUp`: no response, 502/503/504) are retried for about two minutes (`providers.tsx`); `WakeUpNotice` explains the wait.
- **Hydration:** who is signed in and what the API answered are browser-only state, and a page can hydrate after the layout has already loaded them. Anything that renders such state must render its empty state first: use `useHydrated()` or `<BrowserOnly>` (`src/components/browser-only.tsx`).
- **Auth is client-side only** (`@supabase/supabase-js`, session in localStorage, no cookies or proxy). The Next server never knows the user; `RequireAuth` is navigation, not security. The API checks the token.
- **API types are generated:** `web/openapi.json` (written by `scripts/export_openapi.py`, checked by `api/tests/test_openapi.py`) -> `npm run gen:api` -> `src/lib/api/schema.d.ts`. Don't hand-write response types; CI fails if the generated file is stale.
- **Ratings live in one query** (`useRatings`: all of the user's ratings) that every star control reads; `useRateMovie` updates it optimistically and marks recommendations stale without refetching, so a list never reorders while it is being read.
- **Attribution:** a movie opened from a recommendation list carries `?rec=<request_id>` to its page, which reads it once and removes it from the address (the API rejects another user's request id, so it must not survive sharing the link).
- **TMDB:** posters are plain `<img>` tags pointing at TMDB's CDN, never `next/image` (which would keep resized copies on our side). The footer's logo and notice are required by TMDB's terms.
- **Design:** one dark theme with tokens in `globals.css` (plum background, amber for stars and the main action); headings in Big Shoulders, text in Hanken Grotesk. `src/components/ui` is shadcn/ui output (excluded from prettier); the app's name is a working title in `src/lib/config.ts`.
- On Windows the first `npm test` after a while can time out starting its workers (Defender); run it again before suspecting the tests.

## Project plan

Approved with Ilian on 2026-10-01. Follow it; propose changes to Ilian rather than deviating silently.

### Decisions
| Area | Choice |
|---|---|
| Data | MovieLens 32M (ratings, movies, tags, links) for all experiments. TMDB is app-only (decided 2026-10-02 after reading its terms). |
| Data versioning / pipelines | DVC (`dvc.yaml` stages, `params.yaml`, `dvc.lock` committed), remote on Cloudflare R2 (was DagsHub) |
| Experiment tracking + registry | MLflow on Databricks Free Edition (was DagsHub), registry aliases `champion` / `challenger` |
| Algorithms (5) | Popularity, Item-kNN, iALS, EASE, SASRec |
| New users | Onboarding: rate ~10 movies → recommendations computed right away without retraining; popularity/genre fallback |
| Accounts / DB | Supabase (Auth + Postgres) |
| Backend | FastAPI + SQLAlchemy, Docker on Render free tier (512MB RAM, sleeps after 15 min idle). Hugging Face Spaces was rejected because Docker Spaces need PRO. |
| Frontend | Next.js + TypeScript + Tailwind (shadcn/ui) on Vercel |
| Monitoring | Request/recommendation logs in Postgres → Grafana Cloud dashboards and alerts; Evidently drift reports run on a schedule |
| CI/CD | GitHub Actions: lint, tests, pipeline smoke test, reproducibility check, deploy |

### Core design: one model interface
Every model implements `fit(interactions)`, `recommend(user_history, k, exclude_seen=True)` and `save/load`. `recommend` takes a **raw history, not a user ID**, so all 5 models can score unseen users:
- Popularity ignores the history.
- Item-kNN sums the similarities of the items in the history.
- EASE multiplies the history vector by the item-item matrix B.
- iALS computes a user vector from the history in one least-squares step ("fold-in").
- SASRec feeds the history as a sequence.

Onboarding therefore works with whichever model wins, and offline evaluation and serving share one code path.

### Reproducibility strategy
1. Pinned environment: `uv.lock`; `docker/train.Dockerfile` (CPU PyTorch) is the reference environment.
2. Determinism: `make_deterministic`; `torch.use_deterministic_algorithms(True)`; pinned BLAS/OpenMP threads; Optuna with a seeded `TPESampler` and sequential trials.
3. Data provenance: MovieLens is downloaded from GroupLens and checked against the SHA256 in `params.yaml`. Every downstream output is deterministic, so its hash must match `dvc.lock`. Strangers can either `dvc pull` or rebuild from scratch, and experiments need no API keys.
4. Provenance on every MLflow run (via `tracked_run`); local SQLite fallback when there are no credentials.
5. One command: `dvc repro` builds data, trains all 5 models, evaluates them and selects the winner. `metrics/*.json` are DVC metrics, so `dvc metrics diff` shows mismatches.
6. CI `repro-check.yml` runs the pipeline twice on a small fixed sample and asserts identical hashes and metrics. Byte-identical results are guaranteed inside Docker; on bare metal across different CPUs, metrics match within a small documented tolerance.

### Data pipeline (DVC stages)
1. `download`: ML-32M zip → verify checksum → `data/raw/`
2. `validate`: pandera schemas (ID ranges, ratings 0.5–5, timestamps, no duplicate (user, item) pairs); fail loudly.
3. `preprocess` (all values in params):
   - Keep a recent time window (e.g. 2010+).
   - Ratings ≥ 3.5 become positive implicit interactions; keep the full ratings for analysis.
   - Iterative k-core filter (users ≥ 5, items ≥ 10).
   - Cap the catalog at the ~20k most popular items.
   - Re-index IDs to contiguous integers.
4. `split`: global temporal split. Train runs up to T1, validation covers T1–T2, test is everything after T2. Same split for all models; no future data leaks into training.
5. `items`: catalog table from MovieLens (title, year, genres, tmdbId for the app to look up).

### Evaluation protocol
- Full ranking over the whole catalog, with no sampled negatives (Krichene & Rendle 2020). Seen items are excluded.
- Metrics @10 and @20: Recall, NDCG, MRR, catalog coverage, novelty/popularity bias, per-segment results (short vs long histories).
- Bootstrap 95% confidence intervals plus paired significance tests between models.
- Optuna tuning on the validation split (≈30–50 trials per model, set in params), as nested MLflow runs. Refit on train+val; evaluate **once** on test.
- Also logged: training time, inference latency (p50/p95), model size.

### The 5 algorithms
| Model | Library | Notes |
|---|---|---|
| Popularity (optionally time-decayed) | numpy | Baseline every other model must beat |
| Item-kNN (cosine / BM25) | `implicit` or scipy sparse | Also powers "similar movies" |
| iALS | `implicit` | Fast on CPU; fold-in for new users |
| EASE | numpy (closed form) | One parameter, λ; often state of the art on MovieLens |
| SASRec | PyTorch (own ~200-line implementation) | 2 blocks, 64-dim, seq len 50; CPU-trained on a user subsample set in params |

### Model selection & registry
- Serving-memory budget for Render's 512MB: serving bundle ≤ ~150MB; API peak RSS under load ≤ ~400MB. Log bundle size and peak RSS for every model.
  - EASE: prune B to the top-k weights per row, stored as sparse float32, with k chosen so NDCG drops < ~1%. Unpruned, it's ~1.6GB.
  - SASRec: export to ONNX and serve with `onnxruntime`; the API image never imports torch.
  - iALS / Item-kNN: float32 factors / sparse top-k neighbor lists.
  - Report both pruned and unpruned results.
- `select_and_register` stage:
  - Picks the best validation NDCG@10 among the models that meet the budget.
  - Registers it in MLflow as `movie-recsys` with the `challenger` alias. Promotion to `champion` is a manual gate.
- `export` writes a self-contained serving bundle: weights, ID maps, metadata, and a `model_card.md` with metrics, data hash and git SHA.
- A results notebook produces the comparison table and plots for the README.

### Backend API (FastAPI on Render free)
- Slim `api` dependency group: fastapi, uvicorn, numpy, scipy, onnxruntime, sqlalchemy, psycopg. No torch, pandas or implicit.
- CI bakes the `champion` bundle into the image, pushes it to GHCR, and triggers a Render deploy hook. `/health` reports the model version.
- Render sleeps after 15 minutes idle: the frontend shows "waking up the server…" while it retries `/health`. An optional UptimeRobot ping also provides uptime monitoring.
- Endpoints: `GET /health`, `GET /movies/search?q=`, `GET /movies/{id}`, `GET /movies/{id}/similar`, `GET /onboarding/movies`, `POST /ratings`, `GET /recommendations?k=`, `POST /events`.
- Auth: verify the Supabase JWT in a FastAPI dependency, with Postgres row-level security as a second layer.
- TMDB: the API fetches movie details by tmdbId as needed (key stays server-side) and caches them in a `movie_metadata` table with `fetched_at`, refreshing anything older than ~5 months.
- Tables:
  - `profiles`
  - `movie_metadata` (TMDB cache)
  - `ratings`
  - `rec_requests` (request ID, user, model version, items shown, latency)
  - `events` (clicks, ratings given after a recommendation)
- Tests: pytest + httpx TestClient with a fake model bundle.

### Frontend (Next.js on Vercel)
- Pages:
  - Landing page
  - Sign up / log in (Supabase Auth)
  - Onboarding: rate ≥10 posters
  - Home: "Recommended for you" plus a "Because you liked X" row
  - Movie detail with "similar movies"
  - My ratings
  - About / How it works (architecture, model card, live metrics)
- Posters load from TMDB's image CDN by URL. The footer shows the TMDB logo and the notice: "This product uses the TMDB API but is not endorsed or certified by TMDB."

### Monitoring
- Operational: latency, error rate and request volume, logged per request to Postgres. Grafana Cloud reads from the Supabase Postgres data source; alerts fire on p95 latency and error rate.
- Online ML quality:
  - Click-through rate on recommendations
  - Hit rate (did the user later rate a movie we recommended?)
  - Coverage and popularity bias of what's actually served
- Drift: a weekly `monitoring.yml` workflow runs Evidently, comparing production behavior (ratings distribution, genre mix, history lengths) and served-recommendation stats against the training reference. Reports go to MLflow and GitHub Pages.
- Retraining loop: app ratings → new DVC-versioned dataset (`data/app_feedback`) → retrain → promote a challenger that beats the champion.

### Phases (one at a time; Ilian reviews after each)
0. ✅ Foundation: uv, ruff/mypy/pytest, pre-commit, `params.yaml`, DVC init, MLflow utilities, seeding, train Dockerfile, CI skeleton. Still open: connecting the DagsHub remote, which needs Ilian's account.
1. ✅ Data: download/validate/preprocess/split/items stages, EDA notebook (`notebooks/01_eda.ipynb` explains the `preprocess`/`split` values). Result: 8.48M positives, 71,841 users, 19,642 movies. ~40% of val/test users have no prior history; evaluate them separately as an onboarding scenario in Phase 2.
2. ✅ Evaluation framework (metrics unit-tested on hand-computed examples) + Popularity and Item-kNN, MLflow logging. Validation NDCG@10, untuned: Popularity 0.063 warm / 0.312 onboarding; Item-kNN 0.081 / 0.369. Left for later phases: tuning the `models.*` params (3), paired significance tests on the per-user parquet files and the test split (4).
3. ✅ iALS, EASE, SASRec + Optuna tuning of all five (`tuning/*.json`). Tuned validation NDCG@10, warm / onboarding: Popularity (30-day half-life) 0.124 / 0.293; Item-kNN 0.084 / 0.373; iALS 0.096 / 0.365; EASE 0.106 / 0.377; SASRec 0.065 / 0.303. Decided with Ilian on 2026-10-08: recency weighting (time decay, which lifted Popularity's warm score from 0.063 to 0.124) is added to the comparison in Phase 4; SASRec stays CPU-trained even though it is undertrained at 10 epochs. Still open: EASE is stored pruned to 1,000 weights per movie because of disk space, so the unpruned comparison is still to do.
4. ✅ Selection & registry: recency variants, EASE pruning study, refit on train+val, test evaluation, paired significance tests, selection, export bundle with model card, MLflow registration, reproducibility check (script + CI workflow), `notebooks/02_results.ipynb`. Selected: `ease_recency` (EASE pruned to 500 weights per movie, 77 MB, plus an 11-day recency prior). NDCG@10 over all users, val / test: EASE + recency 0.238 / 0.234; iALS + recency 0.235 / 0.234; SASRec + recency 0.217 / 0.210; EASE 0.215 / 0.221; iALS 0.204 / 0.209; Item-kNN 0.200 / 0.207 (recency adds nothing); Popularity 0.192 / 0.176; SASRec 0.161 / 0.169. The winner's lead over iALS + recency is significant on validation (p = 0.031) but the two are tied on test, and iALS + recency is 9 MB. Still open: SASRec -> ONNX export (only needed if SASRec is ever selected); peak-RSS measurement under load (Phase 5, with the real API process). Ilian promoted `movie-recsys` v1 to `champion` on 2026-10-10.
5. API (implemented 2026-10-10, awaiting Ilian's review): `api/recsys_api` with all planned endpoints plus `GET /ratings` and `DELETE /ratings/{movie_id}`, Supabase migration with RLS, JWT auth, TMDB cache, tests, `docker/api.Dockerfile`, locust load test. Local load test on Windows with the real bundle and SQLite (20 users, 90 s, ~67 req/s): no failures, peak working set 205 MB. Scoring one user takes 4-6 ms. Left out on purpose: `onnxruntime` (only needed if SASRec is selected). On 2026-10-11 the image was built and run with `--memory=512m` against a Postgres 17 container with the migration applied (auth schema stubbed): 20 users for 120 s, 4,175 requests, no failures, peak container memory 210 MB, no OOM; unloaded, `/recommendations` takes ~30 ms end to end. The same day the migration was applied to a new Supabase project, `movie-recsys` (ref `phmulknamevwkxzabeet`, eu-central-1, free plan); the migration file is named after the version recorded there. With that project's settings in `.env`, the API ran locally against it through the session pooler and the real TMDB API: search and movie detail returned posters and wrote the cache rows to `movie_metadata`, and requests without a valid token got a 401. Still open: no signed-in request has run against Supabase (`/ratings`, `/recommendations` and `/events` need a real `auth.users` row), so a real Supabase access token has not been verified yet.
6. Frontend (implemented 2026-10-11, awaiting Ilian's review): `web/` with all planned pages plus `/search`, client-side Supabase auth, onboarding with a progress ticket, optimistic ratings, click and rating attribution, wake-up notice, generated API types, vitest tests and a `web` CI job. Checked locally in headless Chrome at desktop and phone widths against the real bundle, a local SQLite API and real TMDB posters, signed in with a locally signed HS256 token: onboarding -> recommendations -> movie page -> rating -> my ratings all work, and the click and the rating reach the API with their request id. Email confirmation ("Confirm email" under Authentication > Sign In / Providers) was turned off in the Supabase project on 2026-10-11 at Ilian's request, "for now": sign-up signs the user in at once, and anyone can register with an address they don't own, so it has to go back on once Brevo can send (see Phase 7). On 2026-10-12 Ilian signed up through the app against the real Supabase project and the new user appeared there. Still open: no password reset page; the About page's results table is copied by hand from the Phase 4 metrics; the app name "Double Feature" is a working title.
7. Deploy & CI/CD (deployed 2026-10-12, awaiting Ilian's review): `deploy.yml`, `recsys.registry.pull`, `scripts/wait_for_health.py`, `render.yaml`, `commit` on `/health`. The API runs on Render as `movie-recsys-api` (https://movie-recsys-api-03b8.onrender.com, Frankfurt, free plan), created from the Blueprint; the first Deploy run on GitHub succeeded and `/health` reports model version 1 at the merge commit. The frontend is the Vercel project `movie-recommendation-system` (https://movie-recommendation-system-steel-three.vercel.app), linked to the repo with root directory `web`; it was created with `npx vercel@latest api` because the Vercel connector could not write to the account and the installed CLI (48.8.2) has no `api` command. `CORS_ORIGINS` on Render is that Vercel address only, so preview deployments cannot call the API. Checked in headless Chrome against production: the About page shows the live model status and search returns movies with TMDB posters. On 2026-10-13 Ilian reported that sign-up, onboarding, ratings and recommendations work on the deployed site, and that Supabase's Site URL is set to the Vercel address. Email confirmation was turned on in Supabase on 2027-01-01 and off again the same day: every sign-up failed with a 500 because Brevo answered `502 5.7.0 Your SMTP account is not yet activated`. Auth emails go through Brevo (custom SMTP under Authentication > Emails, set up by Ilian the same day; 30 emails per hour). The sender is a free-provider address, which Brevo replaces with one of its own domains, so a custom domain would be needed for a proper sender address. Still open: Ilian has to get the Brevo account activated; then turn "Confirm email" back on and test a sign-up on the live site.
8. Monitoring (implemented 2026-10-13, deployed 2026-10-14, awaiting Ilian's review): `request_log` table with a background writer, `popularity_percentile` and `catalog_size` on `rec_requests`, the `monitoring` schema of views and the read-only `monitoring_reader` role (migration `20261014092107_monitoring.sql`, named after the version Supabase recorded), two Grafana dashboards and two alerts with `scripts/grafana_sync.py`, the `monitoring_reference` stage, the Evidently drift report and `monitoring.yml`. Decided with Ilian on 2026-10-13: one row per request, a read-only role over views, the reference as a DVC stage, dashboards synced by script. Checked locally: migrations, views and role permissions on Postgres 17 (also in CI); dashboards and alerts synced into Grafana 12.2 in Docker with all 26 queries accepted and both alert rules evaluating; the drift report run end to end on load-test data; `scripts/repro_check.py` passes with the new stage (154 output files byte-identical across two runs, 2026-10-14). Under the local load test (15 users, Postgres in Docker) the request log made no measurable difference to latency. On 2026-10-14 Ilian set the role's password and added `MONITORING_DATABASE_URL` to `.env` and GitHub secrets; a login as `monitoring_reader.<ref>` through the session pooler worked, read all five views and was refused `public.ratings` and `auth.users`. The same day `scripts/grafana_sync.py --check` set up Grafana Cloud (stack https://redshore1844.grafana.net, service account token with the Admin role in `.env`): data source, folder, both dashboards and both alert rules created, all 26 queries accepted against Supabase, both rules evaluating with health ok. Its default notification policy pointed at a contact point named `empty`; Ilian then set up an email contact point. Ilian set GitHub Pages to deploy from Actions, and the reference was pushed to the DVC remote (2026-10-14). PR #9 was merged on 2026-10-14 and the Deploy workflow redeployed the API, so the request log fills from then on. The same day Ilian ran `monitoring.yml` by hand and it succeeded; the report is at https://webmaster99-stack.github.io/movie-recommendation-system/. Production had little data yet, so its sections are expected to read "not enough data" until `min_rows` is reached. The dashboards have not been looked at in a browser, only their queries run. Not done: the About page's "live metrics".
9. Retraining loop + polish (implemented 2026-10-15, awaiting Ilian's review): `recsys.feedback` (snapshot, `app_feedback` and `retrain` stages), the promotion gate in `recsys.registry.gate`, the synthetic app snapshot in `scripts/repro_check.py`, a data-use paragraph on the About page, and the README's live links, Mermaid architecture diagram, "How to reproduce" and "Retraining loop" sections. Decided with Ilian on 2026-10-15: app likes go into the base model only, the gate is non-inferiority on MovieLens test plus "better on the app holdout" from 100 app users, the snapshot goes to the public DVC remote with hashed ids, retraining is manual. The first snapshot (10 ratings, 1 user, 2026-10-13) was taken and the pipeline run locally: 8 app likes trained, 2 held out, bundle re-exported. The retrained model was registered as `movie-recsys` v2 (`challenger`) and the snapshot pushed to the DVC remote on 2026-10-15. `docs/demo.gif` was recorded signed out (landing page, search, movie page, About table). Ilian promoted v2 to `champion` the same day; the gate passed against v1 (MovieLens test difference +0.000002, app holdout difference 0.0 with one app user, so not applied). Still open: running the Deploy workflow for v2; a signed-in demo GIF (onboarding, recommendations).

Accounts and keys needed (in `.env` / GitHub Secrets): Databricks host and token (PATs last at most a year and are revoked after 90 unused days), Cloudflare R2 token, TMDB API key, Supabase (URL, anon/service keys, JWT secret), Render deploy hook URL, Vercel, Grafana Cloud.

### Verification
- Per phase: `uv run pytest`, `uv run ruff check .`, `uv run mypy`.
- Pipeline: `dvc repro` finishes; `dvc metrics show` lists all 5 models; MLflow shows runs with params, metrics and artifacts; the registry has a `champion`.
- Reproducibility: fresh clone → `uv sync` → `dvc pull` → `dvc repro` → `dvc status` shows nothing changed and `dvc metrics diff` shows no differences. Also checked in CI on the sample, and in Docker on the full data.
- API: `docker run --memory=512m`, call every endpoint, short `locust` load test with peak memory < ~400MB; the deployed `/health` reports the expected model version.
- End to end: sign up on Vercel → rate 10 movies → recommendations appear → clicks land in `events` → the Grafana dashboard updates.
- Monitoring: trigger `monitoring.yml` manually → the Evidently report is published.
