# Slice vectorisation job and model-version record (S3-KB-013)

Vectorises knowledge-base slices for a membership-space platform: it selects the
slices whose vector is missing or whose `embed_model_version` no longer matches
the configured model, embeds them through the **model gateway** in batches of
32, records the version that produced each vector, and provides a resumable
full-recompute command for the day the embedding model changes.

All data in the repository and in the test suite is fictional. No real person,
company or document appears anywhere.

## What is in the box

| Path | Purpose |
| --- | --- |
| `app/kb/embed/embed_job.py` | Incremental job: select, batch, retry, dimension guard, write |
| `app/kb/embed/gateway.py` | The only module allowed to make a model call (HTTP adapter for S5-GW) |
| `app/kb/embed/gateway_stub.py` | Deterministic adapter stub used by tests and offline demos |
| `app/kb/embed/reembed_command.py` | Resumable full recompute after a model switch |
| `app/kb/embed/models.py` | `kb_chunk` and `kb_embed_progress` tables |
| `app/kb/embed/config.py` | Environment-only configuration with fail-fast validation |
| `migrations/versions/0001_embed_progress.py` | Alembic migration adding the progress table and chunk columns |
| `tools/check_no_vendor_sdk.py` | CI gate: zero vendor SDKs in manifests and imports |
| `tests/` | 30 tests covering the four acceptance criteria |
| `docs/checks/` | Captured command output used as evidence |

## Dependencies and environment

Runtime: Python 3.11+, SQLAlchemy 2, Alembic, PostgreSQL 16 with pgvector.
Tests: pytest. `psycopg` and `pgvector` are runtime-only (the suite runs on
SQLite); install `requirements-dev.txt` to get everything.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
```

The suite needs no database server: it builds an in-memory SQLite schema from
the same SQLAlchemy models the production tables use.

## Running the tests

```bash
python -m pytest -q
```

Expected: `29 passed`, exit code 0. `docs/checks/pytest.log` is the captured
output of exactly this command.

Per-criterion runs (each writes its own log under `docs/checks/`):

```bash
python -m pytest tests/test_embed_job.py -q -v    # AC1  -> docs/checks/ac1-dimension.log
python -m pytest tests/test_retry.py -q -v        # AC2  -> docs/checks/ac2-retry.log
python -m pytest tests/test_reembed.py -q -v      # AC3  -> docs/checks/ac3-reembed.log
python -m pytest tests/test_sdk_guard.py -q -v    # AC4  -> docs/checks/ac4-sdk.log
python tools/check_no_vendor_sdk.py               # AC4  -> docs/checks/ac4-ci-gate.log
```

## Configuration

Every value is read from the environment; nothing is hard-coded and no secret
is committed.

| Variable | Required | Meaning |
| --- | --- | --- |
| `KB_DATABASE_URL` | yes | SQLAlchemy DSN, e.g. `postgresql+psycopg://...` |
| `KB_EMBED_DIM` | yes | Width every vector must have; mismatch aborts the run |
| `KB_EMBED_MODEL_VERSION` | yes | Version string written next to each vector |
| `KB_EMBED_BATCH_SIZE` | no (32) | Slices per gateway call |
| `KB_EMBED_MAX_ATTEMPTS` | no (3) | Total attempts per batch before marking failed |
| `KB_EMBED_BACKOFF_BASE` | no (1.0) | First retry delay in seconds; doubles each time |
| `KB_EMBED_GATEWAY` | no (`http`) | `http` for S5-GW, `stub` for an offline run |
| `KB_EMBED_GATEWAY_URL` | when `http` | Base URL of the gateway |
| `KB_EMBED_GATEWAY_TOKEN` | no | Bearer token for the gateway |
| `KB_EMBED_STUB_DIM` | no | Width the stub returns; set it wrong to demo AC1 |

## Running the job

```bash
export KB_DATABASE_URL="postgresql+psycopg://user:secret@db.internal:5432/kb"
export KB_EMBED_DIM=1024
export KB_EMBED_MODEL_VERSION=text-embed-2024-11
export KB_EMBED_GATEWAY_URL="https://gw.example.invalid"

alembic upgrade head
python -m app.kb.embed.embed_job
```

Sample output:

```text
selected=320 batches=10 embedded=320 failed=0 gateway_calls=10
model_version=text-embed-2024-11 dim=1024 batch_size=32
```

Offline demo without a gateway or a server:

```bash
python -m app.kb.embed.embed_job --dsn "sqlite+pysqlite:///demo.db" --create-tables \
    --seed-demo 40 --limit 40
```

with `KB_EMBED_GATEWAY=stub`. Set `KB_EMBED_STUB_DIM=1536` against
`KB_EMBED_DIM=1024` to watch the run abort with exit code 3 and zero rows
written.

## Failure semantics

Calls are batched: 32 slices go to the gateway in one call, and the batch is the
unit of retry. A transient failure retries *that same batch* up to
`KB_EMBED_MAX_ATTEMPTS` times with exponential backoff (1s, then 2s), so the
retry budget is spent on calls that carry all 32 slices.

If every attempt fails, the job runs one **isolation pass** over that batch: one
further call per slice, with no retries and no backoff, so a single poisoned
input cannot cost the other slices their vectors. Slices that fail in isolation
are marked `embed_failed` (with `embed_failed_at` and `embed_attempts`), keep a
NULL vector, and are selected again by the next run; slices that succeed are
written normally. A fatal 4xx is never retried and goes straight to isolation.
Dimension validation runs over the whole batch before any write, so a batch with
a wrong width is rejected as a unit.

A failed batch never stops the run: later batches in the same pass are still
processed.

## Full recompute after a model switch

```bash
export KB_EMBED_MODEL_VERSION=text-embed-2025-03
python -m app.kb.embed.reembed_command            # start or resume
python -m app.kb.embed.reembed_command --report   # show the breakpoint
python -m app.kb.embed.reembed_command --reset    # discard it and start over
```

Progress lives in `kb_embed_progress`, one row per `reembed:<version>`. After
each committed batch `last_completed_batch` moves forward; killing the process
(Ctrl-C, OOM, redeploy) and running the same command again continues at the
first unfinished batch. The plan is rebuilt from the chunk table on every run
and grouped by document, so batch N always covers the same documents and no
slice is embedded twice.

`--reset` deletes the progress row: use it only when a run was started with the
wrong batch size or against a truncated corpus, not for ordinary retries.

## Model gateway contract (integration point for S5-GW)

`app/kb/embed/gateway.py` posts to `POST {KB_EMBED_GATEWAY_URL}/v1/embeddings`:

```json
{"model": "text-embed-2024-11", "input": ["slice text", "slice text"]}
```

and expects `{"data": [{"index": 0, "embedding": [0.1, ...]}, ...]}` back, one
row per input, in any order (the adapter sorts by `index`). HTTP 408/425/429/5xx
and socket failures are classified as retryable; other 4xx are fatal and are
not retried. Swapping in the real gateway means setting `KB_EMBED_GATEWAY=http`
and the URL — no code change, because the job only depends on the
`EmbeddingGateway` protocol.

**No vendor SDK is imported anywhere.** Every model call goes through the
gateway adapter; `tools/check_no_vendor_sdk.py` enforces that rule in CI by
scanning dependency manifests and AST-parsing every first-party module. It also
refuses direct HTTP clients (`urllib`, `requests`, `httpx`, `aiohttp`) outside
`app/kb/embed/`, so an outbound call cannot be added quietly.

```bash
python tools/check_no_vendor_sdk.py
# PASS: 0 vendor SDK hits in dependencies and imports; model calls confined to app.kb.embed
```

## Acceptance criteria → evidence

| AC | Requirement | Where it is proved |
| --- | --- | --- |
| 1 | Dimension mismatch raises and writes nothing | `tests/test_embed_job.py` (7 tests) → `docs/checks/ac1-dimension.log` |
| 2 | Two consecutive gateway failures then success still writes | `tests/test_retry.py` (10 tests) → `docs/checks/ac2-retry.log` |
| 3 | Interrupted recompute resumes and does not repeat work | `tests/test_reembed.py` (6 tests) → `docs/checks/ac3-reembed.log` |
| 4 | No model vendor SDK in the dependency list | `tests/test_sdk_guard.py` (7 tests) + `tools/check_no_vendor_sdk.py` → `docs/checks/ac4-sdk.log` |

`docs/checks/ac-states.log` records, per criterion, the expected and observed
value in a fixed field format.

## Notes and boundaries

- The gateway adapter is exercised against `StubEmbeddingGateway`; the HTTP
  adapter is covered by its own classification tests but was not run against a
  live S5-GW endpoint, which is out of scope for this ticket.
- `migrations/versions/0001_embed_progress.py` targets PostgreSQL; the test
  suite builds the schema with `Base.metadata.create_all` on SQLite.
- Nothing here generates user-facing text, computes money, or sends vectors to
  the review queue: this ticket only produces vectors and version records.