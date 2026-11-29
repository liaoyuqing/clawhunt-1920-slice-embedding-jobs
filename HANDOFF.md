# HANDOFF — order 1920 (S3-KB-013) slice vectorisation job

## Rework 1 (delivery v2)

### What changed (only the two items the buyer named; task logic + test assertions untouched)

1. **[blocker] Real PostgreSQL 16 + pgvector verification.** The test suite now
   has a dual-track database fixture (`tests/conftest.py`): when
   `KB_TEST_DATABASE_URL` is set it runs on PostgreSQL 16 + pgvector and builds
   the schema by executing the shipped Alembic migration (`alembic upgrade head`)
   on a freshly dropped database, resetting each test with
   `TRUNCATE ... RESTART IDENTITY CASCADE`. With no DSN it falls back to
   in-memory SQLite. On the PostgreSQL track `TEST_DIM` is 1024, so the fixture
   vectors match the real `vector(1024)` column and a wrong width is rejected by
   the database as well as by the job guard. `alembic.ini` `script_location` was
   corrected to `%(here)s/migrations`; the migration reads `KB_EMBED_DIM` (default
   1024) for the vector width.
2. **[major] Unified business fields.** Both `kb_chunk` and `kb_embed_progress`
   now carry `id` (UUID primary key), `org_id`, `site_id`, `created_at`,
   `created_by`, `updated_at`, `deleted_at` (soft delete). The ORM models, the
   Alembic migration and the schema on PostgreSQL agree. `kb_embed_progress.run_id`
   stays as the unique business key (`reembed:<version>`) with the UUID `id` as
   surrogate primary key; `reembed_command.py` and the tests look progress up by
   `run_id`.

### Commit
Pushed to `main` via the repo queue (see REVIEW.md for the full 40-hex sha).

### Evidence logs (docs/checks/), all raw command output
- `pg16-version.log` — `select version()` -> PostgreSQL 16.16
- `pg16-ext.log` — `pg_extension` -> vector 0.8.7
- `pg16-migrate-up.log` — `alembic upgrade head` exit 0, tables created
- `pg16-migrate-downgrade.log` — up / down / up round trip, all exit 0
- `pg16-vector-column.log` — `information_schema.columns`: `embedding` is `vector`;
  both tables show the seven unified fields
- `pg16-dim-enforced.log` — 16-dim insert into `vector(1024)` rejected
  (`expected 1024 dimensions, not 16`), 1024-dim control accepted
- `pg16-pytest.log` — full suite 30 passed, exit 0
- `pytest-sqlite-fallback.log` — full suite 30 passed, exit 0 (no DB)
- `ac1-dimension.log`, `ac2-retry.log`, `ac3-reembed.log`, `ac4-sdk.log` —
  per-criterion runs on PostgreSQL
- `ac4-ci-gate.log` — vendor-SDK gate PASS, exit 0
- `ac-states.log` — expected vs observed per criterion + rework items

### Remaining gaps (honest)
- The gateway adapter is exercised against the deterministic stub; the HTTP
  adapter is unit-covered for status classification but was not run against a
  live S5-GW endpoint (out of scope).
- On PostgreSQL the determinism support test compares floats as stored by
  pgvector (single precision), so it reads snapshots back from the database
  (expire_all) instead of comparing in-memory doubles; the storage-level
  determinism property is unchanged.
- CI workflow runs both the SQLite job and a PostgreSQL 16 + pgvector service
  job; the log evidence above was produced locally against the tunneled instance.
