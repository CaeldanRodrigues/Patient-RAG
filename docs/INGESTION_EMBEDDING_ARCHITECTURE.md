# Ingestion and Embedding Workflows

This document explains the ingestion and embedding changes in detail. It is
intended as a learning guide: it describes the old behavior, the new behavior,
the code paths, the database shape, the validations performed, and the
limitations that remain.

## 1. Architecture at a glance

```text
data/MIMIC_IV_Trasncript.csv
        |
        | read header only; validate required and optional columns
        v
scripts/ingest_data.py
        |
        +--> src/db/schema.sql and compatibility ALTER TABLE statements
        |
        +--> backfill stable keys for older rows in bounded batches
        |
        +--> read CSV in chunks
        |
        +--> SHA-256 source_key for each normalized row
        |
        +--> PostgreSQL INSERT ... ON CONFLICT (source_key) DO UPDATE
                         |
                         v
              patient_encounters
              - source fields
              - source_key
              - clinical_embedding (added by the pgvector setup script)
              - embedding_model / embedding_model_version
                         |
                         | select work in id order
                         | missing/stale embeddings only
                         v
scripts/generate_embeddings.py
        |
        +--> format clinical retrieval text
        +--> SentenceTransformer encode in batches
        +--> commit vector and model metadata for each batch
                         |
                         v
              PostgreSQL + pgvector
```

### Responsibilities

| Component | Responsibility |
|---|---|
| `data/MIMIC_IV_Trasncript.csv` | Source rows. The checked-in dataset has 31 columns and currently has no date columns. |
| `scripts/ingest_data.py` | Validates the input schema, migrates keyless legacy rows, reads bounded chunks, normalizes values, and upserts records. |
| `src/db/schema.sql` | Declares the encounter table, source-key storage, and optional date storage for a new database. |
| `scripts/apply_vector_schema.py` | Existing setup step that adds `clinical_embedding vector(768)` after pgvector is enabled. |
| `scripts/generate_embeddings.py` | Selects missing or stale embeddings in deterministic order, encodes relevant fields, and saves each batch with model metadata. |
| `tests/test_ingestion_embeddings.py` | Unit tests for key stability, schema validation, legacy backfill, and retrieval text fields. |

## 2. What the old workflows did

### Old ingestion behavior

The original script did the following:

```python
df = pd.read_csv(csv_path)
df = df.where(pd.notnull(df), None)
df.to_sql("patient_encounters", engine, if_exists="append", index=False)
```

Line by line:

1. `pd.read_csv(csv_path)` materialized the entire CSV as one DataFrame. Memory
   use therefore grew with the full file.
2. `where(...)` replaced missing values with `None`, which was useful for SQL
   NULLs but did not make loading incremental.
3. `to_sql(..., if_exists="append")` always appended rows. It had no stable row
   identifier, uniqueness constraint, or conflict handling.
4. The script did not compare the CSV headers to the table's expected columns.
5. After a successful first run, rerunning the same script inserted the same
   rows again.

### Old embedding behavior

The original embedding script fixed the model and batch size in code, capped
processing at 100 rows, and queried with no ordering:

```python
batch_size = 2
demo_limit = 100

SELECT id, admission_type, drug, test_name, drg_severity, description, comments
FROM patient_encounters
WHERE clinical_embedding IS NULL
LIMIT :batch_size
```

It encoded only admission type, medication name, test name, severity,
diagnosis/description, and a shortened comments field. In particular, it did
not include dose, dose unit, route, or dates. The database row did not record
which model or revision created a vector. A row with an existing vector was
never refreshed if the model changed.

The original script did bulk updates within one `engine.begin()` context. It
did make model calls in batches, but its `LIMIT 100`, batch size of 2, and
missing ordering made it unsuitable as a configurable full-dataset workflow.

## 3. Ingestion changes, line by line

Line references below point to the current
[`scripts/ingest_data.py`](../scripts/ingest_data.py).

### 3.1 Imports and declared input schema (lines 1-48)

| Current line(s) | Before | New code and reason |
|---|---|---|
| 1-5 | The old script imported `os`, `pandas`, SQLAlchemy engine/text helpers, dotenv, and `Path`. | `argparse`, `hashlib`, and `json` were added. `argparse` exposes chunk size; `hashlib` and `json` create a deterministic row fingerprint. |
| 7-11 | No change in purpose: pandas, dotenv, and SQLAlchemy remain the ingestion dependencies. | `MetaData` and `Table` reflect the database table so SQLAlchemy can construct typed inserts. `bindparam` supports a variable-length set of keys during migration. PostgreSQL's dialect-specific `insert` provides `ON CONFLICT`. |
| 14-46 | The original script trusted whatever columns pandas read. | `DATA_COLUMNS` now lists the 31 required CSV/table columns explicitly. This list is the input contract and also defines the stable field order used in keys and inserts. It includes `dose_val_rx`, `dose_unit_rx`, and `route`. |
| 47 | No date columns existed in the schema. | `DATE_COLUMNS` recognizes four optional fields: `admittime`, `dischtime`, `starttime`, and `stoptime`. They are optional because the checked-in CSV does not currently have them. |
| 48 | Conversion relied on pandas/SQL behavior. | `INTEGER_COLUMNS` identifies `subject_id`, `hadm_id`, and `anchor_age` so strings from the chunked CSV are explicitly converted before insert. |

### 3.2 Stable key generation (lines 51-54)

New code:

```python
def source_key(values):
    normalized = [None if pd.isna(value) or value == "" else str(value) for value in values]
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
```

Line by line:

1. The function accepts values in the fixed `DATA_COLUMNS + DATE_COLUMNS`
   order.
2. Empty strings and pandas missing values become `None`. Other values become
   strings. This makes NULL/empty normalization consistent for the CSV and
   rows read back from PostgreSQL.
3. JSON encodes the list unambiguously. This is safer than joining raw values
   with a delimiter that might also occur in a clinical comment.
4. SHA-256 produces a compact, deterministic text key. The key is based on
   source content rather than the generated database `id`, so reruns can find
   the same source row.

The key is a content fingerprint, not a hidden natural key supplied by the
source. If source content changes, its hash changes and ingestion treats the
changed content as a different keyed record. The source does not expose a
reliable unique order/event identifier, so this avoids guessing a composite
natural key.

### 3.3 Schema validation (lines 57-66)

New behavior:

```python
missing = sorted(set(DATA_COLUMNS) - set(columns))
unexpected = sorted(set(columns) - set(DATA_COLUMNS) - set(DATE_COLUMNS))
```

1. The first expression computes required columns not present in the input.
2. The second computes columns that are neither required nor among the
   explicitly supported optional dates.
3. If either list is non-empty, the function raises a `ValueError` that names
   the offending columns. This prevents silently dropping unexpected data or
   inserting a malformed file.
4. Column order does not matter: later reads select columns by name in a
   canonical order.

The old script had no equivalent validation and would attempt to insert the
DataFrame as it happened to be parsed.

### 3.4 Backfilling pre-existing rows (lines 69-109)

The source-key column did not exist in databases created by the old script.
Before ingesting new CSV data, `backfill_source_keys` assigns keys to those
legacy rows:

1. Lines 70-76 select `id` and the known source fields where
   `source_key IS NULL`. The query is ordered by `id` and limited to
   `chunk_size`, so this migration does not load all existing database rows
   into memory.
2. Lines 77-81 query whether any candidate content hash already exists.
   `bindparam(..., expanding=True)` lets SQLAlchemy expand a Python list into
   an `IN (...)` expression safely.
3. Lines 82-86 update a legacy row only if it is still keyless.
4. Lines 88-92 repeat the migration until no keyless rows remain.
5. Line 94 hashes the old row values using the same field order and key helper
   used for new CSV records.
6. Lines 95-99 collect hashes already present in the database. This avoids
   assigning one unique key to multiple identical legacy rows.
7. Lines 100-106 keep the first identical row under its content hash. Other
   already-existing duplicates receive a unique `legacy:<id>` key. They are
   retained rather than deleted, so this migration does not destroy history
   or existing vectors.
8. Lines 108-109 update the chunk in a transaction.

This migration means the first new ingestion run can match old rows rather
than immediately inserting another copy. Existing duplicate rows from earlier
runs are not removed; subsequent reruns do not add more copies.

### 3.5 Input setup and schema migration (lines 112-148)

| Current line(s) | Before | New behavior |
|---|---|---|
| 112-114 | `ingest_data()` did not accept a chunk-size setting. | `ingest_data(chunk_size=1000)` is configurable, and non-positive values raise a clear `ValueError`. |
| 116-131 | The old script loaded `.env`, located files, checked `POSTGRESDB_URI`, normalized PostgreSQL driver URLs, and created an engine. | These behaviors remain. The path calculation is concise but still anchored to the script's location. |
| 133-134 | The old script immediately read all rows. | A header-only read (`nrows=0`) checks the CSV schema before the database import starts. |
| 135 | No stable column order was defined. | `input_columns` uses required columns followed by every supported date field. Missing optional columns are represented as NULL values. This keeps keys consistent across rows and makes the schema explicit. |
| 137-145 | The original executed `schema.sql` but did not upgrade an existing table with new columns. | The schema is executed, then `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` supports databases created before `source_key` and date columns were added. A unique index enforces one canonical content key. |
| 147-148 | No key migration was performed. | SQLAlchemy reflects the table, then existing keyless rows are backfilled in bounded chunks before CSV processing. |

The SQL table and index setup are inside `engine.begin()`, so those changes
are committed together. Existing table creation is idempotent because the
schema and the `ALTER`/index statements use `IF NOT EXISTS`.

### 3.6 Chunked CSV read, normalization, and upsert (lines 149-181)

The old full-file read and append:

```python
df = pd.read_csv(csv_path)
df = df.where(pd.notnull(df), None)
df.to_sql("patient_encounters", engine, if_exists="append", index=False)
```

The new processing loop is:

```python
for frame in pd.read_csv(csv_path, chunksize=chunk_size, dtype=str):
    ...
    statement = insert(table).values(records)
    statement = statement.on_conflict_do_update(...)
    with engine.begin() as conn:
        conn.execute(statement)
```

Line by line:

1. Line 150 streams one DataFrame of at most `chunk_size` rows instead of
   retaining the whole CSV.
2. Line 151 creates a dictionary for the current chunk, keyed by source hash.
   Exact duplicate rows within that chunk collapse to one database operation.
3. Line 152 reindexes by the declared field list. This means CSV order is not
   relied on, and missing optional date fields become missing values.
4. Lines 153-156 map each input row to named fields and normalize blanks and
   pandas NA values to `None`, which becomes SQL NULL.
5. Lines 157-159 convert the three integer columns to Python `int` values.
   Invalid numeric data fails explicitly rather than being silently
   mis-stored.
6. Lines 160-162 parse supplied optional date values as datetimes. Parse
   errors are not swallowed.
7. Lines 163-164 build the source key from normalized values and deduplicate
   identical records within the chunk.
8. Lines 166-168 skip an empty chunk.
9. Lines 170-174 build a PostgreSQL insert with
   `ON CONFLICT (source_key) DO UPDATE`. A matching source row updates its
   source data; a new source row is inserted.
10. The update set intentionally includes the source columns, not
    `clinical_embedding`. Re-ingesting unchanged source content therefore
    does not clear an already-computed vector.
11. Lines 175-176 execute and commit each chunk independently. If a later
    chunk fails, earlier chunks remain committed and a rerun can safely
    revisit them.
12. Lines 178-181 report progress and completion.

### 3.7 Command-line interface (lines 184-188)

The old script always called `ingest_data()` with fixed behavior. The new
`argparse` option:

```text
python scripts/ingest_data.py --chunk-size 500
```

lets an operator reduce or increase the number of CSV rows per read/upsert.
The default is 1,000.

## 4. Embedding changes, line by line

Line references below point to the current
[`scripts/generate_embeddings.py`](../scripts/generate_embeddings.py).

### 4.1 Configuration and retrieval fields (lines 1-35)

| Current line(s) | Before | New code and reason |
|---|---|---|
| 1-8 | The old script imported OS, SQLAlchemy, dotenv, SentenceTransformer, and tqdm. | `argparse` exposes runtime configuration. Existing database/model/progress dependencies remain. |
| 11 | The model name was embedded directly in the constructor. | `DEFAULT_MODEL` names the existing BioClinical ModernBERT model in one place. |
| 12 | No date selection existed. | `DATE_FIELDS` lists date column names to include if present in the table. The ingestion schema currently provides four; two additional common names are recognized if an external schema supplies them. |
| 13-35 | The old query selected only admission type, drug, test, severity, description, and comments. | `RETRIEVAL_FIELDS` defines stable labels and additional retrieval context: admission/discharge locations, drug strength, dose, dose unit, route, event/care unit, order fields, specimen, organism/antibiotic, diagnosis, severity, mortality, and comments. |

### 4.2 Retrieval text builder (lines 38-49)

New code:

```python
def build_clinical_text(row, date_fields=()):
    components = [
        f"{label}: {row[field]}"
        for field, label in RETRIEVAL_FIELDS
        if row.get(field) not in (None, "")
    ]
    components.extend(
        f"{field}: {row[field]}"
        for field in date_fields
        if row.get(field) not in (None, "")
    )
    return " | ".join(components)
```

1. The helper accepts a database row and the subset of date fields that
   actually exist.
2. Each configured field becomes a labeled phrase, for example
   `Dose: 5 | Dose unit: mg | Route: oral`.
3. Missing values are omitted rather than turned into strings like `"None"`.
4. Available date values are included as labeled components.
5. Joining with `" | "` creates a single consistent input string for the
   embedding model.

The checked-in CSV header contains no dates. The schema and ingestion path now
accept optional dates, and the embedding code uses them when populated. With
the current CSV, those date components will be absent.

### 4.3 Function configuration and database setup (lines 52-83)

| Current line(s) | Explanation |
|---|---|
| 52 | `model_name`, `model_version`, `batch_size`, and `limit` are function parameters. The default processes all eligible rows; `limit` is optional. |
| 53-56 | Invalid batch sizes and non-positive explicit limits fail early with clear errors. |
| 58-66 | dotenv loading and PostgreSQL URL normalization retain the previous connection approach. The missing-URI error remains explicit. |
| 68-70 | The script adds `embedding_model` and `embedding_model_version` columns when absent. Existing installations are upgraded without requiring manual column SQL. |
| 71-81 | It inspects the active schema's table columns. This allows date selection to be based on actual database columns instead of assuming every optional field exists. |
| 83 | The date field list is reduced to columns found in that inspection. |

### 4.4 Model and deterministic selection (lines 85-106)

The old query used `WHERE clinical_embedding IS NULL LIMIT :batch_size`, without
an `ORDER BY`, and the script permanently skipped rows with any existing
vector.

The new query:

```sql
WHERE clinical_embedding IS NULL
   OR embedding_model IS DISTINCT FROM :model_name
   OR embedding_model_version IS DISTINCT FROM :model_version
ORDER BY id ASC
LIMIT :batch_size
```

1. Lines 85-86 load the configured model and requested revision.
2. Lines 87-88 preserve the 768-dimension check required by the database's
   `vector(768)` type.
3. Lines 90-99 build a stable select list and query only work that needs
   generating: no vector, different model, or different model revision.
4. `ORDER BY id ASC` gives the work a deterministic order across runs.
5. The optional limit is applied by the loop in addition to the per-query
   batch limit; it is no longer a hardcoded global cap.
6. Lines 100-106 update the vector and both metadata values together for each
   row. The explicit `CAST(... AS vector(768))` matches the database type.

The original model name is still the default, but both name and requested
revision are now saved per row. Use an immutable revision (for example a
commit hash) when repeatable model contents are important; the default
revision string `"main"` is a moving reference.

### 4.5 Resumable batch loop (lines 108-141)

1. Line 108 initializes a processed-row count.
2. Line 109 creates a progress bar whose total is the optional run limit. If
   no limit is passed, tqdm uses an unknown total.
3. Line 110 repeats until the configured limit is met, or indefinitely until
   the query returns no eligible rows.
4. Line 111 chooses the smaller of the configured batch size and the
   remaining row limit.
5. Lines 112-120 fetch one batch and close the read connection before doing
   model inference.
6. Lines 121-122 stop cleanly when there is no more work.
7. Line 124 formats each row with `build_clinical_text`.
8. Line 125 calls `model.encode` on the batch and passes the configured batch
   size to the model.
9. Lines 126-134 pair each vector with its row ID and model metadata.
10. Lines 135-136 persist the entire update batch in a transaction. This
    creates a commit boundary after each batch rather than holding a database
    transaction open during all inference.
11. Lines 138-139 advance progress only after the database batch succeeds.
12. Line 141 reports the processed count.

If model inference or a later database write fails, already-committed batches
remain stored. A subsequent run selects only rows that are still missing an
embedding or have stale model metadata, which is the basis for resumability.

### 4.6 Command-line and environment configuration (lines 144-157)

The old script had no CLI options and fixed `batch_size = 2` and
`demo_limit = 100`. The new interface supports:

```text
python scripts/generate_embeddings.py \
  --model NeuML/bioclinical-modernbert-base-embeddings \
  --model-version <revision-or-commit> \
  --batch-size 64 \
  --limit 1000
```

`--model` and `--model-version` can also come from `EMBEDDING_MODEL` and
`EMBEDDING_MODEL_VERSION`; batch size defaults to 64 and limit defaults to
unlimited. The `if __name__ == "__main__"` block parses these settings and
passes them into the testable function.

## 5. Database schema changes

[`src/db/schema.sql`](../src/db/schema.sql) now has five columns after the
previous 31 source columns:

| Column | Purpose |
|---|---|
| `source_key TEXT` | Content hash used to match source rows across ingestion runs. The ingestion script creates a unique index on this field. |
| `admittime TIMESTAMP` | Optional admission date/time. |
| `dischtime TIMESTAMP` | Optional discharge date/time. |
| `starttime TIMESTAMP` | Optional event/order start date/time. |
| `stoptime TIMESTAMP` | Optional event/order end date/time. |

The `CREATE TABLE IF NOT EXISTS` definition only affects a newly created table.
To support existing databases, `ingest_data.py` also issues
`ALTER TABLE ... ADD COLUMN IF NOT EXISTS` for `source_key` and the four dates.
The embedding workflow similarly adds its two metadata fields:

| Column | Purpose |
|---|---|
| `embedding_model TEXT` | Model identifier used to create the vector. |
| `embedding_model_version TEXT` | Requested revision/version used to create the vector. |

`clinical_embedding vector(768)` remains owned by the existing pgvector setup
step (`scripts/apply_vector_schema.py`); run that step before embedding.

## 6. Documentation and tests

### README

`README.md` previously described ingestion as an append and embedding as
limited to 100 rows. Those sections now document chunked validation/upserts,
optional date columns, existing-row key backfill, deterministic embedding
order, model metadata, the optional run limit, and sample configuration
commands.

### Tests

[`tests/test_ingestion_embeddings.py`](../tests/test_ingestion_embeddings.py)
adds four focused tests:

1. Same normalized values produce the same key; changed content produces a
   different key.
2. The CSV schema accepts known optional dates and rejects missing required
   or unknown columns.
3. The legacy migration assigns one content key to the first of duplicate
   old rows and a distinct `legacy:<id>` key to another, so a unique index can
   be maintained without deleting historic data.
4. Retrieval text includes dose, dose unit, route, and a supplied date.

The migration test uses an in-memory SQLite table to exercise the helper's
batching and duplicate-key behavior. It does not replace an integration test
against PostgreSQL.

## 7. Commands and validations, in order

This section records the meaningful shell commands used during implementation
and documentation. Repository searches and file reads were also performed
with the workspace `glob`, `rg`, and `view` tools.

### Initial inspection

1. `git status --short --branch`
   - Confirmed the branch was `main` and the worktree initially had no changes.
2. `glob` searches for `ingest_data.py`, `generate_embeddings.py`, SQL schema,
   README, requirements, and UI files; `rg` searches for embedding/schema
   references.
   - Located the two workflow scripts, database schema, vector setup, API
     retrieval usage, and documentation.
3. Viewed both scripts, the schema, README, `apply_vector_schema.py`, and
   `src/ui/app.py`.
   - Confirmed the existing API already displays dose and route, while the
     source CSV/schema had no date columns.
4. Ran:

   ```bash
   python -c "from pathlib import Path; p=Path('data/MIMIC_IV_Trasncript.csv'); print(p.stat().st_size); print(p.open(encoding='utf-8-sig').readline().rstrip())"
   ```

   - Found a file size of 73,568,098 bytes and the 31-column header. The
     header had no date columns.

### Implementation validation

5. Ran:

   ```bash
   python -m py_compile scripts/ingest_data.py scripts/generate_embeddings.py
   ```

   - Passed; both scripts were syntactically valid.
6. Ran:

   ```bash
   git diff --check && git diff --stat && git --no-pager diff
   ```

   - Whitespace validation passed. The full diff output exceeded the tool's
     display size and was saved to a temporary output file for inspection.
7. Checked installed packages with a short Python import/version command.
   - pandas 3.0.5 and SQLAlchemy 2.0.54 were available; SentenceTransformers
     imported successfully.
8. Ran helper checks for source-key repeatability, required-column
   validation, and retrieval text containing dose, dose unit, route, and a
   date.
   - Passed.
9. A first attempt to combine multiline negative-schema checks into
   `python -c` failed with a `SyntaxError` because literal newline escapes
   were passed incorrectly by the shell command. No source was changed by
   that failed test command.
10. Re-ran the negative and positive helper checks with a Python heredoc.
    - Passed. Missing and unknown columns raised the expected validation
      errors; optional date columns were accepted.
11. Read the actual CSV using `pandas.read_csv(..., chunksize=5000, dtype=str)`,
    checked its header, and parsed all integer/date fields in every chunk.
    - Passed for all 232,158 rows.
12. Ran a standalone in-memory SQLite check of `backfill_source_keys` with
    duplicate legacy rows.
    - Passed: first duplicate received its source hash and the second received
      `legacy:2`.
13. Added and ran:

    ```bash
    python -m unittest tests/test_ingestion_embeddings.py
    ```

    - Passed: 4 tests, 0 failures.
14. Ran:

    ```bash
    python -m py_compile scripts/ingest_data.py scripts/generate_embeddings.py tests/test_ingestion_embeddings.py \
      && git diff --check \
      && git status --short
    ```

    - Passed compilation and whitespace checks; the expected implementation
      files and test directory were listed as modified/untracked.

### Documentation task review

15. Re-ran `git status --short --branch`, `git diff --stat`, and
    `git diff --check` to verify the implementation state before writing this
    guide.
16. Used `git show HEAD:scripts/ingest_data.py` and
    `git show HEAD:scripts/generate_embeddings.py` to recover the exact
    pre-change versions for the before/after explanations.
17. Used `nl -ba` on the new scripts/tests and reviewed the README/schema diff
    to make the line references and descriptions match the current code.

## 8. Operational caveats and boundaries

- The workflows were not run against a live PostgreSQL server in this
  environment. Database behavior was checked via code review and the legacy
  key helper was exercised with SQLite; PostgreSQL-specific upsert execution
  still merits a deployment/integration test.
- The embedding model was not run to generate real vectors during validation.
  The helper and code paths were tested, but not GPU/CPU inference or remote
  model revision resolution.
- The checked-in CSV has no dates. Optional dates are persisted and embedded
  only when a source CSV supplies them. With the current file, those fields
  remain NULL and cannot add temporal signal.
- Historical duplicate rows are not deleted. The backfill prevents a new
  ingestion run from adding another copy for a content key, but it preserves
  prior records and their possible vectors.
- The content key identifies normalized row content. If a source row changes,
  the new content has a new hash. The current source file has no independent
  per-event identifier that would make it safe to infer that a changed row
  should overwrite a particular old row.
- `main` is a moving model revision. For reproducible embedding generations,
  pass `--model-version` with an immutable model commit.

## Appendix A. Complete original ingestion script

This is the original `scripts/ingest_data.py` content from `HEAD`, before the
changes documented above:

```python
import os
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from dotenv import load_dotenv
from pathlib import Path

def ingest_data():
    # Load environment variables
    load_dotenv()

    # 1. Dynamically resolve project root based on this script's location
    script_dir = Path(__file__).resolve().parent       # .../live-FDE-2/scripts
    project_root = script_dir.parent                   # .../live-FDE-2

    # 2. Build absolute paths to data and schema
    csv_path = project_root / 'data' / 'MIMIC_IV_Trasncript.csv'
    schema_path = project_root / 'src' / 'db' / 'schema.sql'

    # Verify the file actually exists before trying to read it
    if not csv_path.exists():
        raise FileNotFoundError(f"CRITICAL: Could not find dataset at {csv_path}")

    # db_url = f"postgresql://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    db_url = os.getenv('POSTGRESDB_URI')
    if not db_url:
        raise ValueError("POSTGRESDB_URI is not set; configure it in the environment or .env file.")

    url = make_url(db_url)
    if url.drivername in ('postgres', 'postgresql'):
        url = url.set(drivername='postgresql+psycopg')
    engine = create_engine(url)

    print(f"Executing schema setup from:\n  {schema_path}")
    with engine.begin() as conn:
        with open(schema_path, 'r') as file:
            conn.execute(text(file.read()))

    print(f"Loading clinical data from:\n  {csv_path}")
    df = pd.read_csv(csv_path)
    # Replace NaN/NaT with None so SQLAlchemy inserts SQL NULLs instead of breaking
    df = df.where(pd.notnull(df), None)

    print(f"Ingesting {len(df)} records into remote PostgreSQL instance...")
    df.to_sql('patient_encounters', engine, if_exists='append', index=False)

    print("Baseline legacy data ingestion complete.")

if __name__ == "__main__":
    ingest_data()
```

## Appendix B. Complete original embedding script

This is the original `scripts/generate_embeddings.py` content from `HEAD`,
before the changes documented above:

```python
import os
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def generate_and_store_embeddings():
    load_dotenv()

    # db_url = os.getenv('POSTGRESDB_URI')
    db_url = os.getenv('POSTGRESDB_URI')
    if not db_url:
        raise ValueError("POSTGRESDB_URI is not set; configure it in the environment or .env file.")

    url = make_url(db_url)
    if url.drivername in ('postgres', 'postgresql'):
        url = url.set(drivername='postgresql+psycopg')
    engine = create_engine(url)

    # 1. Load the BioClinical ModernBERT embedding model
    print("Loading local BioClinical ModernBERT model...")
    model = SentenceTransformer('NeuML/bioclinical-modernbert-base-embeddings')

    # Guardrail: Programmatically verify the output dimension is 768
    if model.get_sentence_embedding_dimension() != 768:
        raise ValueError("CRITICAL DIMENSION MISMATCH: Model output does not match database vector(768).")

    # Increase batch size for network efficiency
    batch_size = 2
    # For a demo, 10,000 records is perfect to prove scale without waiting hours
    demo_limit = 100

    with engine.begin() as conn:
        print(f"Generating batched embeddings for up to {demo_limit} patient records...")

        with tqdm(total=demo_limit, desc="Vectorizing PHI", unit="rows") as pbar:
            processed = 0

            while processed < demo_limit:
                # Fetch a batch of records
                select_query = text("""
                    SELECT id, admission_type, drug, test_name, drg_severity, description, comments
                    FROM patient_encounters
                    WHERE clinical_embedding IS NULL
                    LIMIT :batch_size
                """)
                batch = conn.execute(select_query, {"batch_size": batch_size}).mappings().fetchall()

                if not batch:
                    break # No more NULL records

                # print("batch", batch)

                # 1. Extract strings into a single list for parallel processing
                clinical_texts = []
                ids = []
                for row in batch:
                    components = []
                    if row['admission_type']: components.append(f"Admission: {row['admission_type']}")
                    if row['drug']: components.append(f"Prescribed: {row['drug']}")
                    if row['test_name']: components.append(f"Lab Test: {row['test_name']}")
                    if row['drg_severity']: components.append(f"Severity Level: {row['drg_severity']}")
                    if row['description']: components.append(f"Diagnosis: {row['description']}")
                    if row['comments']: components.append(f"Notes: {row['comments'][:250]}") # comments truncated to 250 characters

                    clinical_texts.append(" | ".join(components))
                    ids.append(row['id'])

                    # print("clinical_texts", clinical_texts)
                    # print("ids", ids)

                # 2. BATCHED ENCODING: Feed the entire list to the model at once!
                # This engages PyTorch's parallel processing.
                embeddings = model.encode(clinical_texts, batch_size=batch_size).tolist() #.tolist() call converts NumPy arrays to ordinary Python lists

                # print("embeddings", embeddings)

                # 3. Prepare BULK update parameters
                update_params = [
                    {"id": record_id, "embedding": str(emb)}
                    for record_id, emb in zip(ids, embeddings)
                ]

                # 4. BULK UPDATE: execute all 250 rows in a single network round-trip
                update_query = text("""
                    UPDATE patient_encounters
                    SET clinical_embedding = :embedding
                    WHERE id = :id
                """)
                conn.execute(update_query, update_params)

                processed += len(batch)
                pbar.update(len(batch))

    print("\nComplete: Clinical records are vectorized and ready for hybrid search.")

if __name__ == "__main__":
    generate_and_store_embeddings()
```
