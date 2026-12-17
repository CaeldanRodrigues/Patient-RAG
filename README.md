# Patient-RAG

Patient-RAG is a local clinical retrieval-augmented generation (RAG) demo that combines PostgreSQL + pgvector, a 768-dimensional BioClinical embedding model, Microsoft Presidio PII redaction, and NeMo Guardrails with a Streamlit chat interface.

The application retrieves encounter records for a selected patient, redacts sensitive text before sending it to an LLM, and blocks prompts that request medical diagnoses or medication recommendations.

> **Medical disclaimer:** This project is for software demonstration and education only. It does not provide medical advice and must not be used for diagnosis or treatment decisions. Always consult a qualified clinician.

## Features

- Patient-scoped semantic search over PostgreSQL encounter records
- Local `NeuML/bioclinical-modernbert-base-embeddings` embeddings
- pgvector similarity search using the 768-dimensional `clinical_embedding` column
- Presidio-based redaction of names, phone numbers, email addresses, SSNs, locations, organizations, and dates
- NeMo Guardrails for refusing medication and diagnosis requests
- FastAPI endpoints for chat, patient selection, and a mock clinical query
- Streamlit interface with patient selection and chat history
- Dataset ingestion and database verification scripts

## Architecture

```text
Streamlit UI
    |
    | POST /api/v1/chat
    v
FastAPI
    |
    +--> BioClinical embedding model
    |
    +--> PostgreSQL + pgvector
    |      retrieve the five closest records for the selected patient
    |
    +--> Presidio PII redaction
    |
    +--> NeMo Guardrails
           |
           +--> OpenAI-compatible LLM endpoint
```

## Requirements

- Python 3.12
- PostgreSQL with the `pgvector` extension enabled
- Python 3 development tools
- An OpenAI-compatible API key and base URL
- At least several GB of disk space and memory for the embedding model and Presidio spaCy model

The project is designed for a PostgreSQL database accessible by SQLAlchemy. A local PostgreSQL instance or a hosted PostgreSQL service can be used.

## Project Structure

```text
Patient-RAG/
├── src/
│   ├── api/main.py                 # FastAPI application
│   ├── db/schema.sql               # patient_encounters table
│   ├── guardrails/                 # NeMo Guardrails config and flows
│   ├── pii_redaction/              # Presidio PII redaction service
│   └── ui/app.py                   # Streamlit application
├── scripts/
│   ├── ingest_data.py              # Load the CSV and create the table
│   ├── apply_vector_schema.py      # Add the pgvector column
│   ├── generate_embeddings.py      # Generate record embeddings
│   ├── test_vector_search.py       # Test semantic similarity search
│   ├── test_guardrails.py          # Test allowed/refused prompts
│   └── verify_ingested_data.py     # Verify database row counts and samples
├── data/
│   └── MIMIC_IV_Trasncript.csv     # MIMIC-IV transcript dataset
├── .env.example
└── requirements.txt
```

## Setup

Run the commands below from the repository root.

### 1. Create a virtual environment

On Ubuntu/Debian, install the matching `venv` package first if Python reports that
`ensurepip` is not available:

```bash
sudo apt update
sudo apt install python3.12-venv
```

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If environment creation failed partway through, rerun it with `--clear` to
rebuild the incomplete `.venv`:

```bash
python3.12 -m venv --clear .venv
```

The large spaCy model is included in `requirements.txt` and may take several minutes to download.

### 2. Configure environment variables

Copy the example file:

```bash
cp .env.example .env
```

Set the values in `.env`:

```dotenv
POSTGRESDB_URI=postgresql://USER:PASSWORD@HOST:5432/DATABASE
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_API_BASE=https://generativelanguage.googleapis.com/v1beta/openai/
```

`POSTGRESDB_URI` accepts normal PostgreSQL SQLAlchemy connection URLs. The PostgreSQL URL may use `postgresql://` or `postgres://`; the application converts it to the `psycopg` driver.

The default NeMo Guardrails configuration uses `gemini-4-neon` through an OpenAI-compatible endpoint. Replace that model name in `src/guardrails/config.yml` if your provider uses a different model identifier.

### 3. Enable pgvector

Create the PostgreSQL extension with a database role that has sufficient privileges:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

If `CREATE EXTENSION` is managed by a database administrator, ask them to enable the `vector` extension in the target database.

### 4. Ingest the dataset

Place the cleaned MIMIC-IV transcript CSV at:

```text
data/MIMIC_IV_Trasncript.csv
```

The dataset is [available on Kaggle](https://www.kaggle.com/datasets/isaacritharson/mimic-iv-cleaned-medical-transcripts).

Then create the table and ingest the CSV in chunks:

```bash
python scripts/ingest_data.py
```

The ingestion script validates the CSV columns against the database schema, reads 1,000 rows at a time, and upserts records using a SHA-256 source key derived from their contents. On upgrade, existing rows without source keys are backfilled before importing, so reruns do not append another copy of already-ingested source rows. Adjust the chunk size with `--chunk-size`; the optional `admittime`, `dischtime`, `starttime`, and `stoptime` columns are accepted when present.

### 5. Add the vector column
https://aiven.io/docs/products/postgresql/howto/use-pgvector

```sql
CREATE EXTENSION vector;
```

```bash
python scripts/apply_vector_schema.py
```

This adds:

```sql
ALTER TABLE patient_encounters
ADD COLUMN IF NOT EXISTS clinical_embedding vector(768);
```

### 6. Generate embeddings

```bash
python scripts/generate_embeddings.py
```

The script processes every encounter needing an embedding, in ascending `id` order, and saves each batch so interrupted runs can resume. It includes medication dose, dose unit, route, and available admission/order date fields in the retrieval text. The model name and requested revision are stored with each vector; rows are regenerated if either changes. Configure model, revision, batch size, and an optional row limit with:

```bash
python scripts/generate_embeddings.py \
  --model NeuML/bioclinical-modernbert-base-embeddings \
  --model-version main \
  --batch-size 64
```

Use an immutable model revision (such as a repository commit hash) for reproducible embeddings. `--limit` can cap a run without preventing later runs from resuming the remaining rows.

## Running the Application

Start the API first:

```bash
uvicorn src.api.main:app --reload
```

The API starts on `http://localhost:8000`.

In a second terminal, with the virtual environment activated, start Streamlit:

```bash
streamlit run src/ui/app.py
```

Open `http://localhost:8501`, select a patient in the sidebar, and enter a clinical history question.

The application loads the embedding model and Presidio/NeMo middleware at API startup, so the first `/api/v1/chat` request may be slower.

## API

Interactive documentation is available at `http://localhost:8000/docs`.

### Patient-scoped chat

```http
POST /api/v1/chat
Content-Type: application/json
```

```json
{
  "patient_id": "12345",
  "messages": [
    {
      "role": "user",
      "content": "What medication was prescribed for this patient?"
    }
  ]
}
```

The API embeds the latest question, searches for the five nearest records belonging to `patient_id`, redacts PII from that context, and sends the redacted prompt through NeMo Guardrails.

### List embedded patients

```http
GET /api/v1/patients
```

Returns the distinct patient IDs that have at least one record with a `clinical_embedding`.

### Mock clinical query

```http
POST /api/v1/clinical-query
Content-Type: application/json
```

```json
{
  "patient_id": "12345",
  "prompt": "What was the patient's last recorded medication?"
}
```

This endpoint uses a fixed demo context rather than querying the database. Use `/api/v1/chat` for the production retrieval path.

## Utility Scripts

With `.env` configured, run:

```bash
# Verify database connectivity
python src/db/db_test.py

# Verify ingested row counts and sample records
python scripts/verify_ingested_data.py

# Test pgvector semantic search
python scripts/test_vector_search.py

# Test allowed and refused guardrail prompts
python scripts/test_guardrails.py

# Test the Presidio redactor with a synthetic example
python -m src.pii_redaction.presidio_service
```

## Privacy and Safety

- Presidio redacts PII from retrieved database context before LLM generation.
- The patient ID is used to scope database retrieval.
- NeMo Guardrails includes an explicit flow that refuses diagnosis and medication advice prompts.
- The Streamlit response adds a non-diagnostic disclaimer.
- This is an application-level demonstration; it does not constitute a complete HIPAA, security, or privacy compliance program.
- Do not use real protected health information without appropriate authorization and safeguards.

## Dataset

The sample data is based on a cleaned MIMIC-IV transcript dataset:

- [MIMIC-IV Cleaned Medical Transcripts - Kaggle](https://www.kaggle.com/datasets/isaacritharson/mimic-iv-cleaned-medical-transcripts)

Use the dataset only under the terms of its source and applicable data-use agreements.
