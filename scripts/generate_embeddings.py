import argparse
import os

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from tqdm import tqdm


DEFAULT_MODEL = "NeuML/bioclinical-modernbert-base-embeddings"
DATE_FIELDS = ("admittime", "dischtime", "starttime", "stoptime", "startdate", "enddate")
RETRIEVAL_FIELDS = (
    ("admission_type", "Admission"),
    ("admission_location", "Admission location"),
    ("discharge_location", "Discharge location"),
    ("drug", "Medication"),
    ("prod_strength", "Product strength"),
    ("dose_val_rx", "Dose"),
    ("dose_unit_rx", "Dose unit"),
    ("route", "Route"),
    ("eventtype", "Event"),
    ("careunit", "Care unit"),
    ("order_type", "Order type"),
    ("order_subtype", "Order subtype"),
    ("transaction_type", "Transaction"),
    ("spec_type_desc", "Specimen"),
    ("test_name", "Test"),
    ("org_name", "Organism"),
    ("ab_name", "Antibiotic"),
    ("description", "Diagnosis"),
    ("drg_severity", "Severity"),
    ("drg_mortality", "Mortality"),
    ("comments", "Notes"),
)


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


def generate_and_store_embeddings(model_name=DEFAULT_MODEL, model_version="main", batch_size=64, limit=None):
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be greater than zero when provided.")

    load_dotenv()
    db_url = os.getenv("POSTGRESDB_URI")
    if not db_url:
        raise ValueError("POSTGRESDB_URI is not set; configure it in the environment or .env file.")

    url = make_url(db_url)
    if url.drivername in ("postgres", "postgresql"):
        url = url.set(drivername="postgresql+psycopg")
    engine = create_engine(url)

    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE patient_encounters ADD COLUMN IF NOT EXISTS embedding_model TEXT"))
        conn.execute(text("ALTER TABLE patient_encounters ADD COLUMN IF NOT EXISTS embedding_model_version TEXT"))
        available_columns = {
            row[0]
            for row in conn.execute(
                text("""
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'patient_encounters'
                """)
            )
        }

    date_fields = tuple(field for field in DATE_FIELDS if field in available_columns)

    print(f"Loading embedding model {model_name} (version {model_version})...")
    model = SentenceTransformer(model_name, revision=model_version)
    if model.get_sentence_embedding_dimension() != 768:
        raise ValueError("Model output does not match the database vector(768) column.")

    select_fields = ["id", *dict.fromkeys(field for field, _ in RETRIEVAL_FIELDS), *date_fields]
    query = text(f"""
        SELECT {", ".join(select_fields)}
        FROM patient_encounters
        WHERE clinical_embedding IS NULL
           OR embedding_model IS DISTINCT FROM :model_name
           OR embedding_model_version IS DISTINCT FROM :model_version
        ORDER BY id ASC
        LIMIT :batch_size
    """)
    update_query = text("""
        UPDATE patient_encounters
        SET clinical_embedding = CAST(:embedding AS vector(768)),
            embedding_model = :model_name,
            embedding_model_version = :model_version
        WHERE id = :id
    """)

    processed = 0
    with tqdm(total=limit, desc="Embedding encounters", unit="rows") as progress:
        while limit is None or processed < limit:
            current_batch_size = batch_size if limit is None else min(batch_size, limit - processed)
            with engine.connect() as conn:
                batch = conn.execute(
                    query,
                    {
                        "model_name": model_name,
                        "model_version": model_version,
                        "batch_size": current_batch_size,
                    },
                ).mappings().fetchall()
            if not batch:
                break

            clinical_texts = [build_clinical_text(row, date_fields) for row in batch]
            embeddings = model.encode(clinical_texts, batch_size=batch_size).tolist()
            updates = [
                {
                    "id": row["id"],
                    "embedding": str(embedding),
                    "model_name": model_name,
                    "model_version": model_version,
                }
                for row, embedding in zip(batch, embeddings)
            ]
            with engine.begin() as conn:
                conn.execute(update_query, updates)

            processed += len(batch)
            progress.update(len(batch))

    print(f"Complete: generated or refreshed {processed} encounter embeddings.")


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate resumable, versioned encounter embeddings.")
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL))
    parser.add_argument("--model-version", default=os.getenv("EMBEDDING_MODEL_VERSION", "main"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum rows to process.")
    args = parser.parse_args()
    generate_and_store_embeddings(
        model_name=args.model,
        model_version=args.model_version,
        batch_size=args.batch_size,
        limit=args.limit,
    )
