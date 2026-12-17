import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import MetaData, Table, bindparam, create_engine, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import make_url


DATA_COLUMNS = (
    "subject_id",
    "hadm_id",
    "admission_type",
    "admission_location",
    "discharge_location",
    "insurance",
    "marital_status",
    "race",
    "gender",
    "anchor_age",
    "drug",
    "formulary_drug_cd",
    "prod_strength",
    "dose_val_rx",
    "dose_unit_rx",
    "form_unit_disp",
    "route",
    "eventtype",
    "careunit",
    "order_type",
    "order_subtype",
    "transaction_type",
    "spec_type_desc",
    "test_name",
    "org_name",
    "ab_name",
    "comments",
    "drg_type",
    "description",
    "drg_severity",
    "drg_mortality",
)
DATE_COLUMNS = ("admittime", "dischtime", "starttime", "stoptime")
INTEGER_COLUMNS = {"subject_id", "hadm_id", "anchor_age"}


def source_key(values):
    normalized = [None if pd.isna(value) or value == "" else str(value) for value in values]
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_columns(columns):
    missing = sorted(set(DATA_COLUMNS) - set(columns))
    unexpected = sorted(set(columns) - set(DATA_COLUMNS) - set(DATE_COLUMNS))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing columns: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected columns: {', '.join(unexpected)}")
        raise ValueError(f"CSV schema does not match patient_encounters ({'; '.join(details)}).")


def backfill_source_keys(engine, columns, chunk_size):
    select_query = text(f"""
        SELECT id, {", ".join(columns)}
        FROM patient_encounters
        WHERE source_key IS NULL
        ORDER BY id ASC
        LIMIT :batch_size
    """)
    existing_keys_query = text("""
        SELECT source_key
        FROM patient_encounters
        WHERE source_key IN :source_keys
    """).bindparams(bindparam("source_keys", expanding=True))
    update_query = text("""
        UPDATE patient_encounters
        SET source_key = :source_key
        WHERE id = :id AND source_key IS NULL
    """)

    while True:
        with engine.connect() as conn:
            rows = conn.execute(select_query, {"batch_size": chunk_size}).mappings().fetchall()
            if not rows:
                break

            keys_by_id = {row["id"]: source_key(row[column] for column in columns) for row in rows}
            existing_keys = set(conn.execute(
                existing_keys_query,
                {"source_keys": list(set(keys_by_id.values()))},
            ).scalars())
            assigned_keys = set(existing_keys)
            updates = []
            for row in rows:
                key = keys_by_id[row["id"]]
                if key in assigned_keys:
                    key = f"legacy:{row['id']}"
                assigned_keys.add(key)
                updates.append({"id": row["id"], "source_key": key})

        with engine.begin() as conn:
            conn.execute(update_query, updates)


def ingest_data(chunk_size=1000):
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")

    load_dotenv()

    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "MIMIC_IV_Trasncript.csv"
    schema_path = project_root / "src" / "db" / "schema.sql"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find dataset at {csv_path}")

    db_url = os.getenv("POSTGRESDB_URI")
    if not db_url:
        raise ValueError("POSTGRESDB_URI is not set; configure it in the environment or .env file.")

    url = make_url(db_url)
    if url.drivername in ("postgres", "postgresql"):
        url = url.set(drivername="postgresql+psycopg")
    engine = create_engine(url)

    header = pd.read_csv(csv_path, nrows=0)
    validate_columns(header.columns)
    input_columns = (*DATA_COLUMNS, *DATE_COLUMNS)

    with engine.begin() as conn:
        conn.execute(text(schema_path.read_text()))
        conn.execute(text("ALTER TABLE patient_encounters ADD COLUMN IF NOT EXISTS source_key TEXT"))
        for column in DATE_COLUMNS:
            conn.execute(text(f"ALTER TABLE patient_encounters ADD COLUMN IF NOT EXISTS {column} TIMESTAMP"))
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_patient_encounters_source_key "
            "ON patient_encounters (source_key)"
        ))

    table = Table("patient_encounters", MetaData(), autoload_with=engine)
    backfill_source_keys(engine, input_columns, chunk_size)
    inserted_or_updated = 0
    for frame in pd.read_csv(csv_path, chunksize=chunk_size, dtype=str):
        records_by_key = {}
        for values in frame.reindex(columns=list(input_columns)).itertuples(index=False, name=None):
            record = {
                column: None if pd.isna(value) or value == "" else value
                for column, value in zip(input_columns, values)
            }
            for column in INTEGER_COLUMNS.intersection(record):
                if record[column] is not None:
                    record[column] = int(record[column])
            for column in DATE_COLUMNS:
                if record[column] is not None:
                    record[column] = pd.to_datetime(record[column], errors="raise").to_pydatetime()
            record["source_key"] = source_key(record[column] for column in input_columns)
            records_by_key[record["source_key"]] = record

        records = list(records_by_key.values())
        if not records:
            continue

        statement = insert(table).values(records)
        statement = statement.on_conflict_do_update(
            index_elements=[table.c.source_key],
            set_={column: getattr(statement.excluded, column) for column in input_columns},
        )
        with engine.begin() as conn:
            conn.execute(statement)

        inserted_or_updated += len(records)
        print(f"Processed {inserted_or_updated} rows...")

    print(f"Ingestion complete: processed {inserted_or_updated} CSV rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load the clinical CSV in idempotent chunks.")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Rows per database upsert batch.")
    args = parser.parse_args()
    ingest_data(chunk_size=args.chunk_size)
