import unittest

from sqlalchemy import create_engine, text

from scripts.generate_embeddings import build_clinical_text
from scripts.ingest_data import (
    DATA_COLUMNS,
    DATE_COLUMNS,
    backfill_source_keys,
    source_key,
    validate_columns,
)


class IngestionWorkflowTests(unittest.TestCase):
    def test_source_key_is_stable_and_content_sensitive(self):
        self.assertEqual(source_key(("drug", None)), source_key(("drug", None)))
        self.assertNotEqual(source_key(("drug", None)), source_key(("drug", "oral")))

    def test_column_validation_accepts_optional_dates_and_rejects_mismatches(self):
        validate_columns((*DATA_COLUMNS, "starttime"))
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_columns(DATA_COLUMNS[1:])
        with self.assertRaisesRegex(ValueError, "unexpected columns"):
            validate_columns((*DATA_COLUMNS, "unknown_field"))

    def test_legacy_rows_receive_unique_keys_for_upserts(self):
        columns = (*DATA_COLUMNS, *DATE_COLUMNS)
        engine = create_engine("sqlite:///:memory:")
        column_definitions = ", ".join(f'"{column}" TEXT' for column in columns)
        with engine.begin() as conn:
            conn.execute(text(
                f"CREATE TABLE patient_encounters "
                f"(id INTEGER PRIMARY KEY, {column_definitions}, source_key TEXT UNIQUE)"
            ))
            conn.execute(text(
                "INSERT INTO patient_encounters (id, drug) VALUES (1, 'drug'), (2, 'drug')"
            ))

        backfill_source_keys(engine, columns, chunk_size=1)

        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT id, source_key FROM patient_encounters ORDER BY id")
            ).all()
        expected_key = source_key("drug" if column == "drug" else None for column in columns)
        self.assertEqual(rows[0][1], expected_key)
        self.assertEqual(rows[1][1], "legacy:2")


class EmbeddingWorkflowTests(unittest.TestCase):
    def test_retrieval_text_includes_dose_route_and_available_dates(self):
        text_value = build_clinical_text(
            {
                "dose_val_rx": "5",
                "dose_unit_rx": "mg",
                "route": "oral",
                "starttime": "2025-01-01",
            },
            ("starttime",),
        )
        self.assertIn("Dose: 5", text_value)
        self.assertIn("Dose unit: mg", text_value)
        self.assertIn("Route: oral", text_value)
        self.assertIn("starttime: 2025-01-01", text_value)


if __name__ == "__main__":
    unittest.main()
