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