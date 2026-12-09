import os
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from dotenv import load_dotenv

def verify_ingestion():
    # Load environment variables
    load_dotenv()
    
    db_url = os.getenv('POSTGRESDB_URI')
    if not db_url:
        raise ValueError("POSTGRESDB_URI is not set; configure it in the environment or .env file.")

    url = make_url(db_url)
    if url.drivername in ('postgres', 'postgresql'):
        url = url.set(drivername='postgresql+psycopg')
    engine = create_engine(url)
    
    print("Verifying Data Integrity in PostgreSQL...\n")
    
    with engine.connect() as conn:
        # 1. Check Total Row Count
        count_result = conn.execute(text("SELECT COUNT(*) FROM patient_encounters")).scalar()
        print(f"Total records found: {count_result}")
        
        if count_result == 0:
            print("Warning: Table is empty. Ingestion may have failed.")
            return
            
        # 2. Retrieve a Sample of Critical Clinical Columns
        # We select specific columns so the terminal output is readable
        print("\nFetching sample clinical records...")
        query = text("""
            SELECT 
                subject_id, 
                admission_type, 
                drug, 
                drg_severity 
            FROM patient_encounters 
            WHERE drug IS NOT NULL
            LIMIT 5
        """)
        
        # Use Pandas for clean terminal formatting
        sample_df = pd.read_sql(query, conn)
        
        print("-" * 65)
        print(sample_df.to_string(index=False))
        print("-" * 65)
        print("\nVerification complete. Legacy database state is confirmed.")

if __name__ == "__main__":
    verify_ingestion()