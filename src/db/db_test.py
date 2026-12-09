import os
import psycopg2

from dotenv import load_dotenv
load_dotenv()

def main():
    db_url = os.environ["POSTGRESDB_URI"]

    with psycopg2.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT VERSION()")
            version = cur.fetchone()[0]
            print(version)


if __name__ == "__main__":
    main()