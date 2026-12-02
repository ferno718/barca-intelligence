
"""
Barca Intelligence
DuckDB Data Warehouse Builder

Loads raw StatsBomb event data into DuckDB.
"""

from pathlib import Path

import duckdb


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PARQUET_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "statsbomb"
    / "match_3888713.parquet"
)

DATABASE_DIR = PROJECT_ROOT / "data" / "processed"
DATABASE_FILE = DATABASE_DIR / "barca_intelligence.duckdb"


def build_warehouse():
    print("\n" + "=" * 65)
    print("BARCA INTELLIGENCE - DUCKDB DATA WAREHOUSE")
    print("=" * 65)

    # Check whether the source file exists
    if not PARQUET_FILE.exists():
        print(f"\nERROR: Parquet file not found: {PARQUET_FILE}")
        return

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    print("\nConnecting to DuckDB...")
    connection = duckdb.connect(str(DATABASE_FILE))

    try:
        print("Loading StatsBomb event data...")

        # Rebuild the table safely whenever this script is run
        connection.execute("""
            CREATE OR REPLACE TABLE raw_events AS
            SELECT
                *,
                3888713 AS match_id,
                'La Liga' AS competition,
                '1973/1974' AS season
            FROM read_parquet(?)
        """, [str(PARQUET_FILE)])

        # Total records
        total_events = connection.execute(
            "SELECT COUNT(*) FROM raw_events"
        ).fetchone()[0]

        # Unique event types
        event_types = connection.execute("""
            SELECT type, COUNT(*) AS event_count
            FROM raw_events
            GROUP BY type
            ORDER BY event_count DESC
            LIMIT 10
        """).df()

        # Teams found in the dataset
        teams = connection.execute("""
            SELECT DISTINCT team
            FROM raw_events
            WHERE team IS NOT NULL
            ORDER BY team
        """).df()

        print("\nWAREHOUSE BUILD SUCCESSFUL")
        print("-" * 65)
        print(f"Database: {DATABASE_FILE}")
        print(f"Table: raw_events")
        print(f"Total event rows: {total_events}")

        print("\nTEAMS FOUND")
        print("-" * 65)
        print(teams.to_string(index=False))

        print("\nTOP EVENT TYPES")
        print("-" * 65)
        print(event_types.to_string(index=False))

        print("\n" + "=" * 65)
        print("DUCKDB WAREHOUSE READY")
        print("=" * 65)

    finally:
        connection.close()


if __name__ == "__main__":
    build_warehouse()