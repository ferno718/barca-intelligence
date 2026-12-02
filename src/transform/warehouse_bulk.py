
"""
BARCA INTELLIGENCE
Multi-Match DuckDB Warehouse Builder
"""

from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "statsbomb"

DATABASE_DIR = PROJECT_ROOT / "data" / "processed"

DATABASE_FILE = DATABASE_DIR / "barca_intelligence.duckdb"

MANIFEST_FILE = RAW_DIR / "matches_manifest.csv"


def build_bulk_warehouse():

    print("\n" + "=" * 70)
    print("BARCA INTELLIGENCE - MULTI-MATCH WAREHOUSE")
    print("=" * 70)

    parquet_files = sorted(
        RAW_DIR.glob("match_*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            "No StatsBomb Parquet files found."
        )

    print(f"\nFound {len(parquet_files)} Parquet files.")

    if MANIFEST_FILE.exists():

        manifest = pd.read_csv(
            MANIFEST_FILE
        )

        manifest["match_id"] = pd.to_numeric(
            manifest["match_id"],
            errors="coerce"
        )

        metadata = manifest.drop_duplicates(
            "match_id"
        ).set_index("match_id").to_dict("index")

    else:
        metadata = {}

    all_events = []

    for file in parquet_files:

        match_id = int(
            file.stem.replace("match_", "")
        )

        print(f"Reading match: {match_id}")

        events = pd.read_parquet(file)

        events["match_id"] = match_id

        match_info = metadata.get(match_id, {})

        events["competition"] = match_info.get(
            "competition_name",
            "Unknown"
        )

        events["season"] = match_info.get(
            "season_name",
            "Unknown"
        )

        events["competition_id"] = match_info.get(
            "competition_id"
        )

        events["season_id"] = match_info.get(
            "season_id"
        )

        all_events.append(events)

    combined_events = pd.concat(
        all_events,
        ignore_index=True,
        sort=False
    )

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = duckdb.connect(
        str(DATABASE_FILE)
    )

    try:

        connection.register(
            "combined_events",
            combined_events
        )

        connection.execute("""
            CREATE OR REPLACE TABLE raw_events AS
            SELECT * FROM combined_events
        """)

        connection.unregister("combined_events")

        connection.execute("""
            CREATE OR REPLACE TABLE match_summary AS
            SELECT
                match_id,
                competition,
                season,
                COUNT(*) AS total_events,
                COUNT(DISTINCT team) AS total_teams,
                COUNT(DISTINCT player) AS total_players
            FROM raw_events
            GROUP BY
                match_id,
                competition,
                season
        """)

        total_events = connection.execute(
            "SELECT COUNT(*) FROM raw_events"
        ).fetchone()[0]

        total_matches = connection.execute(
            "SELECT COUNT(*) FROM match_summary"
        ).fetchone()[0]

        print("\nWAREHOUSE SUMMARY")
        print("-" * 70)

        print(f"Total matches: {total_matches}")
        print(f"Total event rows: {total_events}")

        print("\nMATCH COVERAGE")

        coverage = connection.execute("""
            SELECT
                season,
                COUNT(*) AS matches
            FROM match_summary
            GROUP BY season
            ORDER BY season
        """).df()

        print(coverage.to_string(index=False))

        coverage.to_csv(
            PROJECT_ROOT / "data" / "exports"
            / "season_coverage.csv",
            index=False
        )

        print("\nDATABASE UPDATED SUCCESSFULLY")

    finally:
        connection.close()


if __name__ == "__main__":
    build_bulk_warehouse()