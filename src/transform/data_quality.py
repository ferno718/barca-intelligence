
"""
BARCA INTELLIGENCE
Multi-Match Data Quality Report
"""

from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "barca_intelligence.duckdb"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "exports"


def generate_quality_report():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = duckdb.connect(
        str(DATABASE_FILE),
        read_only=True
    )

    try:

        print("\n" + "=" * 70)
        print("BARCA INTELLIGENCE - DATA QUALITY REPORT")
        print("=" * 70)

        # Match-level completeness
        match_quality = connection.execute("""
            SELECT
                match_id,
                season,
                COUNT(*) AS total_events,
                COUNT(DISTINCT team) AS teams,
                COUNT(DISTINCT player) AS players,
                COUNT(*) FILTER (
                    WHERE type IS NULL
                ) AS missing_event_types,
                COUNT(*) FILTER (
                    WHERE team IS NULL
                ) AS missing_teams
            FROM raw_events
            GROUP BY match_id, season
            ORDER BY season, match_id
        """).df()

        print("\nMATCH QUALITY")
        print(match_quality.to_string(index=False))

        # Duplicate event IDs
        duplicates = connection.execute("""
            SELECT
                match_id,
                COUNT(*) - COUNT(DISTINCT id)
                    AS duplicate_event_ids
            FROM raw_events
            WHERE id IS NOT NULL
            GROUP BY match_id
        """).df()

        print("\nDUPLICATE EVENT ID CHECK")
        print(duplicates.to_string(index=False))

        # Missing values in important fields
        missing = connection.execute("""
            SELECT
                COUNT(*) AS total_events,
                COUNT(*) FILTER (
                    WHERE id IS NULL
                ) AS missing_ids,
                COUNT(*) FILTER (
                    WHERE type IS NULL
                ) AS missing_types,
                COUNT(*) FILTER (
                    WHERE team IS NULL
                ) AS missing_teams,
                COUNT(*) FILTER (
                    WHERE period IS NULL
                ) AS missing_periods
            FROM raw_events
        """).df()

        print("\nOVERALL DATA COMPLETENESS")
        print(missing.to_string(index=False))

        match_quality.to_csv(
            OUTPUT_DIR / "match_data_quality.csv",
            index=False
        )

        duplicates.to_csv(
            OUTPUT_DIR / "duplicate_event_check.csv",
            index=False
        )

        missing.to_csv(
            OUTPUT_DIR / "overall_data_quality.csv",
            index=False
        )

        print("\nQUALITY REPORTS SAVED SUCCESSFULLY")

    finally:
        connection.close()


if __name__ == "__main__":
    generate_quality_report()