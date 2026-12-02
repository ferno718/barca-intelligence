
"""
Barca Intelligence
StatsBomb Match Discovery and Event Downloader
"""

from pathlib import Path

import pandas as pd
from statsbombpy import sb


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "statsbomb"

# Selected StatsBomb match
COMPETITION_ID = 11
SEASON_ID = 278
MATCH_ID = 3888713

MATCH_INFO = {
    "competition": "La Liga",
    "season": "1973/1974",
    "match_id": MATCH_ID,
}


def download_match_events():
    """Download one Barcelona match and save its events as Parquet."""

    print("\n" + "=" * 65)
    print("BARCA INTELLIGENCE - STATSBOMB EVENT DOWNLOADER")
    print("=" * 65)

    # Create output directory
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RAW_DATA_DIR / f"match_{MATCH_ID}.parquet"

    # Avoid downloading the same match again
    if output_file.exists() and output_file.stat().st_size > 0:
        print(f"\nMatch already downloaded: {output_file}")
        events = pd.read_parquet(output_file)
        print(f"Existing event rows: {len(events)}")
        print("\nNo download needed.")
        return

    print("\nMatch details:")
    print(f"Competition: {MATCH_INFO['competition']}")
    print(f"Season: {MATCH_INFO['season']}")
    print(f"Match ID: {MATCH_ID}")

    try:
        print("\nDownloading match events from StatsBomb...")

        events = sb.events(match_id=MATCH_ID)

        if events.empty:
            print("ERROR: No events were returned for this match.")
            return

        print("\nDownload successful!")
        print(f"Total event rows: {len(events)}")
        print(f"Total columns: {len(events.columns)}")

        # Save event data
        events.to_parquet(output_file, index=False)

        print(f"\nSaved to: {output_file}")

        # Display a small preview
        print("\nEVENT DATA PREVIEW")
        print("-" * 65)

        preview_columns = [
            column
            for column in [
                "id",
                "period",
                "timestamp",
                "minute",
                "second",
                "type",
                "team",
                "player",
            ]
            if column in events.columns
        ]

        print(events[preview_columns].head(10).to_string(index=False))

        if "type" in events.columns:
            print("\nEVENT TYPE SUMMARY")
            print("-" * 65)
            print(events["type"].value_counts().head(10).to_string())

        print("\n" + "=" * 65)
        print("EVENT DOWNLOAD COMPLETED")
        print("=" * 65)

    except Exception as error:
        print("\nDOWNLOAD FAILED")
        print(f"Error: {error}")
        print("Check your internet connection and try again.")


if __name__ == "__main__":
    download_match_events()