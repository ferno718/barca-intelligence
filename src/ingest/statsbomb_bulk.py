
"""
BARCA INTELLIGENCE
Milestone 4: Multi-Season StatsBomb Ingestion

Discovers all available La Liga seasons, identifies
Barcelona matches, and downloads their event data.
"""

from pathlib import Path
import time

import pandas as pd
from statsbombpy import sb


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "statsbomb"

MANIFEST_FILE = RAW_DIR / "matches_manifest.csv"
FAILURE_FILE = RAW_DIR / "failed_downloads.csv"

COMPETITION_NAME = "La Liga"
TARGET_TEAM = "Barcelona"

RETRY_ATTEMPTS = 3
REQUEST_DELAY = 1


# --------------------------------------------------
# MATCH DISCOVERY
# --------------------------------------------------

def discover_barcelona_matches():

    print("\nDiscovering StatsBomb competitions...")

    competitions = sb.competitions()

    laliga = competitions[
        competitions["competition_name"].str.contains(
            "La Liga",
            case=False,
            na=False
        )
    ].copy()

    if laliga.empty:
        raise ValueError("No La Liga competitions found.")

    all_matches = []

    print(f"Found {len(laliga)} La Liga season entries.")

    for _, season in laliga.iterrows():

        competition_id = int(season["competition_id"])
        season_id = int(season["season_id"])

        season_name = str(season["season_name"])

        print(f"\nChecking season: {season_name}")

        try:

            matches = sb.matches(
                competition_id=competition_id,
                season_id=season_id
            )

            if matches.empty:
                continue

            barca_matches = matches[
                (matches["home_team"] == TARGET_TEAM)
                | (matches["away_team"] == TARGET_TEAM)
            ].copy()

            if barca_matches.empty:
                continue

            barca_matches["competition_id"] = competition_id
            barca_matches["season_id"] = season_id
            barca_matches["competition_name"] = COMPETITION_NAME
            barca_matches["season_name"] = season_name

            all_matches.append(barca_matches)

            print(
                f"Barcelona matches found: "
                f"{len(barca_matches)}"
            )

        except Exception as error:

            print(f"Season discovery failed: {error}")

    if not all_matches:
        raise ValueError(
            "No Barcelona matches found in available La Liga data."
        )

    result = pd.concat(
        all_matches,
        ignore_index=True
    )

    result = result.drop_duplicates(
        subset=["match_id"]
    )

    return result


# --------------------------------------------------
# DOWNLOAD MATCH EVENTS
# --------------------------------------------------

def download_match(match):

    match_id = int(match["match_id"])

    output_file = RAW_DIR / f"match_{match_id}.parquet"

    if output_file.exists() and output_file.stat().st_size > 0:

        print(f"SKIPPED: Match {match_id} already exists.")

        return "skipped", None

    for attempt in range(1, RETRY_ATTEMPTS + 1):

        try:

            print(
                f"Downloading match {match_id} "
                f"(attempt {attempt}/{RETRY_ATTEMPTS})..."
            )

            events = sb.events(match_id=match_id)

            if events.empty:
                raise ValueError("Empty event dataset returned.")

            events.to_parquet(
                output_file,
                index=False
            )

            print(
                f"DOWNLOADED: {match_id} "
                f"({len(events)} events)"
            )

            return "downloaded", None

        except Exception as error:

            print(f"Attempt failed: {error}")

            if attempt < RETRY_ATTEMPTS:
                time.sleep(2 * attempt)

    return "failed", str(error)


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_bulk_ingestion():

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 70)
    print("BARCA INTELLIGENCE - MULTI-SEASON INGESTION")
    print("=" * 70)

    matches = discover_barcelona_matches()

    # Save the complete discovered match manifest
    matches.to_csv(
        MANIFEST_FILE,
        index=False
    )

    print("\nMATCH DISCOVERY SUMMARY")
    print("-" * 70)

    print(f"Total discovered Barcelona matches: {len(matches)}")

    print("\nMatches by season:")

    print(
        matches.groupby("season_name")
        .size()
        .to_string()
    )

    downloaded = 0
    skipped = 0
    failed = []

    print("\nSTARTING EVENT DOWNLOADS")
    print("-" * 70)

    for _, match in matches.iterrows():

        status, error = download_match(match)

        if status == "downloaded":
            downloaded += 1

        elif status == "skipped":
            skipped += 1

        else:

            failed.append({
                "match_id": int(match["match_id"]),
                "season_name": match["season_name"],
                "error": error
            })

        time.sleep(REQUEST_DELAY)

    # Save failures for future retry
    if failed:

        pd.DataFrame(failed).to_csv(
            FAILURE_FILE,
            index=False
        )

    elif FAILURE_FILE.exists():

        FAILURE_FILE.unlink()

    print("\n" + "=" * 70)
    print("INGESTION SUMMARY")
    print("=" * 70)

    print(f"Matches discovered: {len(matches)}")
    print(f"New downloads: {downloaded}")
    print(f"Already downloaded: {skipped}")
    print(f"Failed downloads: {len(failed)}")

    print(f"\nManifest: {MANIFEST_FILE}")

    if failed:
        print(f"Failure log: {FAILURE_FILE}")

    print("\nBULK INGESTION COMPLETED")


if __name__ == "__main__":
    run_bulk_ingestion()