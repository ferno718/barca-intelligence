
"""
BARCA INTELLIGENCE
Milestone 3: Tactical Analytics

Generates:
1. Possession sequence analysis
2. Passing analysis
3. Shot analysis
4. Barcelona activity heatmap
5. Shot map
6. Data schema report

All metrics are calculated from the available StatsBomb event data.
"""

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "barca_intelligence.duckdb"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "exports"

BARCELONA = "Barcelona"
REAL_MADRID = "Real Madrid"


# ==================================================
# DATA LOADING
# ==================================================

def load_events():

    if not DATABASE_FILE.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_FILE}"
        )

    connection = duckdb.connect(
        str(DATABASE_FILE),
        read_only=True
    )

    try:
        events = connection.execute(
            "SELECT * FROM raw_events"
        ).df()
    finally:
        connection.close()

    if events.empty:
        raise ValueError("No events found in raw_events.")

    return events


def get_coordinates(value):

    if value is None:
        return None, None

    try:
        if len(value) >= 2:
            return float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError):
        pass

    return None, None


def prepare_coordinates(events):

    events = events.copy()

    if "location" in events.columns:

        coordinates = events["location"].apply(
            get_coordinates
        )

        events["x"] = coordinates.apply(lambda p: p[0])
        events["y"] = coordinates.apply(lambda p: p[1])

    return events


# ==================================================
# 1. POSSESSION SEQUENCE ANALYSIS
# ==================================================

def analyse_possessions(events):

    required = ["possession", "possession_team"]

    if not all(column in events.columns for column in required):

        print(
            "Possession analysis skipped: "
            "required columns are unavailable."
        )

        return pd.DataFrame()

    valid = events.dropna(
        subset=["possession", "possession_team"]
    ).copy()

    if valid.empty:
        return pd.DataFrame()

    aggregations = {
        "event_count": ("type", "size")
    }

    if "minute" in valid.columns:
        aggregations["start_minute"] = (
            "minute", "min"
        )
        aggregations["end_minute"] = (
            "minute", "max"
        )

    possessions = (
        valid.groupby(
            ["possession", "possession_team"]
        )
        .agg(**aggregations)
        .reset_index()
        .sort_values("possession")
    )

    possessions["possession"] = possessions[
        "possession"
    ].astype(str)

    summary = (
        possessions.groupby("possession_team")
        .agg(
            possession_sequences=("possession", "count"),
            recorded_events=("event_count", "sum"),
            average_events_per_sequence=("event_count", "mean")
        )
        .reset_index()
    )

    print("\nPOSSESSION SEQUENCE SUMMARY")
    print("-" * 65)
    print(summary.round(2).to_string(index=False))

    return possessions


# ==================================================
# 2. PASSING ANALYSIS
# ==================================================

def analyse_passing(events):

    passes = events[
        (events["type"] == "Pass")
        & events["team"].notna()
    ].copy()

    if passes.empty:
        print("No passing events found.")
        return pd.DataFrame()

    passes["completed"] = (
        passes["pass_outcome"].isna()
        if "pass_outcome" in passes.columns
        else pd.NA
    )

    if "location" in passes.columns:
        start = passes["location"].apply(get_coordinates)

        passes["start_x"] = start.apply(lambda p: p[0])
        passes["start_y"] = start.apply(lambda p: p[1])

    if "pass_end_location" in passes.columns:
        end = passes["pass_end_location"].apply(
            get_coordinates
        )

        passes["end_x"] = end.apply(lambda p: p[0])
        passes["end_y"] = end.apply(lambda p: p[1])

    if all(
        column in passes.columns
        for column in ["start_x", "start_y", "end_x", "end_y"]
    ):

        passes["pass_length"] = (
            (
                (passes["end_x"] - passes["start_x"]) ** 2
                +
                (passes["end_y"] - passes["start_y"]) ** 2
            ) ** 0.5
        )

    else:
        passes["pass_length"] = pd.NA

    columns = {
        "total_passes": ("type", "size")
    }

    if "completed" in passes.columns:
        columns["completed_passes"] = (
            "completed",
            lambda x: int(x.sum()) if x.notna().any() else 0
        )

    columns["average_pass_length"] = (
        "pass_length", "mean"
    )

    summary = (
        passes.groupby("team")
        .agg(**columns)
        .reset_index()
    )

    if "completed_passes" in summary.columns:
        summary["completion_percentage"] = (
            summary["completed_passes"]
            / summary["total_passes"]
            * 100
        )

    print("\nPASSING ANALYSIS")
    print("-" * 65)
    print(summary.round(2).to_string(index=False))

    return summary


# ==================================================
# 3. SHOT ANALYSIS
# ==================================================

def analyse_shots(events):

    shots = events[
        events["type"] == "Shot"
    ].copy()

    if shots.empty:
        print("\nNo shot events found in this match.")
        return pd.DataFrame()

    if "location" in shots.columns:

        coordinates = shots["location"].apply(
            get_coordinates
        )

        shots["x"] = coordinates.apply(lambda p: p[0])
        shots["y"] = coordinates.apply(lambda p: p[1])

    else:
        shots["x"] = pd.NA
        shots["y"] = pd.NA

    if "shot_statsbomb_xg" in shots.columns:

        shots["xg"] = pd.to_numeric(
            shots["shot_statsbomb_xg"],
            errors="coerce"
        )

    else:
        shots["xg"] = pd.NA

    summary = (
        shots.groupby("team")
        .agg(
            total_shots=("type", "size"),
            total_xg=("xg", "sum")
        )
        .reset_index()
    )

    print("\nSHOT ANALYSIS")
    print("-" * 65)
    print(summary.round(3).to_string(index=False))

    return shots


# ==================================================
# 4. BARCELONA ACTIVITY HEATMAP
# ==================================================

def create_activity_heatmap(events):

    if not {"x", "y", "team"}.issubset(events.columns):
        print("Activity heatmap skipped: coordinates unavailable.")
        return

    barca = events[
        (events["team"] == BARCELONA)
        & events["x"].notna()
        & events["y"].notna()
    ].copy()

    if len(barca) < 2:
        print("Not enough Barcelona location events for heatmap.")
        return

    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="white",
        line_color="#333333"
    )

    fig, ax = pitch.draw(figsize=(12, 8))

    statistic = pitch.bin_statistic(
        barca["x"],
        barca["y"],
        statistic="count",
        bins=(12, 8)
    )

    pitch.heatmap(
        statistic,
        ax=ax,
        cmap="Reds",
        edgecolors="white"
    )

    ax.set_title(
        "Barcelona Event Activity Heatmap\n"
        "Real Madrid 0-5 Barcelona | 17 February 1974",
        fontsize=14
    )

    output = OUTPUT_DIR / "barcelona_activity_heatmap.png"

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output.name}")


# ==================================================
# 5. SHOT MAP
# ==================================================

def create_shot_map(shots):

    if shots.empty:
        print("Shot map skipped: no shots available.")
        return

    valid_shots = shots.dropna(
        subset=["x", "y"]
    ).copy()

    if valid_shots.empty:
        print("Shot map skipped: shot coordinates unavailable.")
        return

    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="white",
        line_color="#333333"
    )

    fig, ax = pitch.draw(figsize=(13, 9))

    for team, group in valid_shots.groupby("team"):

        sizes = (
            group["xg"].fillna(0.05).clip(lower=0.05)
            * 900
        ).clip(lower=50, upper=700)

        pitch.scatter(
            group["x"],
            group["y"],
            s=sizes,
            label=team,
            alpha=0.8,
            edgecolors="black",
            linewidth=0.7,
            ax=ax
        )

    ax.legend(loc="upper left")

    ax.set_title(
        "Match Shot Map\n"
        "Circle size represents recorded StatsBomb xG "
        "where available",
        fontsize=14
    )

    output = OUTPUT_DIR / "match_shot_map.png"

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output.name}")


# ==================================================
# 6. DATA SCHEMA REPORT
# ==================================================

def save_schema_report(events):

    schema = pd.DataFrame({
        "column": events.columns,
        "data_type": [
            str(dtype)
            for dtype in events.dtypes
        ],
        "missing_values": [
            int(events[column].isna().sum())
            for column in events.columns
        ],
        "missing_percentage": [
            round(
                events[column].isna().mean() * 100,
                2
            )
            for column in events.columns
        ]
    })

    output = OUTPUT_DIR / "event_data_schema.csv"

    schema.to_csv(output, index=False)

    print(f"Saved: {output.name}")


# ==================================================
# MAIN EXECUTION
# ==================================================

def run_tactical_analysis():

    print("\n" + "=" * 70)
    print("BARCA INTELLIGENCE - TACTICAL ANALYTICS ENGINE")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n[1/6] Loading match data...")

    events = load_events()
    events = prepare_coordinates(events)

    print(f"Loaded {len(events)} events.")

    print("\n[2/6] Analysing possession sequences...")

    possessions = analyse_possessions(events)

    if not possessions.empty:
        possessions.to_csv(
            OUTPUT_DIR / "possession_sequences.csv",
            index=False
        )
        print("Saved: possession_sequences.csv")

    print("\n[3/6] Analysing passes...")

    passing = analyse_passing(events)

    if not passing.empty:
        passing.to_csv(
            OUTPUT_DIR / "passing_analysis.csv",
            index=False
        )
        print("Saved: passing_analysis.csv")

    print("\n[4/6] Analysing shots...")

    shots = analyse_shots(events)

    if not shots.empty:
        shots.to_csv(
            OUTPUT_DIR / "shot_analysis.csv",
            index=False
        )
        print("Saved: shot_analysis.csv")

    print("\n[5/6] Generating visualisations...")

    create_activity_heatmap(events)
    create_shot_map(shots)

    print("\n[6/6] Saving data schema report...")

    save_schema_report(events)

    print("\n" + "=" * 70)
    print("TACTICAL ANALYTICS COMPLETED")
    print(f"Exports: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":

    try:
        run_tactical_analysis()

    except Exception as error:
        print("\nTACTICAL ANALYSIS FAILED")
        print(f"Error: {error}")
        raise