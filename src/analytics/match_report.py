
"""
BARCA INTELLIGENCE
Milestone 2: Football Analytics Engine

Generates:
1. Team event statistics
2. Player performance summaries
3. Barcelona passing connections
4. Passing network visualisation
5. CSV exports
"""

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "barca_intelligence.duckdb"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "exports"

MATCH_ID = 3888713
BARCELONA = "Barcelona"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def extract_coordinates(value):
    """Safely extract x and y coordinates from event data."""

    if value is None:
        return None, None

    try:
        if len(value) >= 2:
            return float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError):
        pass

    return None, None


def save_dataframe(dataframe, filename):
    """Save a dataframe as a CSV file."""

    output_path = OUTPUT_DIR / filename
    dataframe.to_csv(output_path, index=False)
    print(f"Saved: {output_path.name}")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_events():

    if not DATABASE_FILE.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DATABASE_FILE}"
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
        raise ValueError("The raw_events table is empty.")

    return events


# --------------------------------------------------
# TEAM ANALYTICS
# --------------------------------------------------

def generate_team_statistics(events):

    team_stats = (
        events[events["team"].notna()]
        .groupby("team")
        .agg(
            total_events=("type", "size"),
            passes=("type", lambda x: (x == "Pass").sum()),
            carries=("type", lambda x: (x == "Carry").sum()),
            pressures=("type", lambda x: (x == "Pressure").sum()),
            recoveries=(
                "type",
                lambda x: (x == "Ball Recovery").sum()
            ),
            shots=("type", lambda x: (x == "Shot").sum()),
            duels=("type", lambda x: (x == "Duel").sum()),
        )
        .reset_index()
        .sort_values("total_events", ascending=False)
    )

    return team_stats


# --------------------------------------------------
# PLAYER ANALYTICS
# --------------------------------------------------

def generate_player_statistics(events):

    player_events = events[
        (events["team"] == BARCELONA)
        & events["player"].notna()
    ].copy()

    player_stats = (
        player_events
        .groupby("player")
        .agg(
            total_events=("type", "size"),
            passes=("type", lambda x: (x == "Pass").sum()),
            carries=("type", lambda x: (x == "Carry").sum()),
            pressures=("type", lambda x: (x == "Pressure").sum()),
            recoveries=(
                "type",
                lambda x: (x == "Ball Recovery").sum()
            ),
            shots=("type", lambda x: (x == "Shot").sum()),
        )
        .reset_index()
        .sort_values("total_events", ascending=False)
    )

    return player_stats


# --------------------------------------------------
# PASSING NETWORK DATA
# --------------------------------------------------

def generate_passing_network(events):

    required_columns = [
        "team",
        "type",
        "player",
        "pass_recipient",
        "pass_outcome",
        "location",
        "pass_end_location",
    ]

    missing = [
        column
        for column in required_columns
        if column not in events.columns
    ]

    if missing:
        raise ValueError(
            f"Missing passing network columns: {missing}"
        )

    passes = events[
        (events["team"] == BARCELONA)
        & (events["type"] == "Pass")
        & events["player"].notna()
        & events["pass_recipient"].notna()
        & events["pass_outcome"].isna()
    ].copy()

    if passes.empty:
        print(
            "WARNING: No completed Barcelona passes "
            "with recorded recipients were found."
        )

        return pd.DataFrame(), pd.DataFrame()

    passes["start_x"], passes["start_y"] = zip(
        *passes["location"].apply(extract_coordinates)
    )

    passes["end_x"], passes["end_y"] = zip(
        *passes["pass_end_location"].apply(extract_coordinates)
    )

    passes = passes.dropna(
        subset=["start_x", "start_y", "end_x", "end_y"]
    )

    # Aggregate connections between players
    connections = (
        passes.groupby(
            ["player", "pass_recipient"]
        )
        .size()
        .reset_index(name="pass_count")
        .rename(
            columns={
                "player": "passer",
                "pass_recipient": "receiver",
            }
        )
        .sort_values("pass_count", ascending=False)
    )

    # Calculate average player positions from pass origins
    player_positions = (
        passes.groupby("player")
        .agg(
            avg_x=("start_x", "mean"),
            avg_y=("start_y", "mean"),
            passes_attempted=("player", "size"),
        )
        .reset_index()
    )

    return connections, player_positions


# --------------------------------------------------
# PASSING NETWORK VISUALISATION
# --------------------------------------------------

def create_passing_network_chart(
    connections,
    player_positions
):

    if connections.empty or player_positions.empty:
        print("Passing network chart skipped: insufficient data.")
        return

    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="white",
        line_color="#333333",
        linewidth=1
    )

    fig, ax = pitch.draw(figsize=(14, 9))

    # Keep the strongest connections for readability
    strongest_connections = connections.head(25)

    max_passes = strongest_connections["pass_count"].max()

    for _, connection in strongest_connections.iterrows():

        passer = connection["passer"]
        receiver = connection["receiver"]

        start = player_positions[
            player_positions["player"] == passer
        ]

        end = player_positions[
            player_positions["player"] == receiver
        ]

        if start.empty or end.empty:
            continue

        x1 = start.iloc[0]["avg_x"]
        y1 = start.iloc[0]["avg_y"]

        x2 = end.iloc[0]["avg_x"]
        y2 = end.iloc[0]["avg_y"]

        strength = connection["pass_count"] / max_passes

        ax.plot(
            [x1, x2],
            [y1, y2],
            linewidth=0.8 + strength * 4,
            alpha=0.35 + strength * 0.45,
            color="#2463A6",
            zorder=1
        )

    # Draw player nodes
    sizes = (
        player_positions["passes_attempted"]
        * 12
    ).clip(lower=80, upper=900)

    pitch.scatter(
        player_positions["avg_x"],
        player_positions["avg_y"],
        s=sizes,
        color="#D62828",
        edgecolors="white",
        linewidth=2,
        alpha=0.95,
        ax=ax,
        zorder=3
    )

    # Add player labels
    for _, player in player_positions.iterrows():

        ax.text(
            player["avg_x"],
            player["avg_y"] + 3,
            player["player"],
            fontsize=7,
            ha="center",
            va="bottom",
            color="black",
            zorder=4
        )

    ax.set_title(
        "Barcelona Passing Network\n"
        "Real Madrid 0-5 Barcelona | 17 February 1974",
        fontsize=15,
        pad=20
    )

    output_path = (
        OUTPUT_DIR / "barcelona_passing_network.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path.name}")


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def run_analytics():

    print("\n" + "=" * 70)
    print("BARCA INTELLIGENCE - FOOTBALL ANALYTICS ENGINE")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Loading event data...")

    events = load_events()

    print(f"Loaded {len(events)} event records.")
    print(f"Available columns: {len(events.columns)}")

    print("\n[2/5] Generating team statistics...")

    team_stats = generate_team_statistics(events)

    print(team_stats.to_string(index=False))

    save_dataframe(
        team_stats,
        "team_statistics.csv"
    )

    print("\n[3/5] Generating player statistics...")

    player_stats = generate_player_statistics(events)

    print(player_stats.head(15).to_string(index=False))

    save_dataframe(
        player_stats,
        "barcelona_player_statistics.csv"
    )

    print("\n[4/5] Generating passing network data...")

    connections, positions = generate_passing_network(events)

    if not connections.empty:

        print("\nTOP PASSING CONNECTIONS")

        print(
            connections.head(15).to_string(index=False)
        )

        save_dataframe(
            connections,
            "barcelona_passing_connections.csv"
        )

        save_dataframe(
            positions,
            "barcelona_player_positions.csv"
        )

    print("\n[5/5] Creating passing network visualisation...")

    create_passing_network_chart(
        connections,
        positions
    )

    print("\n" + "=" * 70)
    print("FOOTBALL ANALYTICS ENGINE COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        run_analytics()

    except Exception as error:
        print("\nANALYTICS FAILED")
        print(f"Error: {error}")
        raise