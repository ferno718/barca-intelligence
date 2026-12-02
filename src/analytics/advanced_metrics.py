
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "processed" / "barca_intelligence.duckdb"
OUTPUT_DIR = PROJECT_ROOT / "data" / "exports" / "advanced_analytics"

PITCH_LENGTH = 120
PITCH_WIDTH = 80
X_BINS = 16
Y_BINS = 12

# Transparent event definitions
PROGRESSIVE_DISTANCE = 10
PPDA_ZONE_START_X = 60

DEFENSIVE_ACTIONS = {
    "Tackle",
    "Interception",
    "Foul Committed",
    "Duel",
}


def get_xy(value):
    """Safely extract StatsBomb [x, y] coordinates."""
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return np.nan, np.nan

    return np.nan, np.nan


def add_coordinates(df):
    """Convert nested StatsBomb locations into numeric columns."""
    for source, x_col, y_col in [
        ("location", "x", "y"),
        ("pass_end_location", "end_x", "end_y"),
        ("carry_end_location", "end_x", "end_y"),
    ]:
        if source not in df.columns:
            continue

        coords = df[source].apply(get_xy)

        if source == "location":
            df["x"] = [p[0] for p in coords]
            df["y"] = [p[1] for p in coords]
        else:
            # Pass and carry end locations are handled separately below.
            if source == "pass_end_location":
                df["pass_end_x"] = [p[0] for p in coords]
                df["pass_end_y"] = [p[1] for p in coords]
            else:
                df["carry_end_x"] = [p[0] for p in coords]
                df["carry_end_y"] = [p[1] for p in coords]

    for col in ["pass_end_x", "pass_end_y", "carry_end_x", "carry_end_y"]:
        if col not in df.columns:
            df[col] = np.nan

    return df


def infer_directions(df):
    """
    Estimate attacking direction using a compact DataFrame.

    Only four columns are retained for grouping to reduce memory use.
    Direction estimates are accepted only when confidence and sample
    size meet the defined thresholds.
    """

    required = ["match_id", "team", "possession_team", "period", "x"]

    # Work with a small copy instead of grouping the full event dataset.
    valid = df.loc[
        df["match_id"].notna()
        & df["team"].notna()
        & df["possession_team"].notna()
        & df["x"].notna(),
        required
    ].copy()

    # Use events belonging to the team in possession.
    own_events = valid.loc[
        valid["team"] == valid["possession_team"],
        ["match_id", "team", "period", "x"]
    ]

    del valid

    # Aggregate directly rather than iterating over full DataFrame groups.
    summary = (
        own_events
        .groupby(
            ["match_id", "team", "period"],
            sort=False,
            observed=True
        )
        .agg(
            events_used=("x", "size"),
            median_event_x=("x", "median")
        )
        .reset_index()
    )

    del own_events

    summary["direction_confidence"] = (
        (summary["median_event_x"] - 60).abs() / 60
    )

    summary["estimated_direction"] = np.where(
        summary["median_event_x"] >= 60,
        "right",
        "left"
    )

    summary["direction_reliable"] = (
        (summary["direction_confidence"] >= 0.08)
        & (summary["events_used"] >= 30)
    )

    # Use only reliable estimates in subsequent calculations.
    reliable = summary.loc[summary["direction_reliable"]]

    direction_map = {
        (row.match_id, row.team, row.period): row.estimated_direction
        for row in reliable.itertuples(index=False)
    }

    direction_report = summary[
        [
            "match_id",
            "team",
            "period",
            "events_used",
            "median_event_x",
            "estimated_direction",
            "direction_confidence",
            "direction_reliable"
        ]
    ].copy()

    return direction_map, direction_report

def normalize_x(x, match_id, team, period, direction_map):
    """Convert x into the team's estimated attacking direction."""
    if pd.isna(x):
        return np.nan

    direction = direction_map.get((match_id, team, period))

    if direction is None:
        return np.nan

    return x if direction == "right" else PITCH_LENGTH - x


def prepare_actions(df, direction_map):
    """Identify completed passes, carries, shots and progressive actions."""
    df["normalized_x"] = [
        normalize_x(x, match_id, team, period, direction_map)
        for x, match_id, team, period in zip(
            df["x"], df["match_id"], df["team"], df["period"]
        )
    ]

    df["pass_end_normalized_x"] = [
        normalize_x(x, match_id, team, period, direction_map)
        for x, match_id, team, period in zip(
            df["pass_end_x"], df["match_id"], df["team"], df["period"]
        )
    ]

    df["carry_end_normalized_x"] = [
        normalize_x(x, match_id, team, period, direction_map)
        for x, match_id, team, period in zip(
            df["carry_end_x"], df["match_id"], df["team"], df["period"]
        )
    ]

    df["is_pass"] = df["type"] == "Pass"
    df["is_completed_pass"] = (
        df["is_pass"] & df["pass_outcome"].isna()
    )
    df["is_carry"] = df["type"] == "Carry"
    df["is_shot"] = df["type"] == "Shot"

    df["is_progressive_pass"] = (
        df["is_completed_pass"]
        & df["pass_end_normalized_x"].notna()
        & df["normalized_x"].notna()
        & (
            df["pass_end_normalized_x"] - df["normalized_x"]
            >= PROGRESSIVE_DISTANCE
        )
    )

    df["is_progressive_carry"] = (
        df["is_carry"]
        & df["carry_end_normalized_x"].notna()
        & df["normalized_x"].notna()
        & (
            df["carry_end_normalized_x"] - df["normalized_x"]
            >= PROGRESSIVE_DISTANCE
        )
    )

    return df


def calculate_team_metrics(df):
    """Build match-level team event metrics."""
    rows = []

    for (match_id, season, team), group in df.groupby(
        ["match_id", "season", "team"], dropna=False
    ):
        passes = group[group["is_pass"]]
        completed = group[group["is_completed_pass"]]
        shots = group[group["is_shot"]]

        xg = pd.to_numeric(
            shots["shot_statsbomb_xg"], errors="coerce"
        ).sum()

        goals = (
            shots["shot_outcome"].astype(str).str.lower() == "goal"
        ).sum()

        rows.append({
            "match_id": match_id,
            "season": season,
            "team": team,
            "events": len(group),
            "passes_attempted": len(passes),
            "passes_completed": len(completed),
            "pass_completion_pct": (
                len(completed) / len(passes) * 100
                if len(passes) else np.nan
            ),
            "progressive_passes": int(
                group["is_progressive_pass"].sum()
            ),
            "carries": int(group["is_carry"].sum()),
            "progressive_carries": int(
                group["is_progressive_carry"].sum()
            ),
            "shots": len(shots),
            "xg": xg,
            "goals": int(goals),
            "pressures": int((group["type"] == "Pressure").sum()),
            "tackles": int((group["type"] == "Tackle").sum()),
            "interceptions": int(
                (group["type"] == "Interception").sum()
            ),
        })

    return pd.DataFrame(rows)


def calculate_ppda(df, direction_map):
    """
    PPDA = opposition passes / defensive actions.

    Zone: the defending team's estimated attacking coordinates x >= 60.
    Defensive actions counted: tackles, interceptions, fouls committed,
    and duels. This is a documented project definition, not a claim
    that every provider uses identical PPDA filters.
    """
    rows = []

    for (match_id, season), match in df.groupby(
        ["match_id", "season"]
    ):
        teams = match["team"].dropna().unique()

        for defending_team in teams:
            periods = match["period"].dropna().unique()

            total_passes = 0
            total_actions = 0

            for period in periods:
                direction = direction_map.get(
                    (match_id, defending_team, period)
                )

                if direction is None:
                    continue

                period_events = match[match["period"] == period].copy()

                def to_defending_coordinates(x):
                    if pd.isna(x):
                        return np.nan
                    return x if direction == "right" else 120 - x

                period_events["defending_x"] = (
                    period_events["x"].apply(to_defending_coordinates)
                )

                opponent_passes = period_events[
                    (period_events["type"] == "Pass")
                    & (period_events["team"] != defending_team)
                    & (period_events["possession_team"] != defending_team)
                    & (period_events["defending_x"] >= PPDA_ZONE_START_X)
                ]

                defensive_actions = period_events[
                    (period_events["team"] == defending_team)
                    & (period_events["possession_team"] != defending_team)
                    & (period_events["type"].isin(DEFENSIVE_ACTIONS))
                    & (period_events["defending_x"] >= PPDA_ZONE_START_X)
                ]

                total_passes += len(opponent_passes)
                total_actions += len(defensive_actions)

            rows.append({
                "match_id": match_id,
                "season": season,
                "defending_team": defending_team,
                "opposition_passes_in_zone": total_passes,
                "defensive_actions_in_zone": total_actions,
                "ppda": (
                    total_passes / total_actions
                    if total_actions else np.nan
                ),
                "ppda_definition": "passes / tackles + interceptions + fouls + duels",
            })

    return pd.DataFrame(rows)


def zone_index(x, y):
    """Map a StatsBomb coordinate to a 16 x 12 grid cell."""
    if pd.isna(x) or pd.isna(y):
        return None

    x_bin = min(int(x / PITCH_LENGTH * X_BINS), X_BINS - 1)
    y_bin = min(int(y / PITCH_WIDTH * Y_BINS), Y_BINS - 1)

    if x_bin < 0 or y_bin < 0:
        return None

    return y_bin * X_BINS + x_bin


def calculate_xt(df):
    """
    Fit a simple empirical xT model from successful passes, carries,
    and shots. The model is fitted on the available dataset.

    xT is calculated using shot probability, average xG per shot,
    and the transition probabilities between pitch zones.
    """
    moves = []

    for _, row in df.iterrows():
        if pd.isna(row["normalized_x"]) or pd.isna(row["y"]):
            continue

        start = zone_index(row["normalized_x"], row["y"])

        if start is None:
            continue

        if row["is_completed_pass"]:
            end_x = row["pass_end_normalized_x"]
            end_y = row["pass_end_y"]
        elif row["is_carry"]:
            end_x = row["carry_end_normalized_x"]
            end_y = row["carry_end_y"]
        else:
            continue

        end = zone_index(end_x, end_y)

        if end is not None:
            moves.append((start, end))

    shots = df[df["is_shot"]].copy()
    shot_records = []

    for _, row in shots.iterrows():
        if pd.isna(row["normalized_x"]) or pd.isna(row["y"]):
            continue

        cell = zone_index(row["normalized_x"], row["y"])
        xg = pd.to_numeric(
            pd.Series([row.get("shot_statsbomb_xg")]),
            errors="coerce"
        ).iloc[0]

        if cell is not None and pd.notna(xg):
            shot_records.append((cell, float(xg)))

    if not shot_records:
        raise ValueError(
            "No usable StatsBomb shot xG values were found. "
            "The xT model cannot be fitted."
        )

    move_counts = np.zeros(X_BINS * Y_BINS)
    transition_counts = np.zeros(
        (X_BINS * Y_BINS, X_BINS * Y_BINS)
    )
    shot_counts = np.zeros(X_BINS * Y_BINS)
    shot_xg_totals = np.zeros(X_BINS * Y_BINS)

    for start, end in moves:
        move_counts[start] += 1
        transition_counts[start, end] += 1

    for cell, xg in shot_records:
        shot_counts[cell] += 1
        shot_xg_totals[cell] += xg

    total_actions = move_counts + shot_counts

    shot_probability = np.divide(
        shot_counts,
        total_actions,
        out=np.zeros_like(shot_counts),
        where=total_actions > 0
    )

    goal_probability = np.divide(
        shot_xg_totals,
        shot_counts,
        out=np.zeros_like(shot_xg_totals),
        where=shot_counts > 0
    )

    transition_probability = np.divide(
        transition_counts,
        move_counts[:, None],
        out=np.zeros_like(transition_counts),
        where=move_counts[:, None] > 0
    )

    xt = np.zeros(X_BINS * Y_BINS)

    for _ in range(500):
        updated = (
            shot_probability * goal_probability
            + (1 - shot_probability)
            * (transition_probability @ xt)
        )

        if np.max(np.abs(updated - xt)) < 1e-10:
            xt = updated
            break

        xt = updated

    action_rows = []

    for _, row in df.iterrows():
        if not (row["is_completed_pass"] or row["is_carry"]):
            continue

        if pd.isna(row["normalized_x"]) or pd.isna(row["y"]):
            continue

        start = zone_index(row["normalized_x"], row["y"])

        if row["is_completed_pass"]:
            end = zone_index(
                row["pass_end_normalized_x"], row["pass_end_y"]
            )
            action_type = "Pass"
        else:
            end = zone_index(
                row["carry_end_normalized_x"], row["carry_end_y"]
            )
            action_type = "Carry"

        if start is None or end is None:
            continue

        action_rows.append({
            "match_id": row["match_id"],
            "season": row["season"],
            "team": row["team"],
            "player": row["player"],
            "action": action_type,
            "xt_start": xt[start],
            "xt_end": xt[end],
            "xt_added": xt[end] - xt[start],
        })

    grid_rows = []

    for cell, value in enumerate(xt):
        y_bin, x_bin = divmod(cell, X_BINS)

        grid_rows.append({
            "x_bin": x_bin,
            "y_bin": y_bin,
            "x_center": (x_bin + 0.5) * PITCH_LENGTH / X_BINS,
            "y_center": (y_bin + 0.5) * PITCH_WIDTH / Y_BINS,
            "xt_value": value,
        })

    return pd.DataFrame(action_rows), pd.DataFrame(grid_rows)


def calculate_player_metrics(df):
    """Aggregate player event contributions by season and team."""
    players = df[df["player"].notna()].copy()

    result = players.groupby(
        ["season", "team", "player"], dropna=False
    ).agg(
        events=("id", "count"),
        passes_attempted=("is_pass", "sum"),
        passes_completed=("is_completed_pass", "sum"),
        progressive_passes=("is_progressive_pass", "sum"),
        carries=("is_carry", "sum"),
        progressive_carries=("is_progressive_carry", "sum"),
        shots=("is_shot", "sum"),
        pressures=("type", lambda s: (s == "Pressure").sum()),
        tackles=("type", lambda s: (s == "Tackle").sum()),
        interceptions=("type", lambda s: (s == "Interception").sum()),
    ).reset_index()

    result["pass_completion_pct"] = np.where(
        result["passes_attempted"] > 0,
        result["passes_completed"] / result["passes_attempted"] * 100,
        np.nan
    )

    shot_xg = (
        players[players["is_shot"]]
        .groupby(["season", "team", "player"])["shot_statsbomb_xg"]
        .apply(lambda s: pd.to_numeric(s, errors="coerce").sum())
        .rename("xg")
        .reset_index()
    )

    result = result.merge(
        shot_xg,
        on=["season", "team", "player"],
        how="left"
    )

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    print("Loading event warehouse...")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM raw_events").df()
    con.close()

    required = [
        "id", "match_id", "season", "type", "team",
        "player", "period", "possession_team", "location"
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required database columns: {missing}")

    for optional in [
        "pass_outcome", "shot_statsbomb_xg", "shot_outcome"
    ]:
        if optional not in df.columns:
            df[optional] = np.nan

    print(f"Loaded {len(df):,} events.")
    print("Preparing coordinates and event flags...")

    df = add_coordinates(df)
    direction_map, direction_report = infer_directions(df)
    df = prepare_actions(df, direction_map)

    print("Calculating match-level team metrics...")
    team_metrics = calculate_team_metrics(df)

    print("Calculating player-season metrics...")
    player_metrics = calculate_player_metrics(df)

    print("Calculating PPDA...")
    ppda = calculate_ppda(df, direction_map)

    print("Fitting empirical xT model...")
    xt_actions, xt_grid = calculate_xt(df)

    xt_player = (
        xt_actions.groupby(["season", "team", "player"])
        .agg(
            xt_added=("xt_added", "sum"),
            xt_actions=("xt_added", "count"),
            positive_xt_actions=("xt_added", lambda s: (s > 0).sum()),
        )
        .reset_index()
    )

    player_metrics = player_metrics.merge(
        xt_player,
        on=["season", "team", "player"],
        how="left"
    )

    outputs = {
        "match_team_metrics.csv": team_metrics,
        "player_season_metrics.csv": player_metrics,
        "ppda_match_team.csv": ppda,
        "xt_action_values.csv": xt_actions,
        "xt_grid.csv": xt_grid,
        "direction_diagnostics.csv": direction_report,
    }

    for filename, table in outputs.items():
        path = OUTPUT_DIR / filename
        table.to_csv(path, index=False)
        print(f"Saved: {path.name} ({len(table):,} rows)")

    print("\nADVANCED ANALYTICS COMPLETED")
    print("=" * 65)
    print(f"Matches analysed: {df['match_id'].nunique():,}")
    print(f"Event rows analysed: {len(df):,}")
    print(f"Team-match records: {len(team_metrics):,}")
    print(f"Player-season records: {len(player_metrics):,}")
    print(f"PPDA records: {len(ppda):,}")
    print(f"xT action records: {len(xt_actions):,}")

    if not direction_report.empty:
        reliable = direction_report["direction_reliable"].sum()
        print(
            "Reliable direction estimates: "
            f"{reliable:,}/{len(direction_report):,}"
        )

    print(f"\nOutput folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()