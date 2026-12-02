
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "exports"
    / "advanced_analytics"
    / "player_season_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "exports"
    / "scouting"
)

MIN_EVENTS = 100
TOP_SIMILAR_PLAYERS = 5

# These are event-normalized indicators, NOT per-90 metrics.
RATE_COLUMNS = [
    "progressive_passes_per_100_events",
    "progressive_carries_per_100_events",
    "shots_per_100_events",
    "pressures_per_100_events",
    "tackles_per_100_events",
    "interceptions_per_100_events",
    "xg_per_100_events",
    "xt_added_per_100_events",
]

SIMILARITY_FEATURES = [
    "pass_completion_pct",
    "progressive_passes_per_100_events",
    "progressive_carries_per_100_events",
    "shots_per_100_events",
    "pressures_per_100_events",
    "tackles_per_100_events",
    "interceptions_per_100_events",
    "xg_per_100_events",
    "xt_added_per_100_events",
]


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Player metrics file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "season",
        "team",
        "player",
        "events",
        "passes_attempted",
        "passes_completed",
        "progressive_passes",
        "carries",
        "progressive_carries",
        "shots",
        "pressures",
        "tackles",
        "interceptions",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns in player metrics: {missing}"
        )

    return df


def prepare_profiles(df):
    """Create comparable event-normalized player-season profiles."""

    df = df.copy()

    numeric_columns = [
        "events",
        "passes_attempted",
        "passes_completed",
        "progressive_passes",
        "carries",
        "progressive_carries",
        "shots",
        "pressures",
        "tackles",
        "interceptions",
        "xg",
        "xt_added",
    ]

    for col in numeric_columns:
        if col not in df.columns:
            df[col] = 0

        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Keep only player-season records with a minimum event sample.
    df = df[
        (df["events"] >= MIN_EVENTS)
        & df["player"].notna()
        & df["season"].notna()
    ].copy()

    if df.empty:
        raise ValueError(
            "No player-season records meet the minimum event threshold."
        )

    # Recalculate completion rate for consistency.
    df["pass_completion_pct"] = np.where(
        df["passes_attempted"] > 0,
        df["passes_completed"] / df["passes_attempted"] * 100,
        np.nan,
    )

    # Event-normalized rates reduce, but do not eliminate,
    # differences in player participation and playing time.
    rate_definitions = {
        "progressive_passes_per_100_events": "progressive_passes",
        "progressive_carries_per_100_events": "progressive_carries",
        "shots_per_100_events": "shots",
        "pressures_per_100_events": "pressures",
        "tackles_per_100_events": "tackles",
        "interceptions_per_100_events": "interceptions",
        "xg_per_100_events": "xg",
        "xt_added_per_100_events": "xt_added",
    }

    for output_col, source_col in rate_definitions.items():
        df[output_col] = np.where(
            df["events"] > 0,
            df[source_col] / df["events"] * 100,
            np.nan,
        )

    df["player_season_id"] = (
        df["player"].astype(str)
        + " | "
        + df["season"].astype(str)
        + " | "
        + df["team"].astype(str)
    )

    return df


def create_feature_rankings(df):
    """Rank each player by individual indicators within each season."""

    ranking_metrics = [
        "pass_completion_pct",
        "progressive_passes_per_100_events",
        "progressive_carries_per_100_events",
        "shots_per_100_events",
        "pressures_per_100_events",
        "tackles_per_100_events",
        "interceptions_per_100_events",
        "xg_per_100_events",
        "xt_added_per_100_events",
    ]

    result = df[
        [
            "player_season_id",
            "player",
            "team",
            "season",
            "events",
        ] + ranking_metrics
    ].copy()

    for metric in ranking_metrics:
        result[f"{metric}_percentile"] = (
            result.groupby("season")[metric]
            .rank(pct=True, ascending=True)
            * 100
        )

    return result


def create_similarity_table(df):
    """
    Find statistically similar player-season profiles.

    This is role-agnostic because verified player position data
    is not currently included in the input dataset.
    """

    available = [
        col for col in SIMILARITY_FEATURES
        if col in df.columns
    ]

    if len(available) < 3:
        raise ValueError(
            "Not enough valid features for player similarity."
        )

    model_df = df.dropna(subset=available).copy()

    if len(model_df) < 2:
        raise ValueError(
            "Not enough player-season profiles for similarity analysis."
        )

    features = model_df[available].replace(
        [np.inf, -np.inf], np.nan
    )

    model_df = model_df.loc[features.dropna().index].copy()
    features = features.loc[model_df.index]

    if len(model_df) < 2:
        raise ValueError(
            "Not enough complete profiles after removing missing values."
        )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    similarity_matrix = cosine_similarity(scaled_features)

    rows = []

    for i in range(len(model_df)):
        current_player = model_df.iloc[i]

        candidates = []

        for j in range(len(model_df)):
            if i == j:
                continue

            candidate = model_df.iloc[j]

            # Avoid comparing a player with another season
            # of the same player.
            if (
                str(candidate["player"]).strip().lower()
                == str(current_player["player"]).strip().lower()
            ):
                continue

            candidates.append({
                "player": candidate["player"],
                "team": candidate["team"],
                "season": candidate["season"],
                "similarity_score": (similarity_matrix[i, j] + 1) / 2 * 100,
            })

        candidates.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

        for rank, candidate in enumerate(
            candidates[:TOP_SIMILAR_PLAYERS],
            start=1,
        ):
            rows.append({
                "reference_player": current_player["player"],
                "reference_team": current_player["team"],
                "reference_season": current_player["season"],
                "similarity_rank": rank,
                "similar_player": candidate["player"],
                "similar_team": candidate["team"],
                "similar_season": candidate["season"],
                "similarity_score": round(
                    candidate["similarity_score"], 2
                ),
                "comparison_type": "role-agnostic exploratory similarity",
            })

    return pd.DataFrame(rows)


def create_season_summaries(df):
    """Create a compact season-level scouting summary."""

    metrics = [
        "progressive_passes_per_100_events",
        "progressive_carries_per_100_events",
        "shots_per_100_events",
        "xg_per_100_events",
        "xt_added_per_100_events",
    ]

    summaries = []

    for season, group in df.groupby("season"):
        for metric in metrics:
            valid = group.dropna(subset=[metric])

            if valid.empty:
                continue

            top = valid.sort_values(
                metric, ascending=False
            ).head(10)

            for rank, (_, player) in enumerate(
                top.iterrows(), start=1
            ):
                summaries.append({
                    "season": season,
                    "metric": metric,
                    "rank": rank,
                    "player": player["player"],
                    "team": player["team"],
                    "value": player[metric],
                    "events": player["events"],
                })

    return pd.DataFrame(summaries)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading player-season analytics...")
    raw = load_data()

    print(f"Input records: {len(raw):,}")

    profiles = prepare_profiles(raw)

    print(f"Eligible player-season profiles: {len(profiles):,}")

    print("Creating individual performance rankings...")
    rankings = create_feature_rankings(profiles)

    print("Calculating player similarity...")
    similarities = create_similarity_table(profiles)

    print("Creating season-level scouting summaries...")
    summaries = create_season_summaries(profiles)

    outputs = {
        "player_scouting_profiles.csv": profiles,
        "player_feature_rankings.csv": rankings,
        "player_similarity.csv": similarities,
        "season_scouting_leaders.csv": summaries,
    }

    for filename, table in outputs.items():
        path = OUTPUT_DIR / filename
        table.to_csv(path, index=False)

        print(
            f"Saved: {filename} "
            f"({len(table):,} rows)"
        )

    print("\nSCOUTING ENGINE COMPLETED")
    print("=" * 60)
    print(f"Input player-season records: {len(raw):,}")
    print(f"Eligible profiles: {len(profiles):,}")
    print(f"Similarity comparisons: {len(similarities):,}")
    print(f"Season ranking records: {len(summaries):,}")
    print(f"Output folder: {OUTPUT_DIR}")

    print("\nIMPORTANT:")
    print("- Rates are per 100 recorded events, not per 90 minutes.")
    print("- Similarity is exploratory and not position-adjusted.")
    print("- Rankings are indicator-specific, not overall player ratings.")


if __name__ == "__main__":
    main()