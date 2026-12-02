
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

ADVANCED_DIR = ROOT / "data" / "exports" / "advanced_analytics"
SCOUTING_DIR = ROOT / "data" / "exports" / "scouting"

st.set_page_config(
    page_title="Barça Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("FC Barcelona | Match & Scouting Intelligence")
st.caption(
    "An independent football analytics project powered by "
    "StatsBomb Open Data."
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def load_csv(path):
    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


@st.cache_data
def load_all_data():
    return {
        "team": load_csv(
            ADVANCED_DIR / "match_team_metrics.csv"
        ),
        "players": load_csv(
            ADVANCED_DIR / "player_season_metrics.csv"
        ),
        "ppda": load_csv(
            ADVANCED_DIR / "ppda_match_team.csv"
        ),
        "xt_actions": load_csv(
            ADVANCED_DIR / "xt_action_values.csv"
        ),
        "xt_grid": load_csv(
            ADVANCED_DIR / "xt_grid.csv"
        ),
        "directions": load_csv(
            ADVANCED_DIR / "direction_diagnostics.csv"
        ),
        "profiles": load_csv(
            SCOUTING_DIR / "player_scouting_profiles.csv"
        ),
        "rankings": load_csv(
            SCOUTING_DIR / "player_feature_rankings.csv"
        ),
        "similarity": load_csv(
            SCOUTING_DIR / "player_similarity.csv"
        ),
        "leaders": load_csv(
            SCOUTING_DIR / "season_scouting_leaders.csv"
        ),
    }


data = load_all_data()


# ---------------------------------------------------------
# VALIDATE INPUT FILES
# ---------------------------------------------------------

required_files = [
    "team",
    "players",
    "ppda",
    "xt_actions",
    "xt_grid",
    "profiles",
    "rankings",
    "similarity",
    "leaders",
]

missing_files = [
    name for name in required_files
    if data[name].empty
]

if missing_files:
    st.error(
        "Some dashboard datasets are missing or empty: "
        + ", ".join(missing_files)
    )

    st.info(
        "Run the advanced analytics and scouting modules first. "
        "Then refresh this dashboard."
    )

    st.stop()


team = data["team"]
players = data["players"]
ppda = data["ppda"]
xt_actions = data["xt_actions"]
xt_grid = data["xt_grid"]
profiles = data["profiles"]
rankings = data["rankings"]
similarity = data["similarity"]
leaders = data["leaders"]


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def is_barcelona(value):
    return "barcelona" in str(value).lower()


def barcelona_teams(frame, column="team"):
    if column not in frame.columns:
        return frame.iloc[0:0]

    return frame[
        frame[column].astype(str).apply(is_barcelona)
    ].copy()


def format_number(value):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.0f}"


def format_decimal(value, digits=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{digits}f}"


def metric_chart(frame, x, y, title, color=None):
    fig = px.bar(
        frame,
        x=x,
        y=y,
        color=color,
        title=title,
        template="plotly_dark",
    )

    fig.update_layout(
        height=400,
        xaxis_title="",
        yaxis_title="",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Match Analysis",
        "Player Scouting",
        "Player Similarity",
        "Season Trends",
        "xT Explorer",
        "Data Coverage",
    ],
)

st.sidebar.divider()

st.sidebar.caption("PROJECT DATA")
st.sidebar.write("StatsBomb Open Data")
st.sidebar.write("525 discovered matches")
st.sidebar.write("18 seasons available")

st.sidebar.divider()

st.sidebar.caption(
    "Independent student analytics project. "
    "Not affiliated with FC Barcelona or StatsBomb."
)


# =========================================================
# PAGE 1: OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Platform Overview")

    barca_team = barcelona_teams(team)

    match_count = (
        barca_team["match_id"].nunique()
        if not barca_team.empty else 0
    )

    total_events = (
        int(barca_team["events"].sum())
        if not barca_team.empty else 0
    )

    player_count = profiles["player"].nunique()

    season_count = profiles["season"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Barcelona Matches", format_number(match_count))
    c2.metric("Recorded Team Events", format_number(total_events))
    c3.metric("Unique Players", format_number(player_count))
    c4.metric("Seasons", format_number(season_count))

    st.divider()

    st.subheader("Season Coverage")

    coverage = (
        barca_team.groupby("season")
        .agg(
            matches=("match_id", "nunique"),
            events=("events", "sum"),
        )
        .reset_index()
    )

    coverage = coverage.sort_values("season")

    fig = px.bar(
        coverage,
        x="season",
        y="matches",
        title="Barcelona Matches by Season",
        template="plotly_dark",
        hover_data=["events"],
    )

    fig.update_layout(height=420)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance Snapshot")

    if not barca_team.empty:
        summary = (
            barca_team.groupby("season")
            .agg(
                average_xg=("xg", "mean"),
                average_shots=("shots", "mean"),
                average_pass_completion=(
                    "pass_completion_pct", "mean"
                ),
            )
            .reset_index()
        )

        st.dataframe(
            summary.sort_values("season", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    st.info(
        "The overview summarizes available Barcelona event records. "
        "Match counts refer to the loaded open-data sample, "
        "not the club's complete historical fixture list."
    )


# =========================================================
# PAGE 2: MATCH ANALYSIS
# =========================================================

elif page == "Match Analysis":

    st.header("Match Analysis")

    barca_team = barcelona_teams(team)

    if barca_team.empty:
        st.warning("No Barcelona team records found.")
        st.stop()

    match_options = sorted(
        barca_team["match_id"].dropna().unique(),
        reverse=True,
    )

    selected_match = st.selectbox(
        "Select Match ID",
        match_options,
    )

    match_data = team[
        team["match_id"] == selected_match
    ].copy()

    st.subheader(f"Match ID: {selected_match}")

    st.dataframe(
        match_data[
            [
                "team",
                "season",
                "events",
                "passes_attempted",
                "passes_completed",
                "pass_completion_pct",
                "progressive_passes",
                "shots",
                "xg",
                "goals",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Passing Comparison")

    fig = px.bar(
        match_data,
        x="team",
        y=["passes_completed", "passes_attempted"],
        barmode="group",
        template="plotly_dark",
        title="Passes Attempted and Completed",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Shooting Comparison")

    fig = px.bar(
        match_data,
        x="team",
        y=["shots", "xg", "goals"],
        barmode="group",
        template="plotly_dark",
        title="Shots, Expected Goals and Goals",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("PPDA")

    ppda_match = ppda[
        ppda["match_id"] == selected_match
    ].copy()

    if not ppda_match.empty:
        st.dataframe(
            ppda_match[
                [
                    "defending_team",
                    "opposition_passes_in_zone",
                    "defensive_actions_in_zone",
                    "ppda",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Lower PPDA indicates more defensive actions relative "
            "to opposition passes under this project's definition. "
            "Only sufficiently reliable direction estimates are used."
        )
    else:
        st.warning("No PPDA data available for this match.")


# =========================================================
# PAGE 3: PLAYER SCOUTING
# =========================================================

elif page == "Player Scouting":

    st.header("Player Scouting")

    st.caption(
        "Explore player-season profiles and event-normalized indicators."
    )

    season_options = sorted(
        profiles["season"].dropna().unique(),
        reverse=True,
    )

    selected_season = st.selectbox(
        "Season",
        ["All Seasons"] + list(season_options),
    )

    filtered = profiles.copy()

    if selected_season != "All Seasons":
        filtered = filtered[
            filtered["season"] == selected_season
        ]

    team_options = sorted(
        filtered["team"].dropna().unique()
    )

    selected_team = st.selectbox(
        "Team",
        ["All Teams"] + list(team_options),
    )

    if selected_team != "All Teams":
        filtered = filtered[
            filtered["team"] == selected_team
        ]

    metric_options = {
        "Progressive Passes / 100 Events":
            "progressive_passes_per_100_events",
        "Progressive Carries / 100 Events":
            "progressive_carries_per_100_events",
        "Shots / 100 Events":
            "shots_per_100_events",
        "Expected Goals / 100 Events":
            "xg_per_100_events",
        "Expected Threat Added / 100 Events":
            "xt_added_per_100_events",
        "Pass Completion (%)":
            "pass_completion_pct",
        "Pressures / 100 Events":
            "pressures_per_100_events",
    }

    selected_metric = st.selectbox(
        "Performance Indicator",
        list(metric_options.keys()),
    )

    metric_column = metric_options[selected_metric]

    if metric_column not in filtered.columns:
        st.error(f"Metric unavailable: {metric_column}")
        st.stop()

    leaderboard = (
        filtered.sort_values(
            metric_column,
            ascending=False,
        )
        .head(20)
    )

    st.subheader(f"Top Players — {selected_metric}")

    st.dataframe(
        leaderboard[
            [
                "player",
                "team",
                "season",
                "events",
                metric_column,
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    fig = px.bar(
        leaderboard.head(15).sort_values(metric_column),
        x=metric_column,
        y="player",
        color="team",
        orientation="h",
        template="plotly_dark",
        title=f"Top 15 — {selected_metric}",
    )

    fig.update_layout(height=600)

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Individual Player Profile")

    player_options = sorted(
        filtered["player_season_id"].dropna().unique()
    )

    if player_options:
        selected_profile = st.selectbox(
            "Select Player-Season Profile",
            player_options,
        )

        profile = filtered[
            filtered["player_season_id"] == selected_profile
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric("Player", str(profile["player"]))
        b.metric("Team", str(profile["team"]))
        c.metric("Season", str(profile["season"]))
        d.metric("Recorded Events", format_number(profile["events"]))

        display_metrics = [
            "pass_completion_pct",
            "progressive_passes_per_100_events",
            "progressive_carries_per_100_events",
            "shots_per_100_events",
            "xg_per_100_events",
            "xt_added_per_100_events",
            "pressures_per_100_events",
        ]

        available_metrics = [
            col for col in display_metrics
            if col in profile.index
        ]

        profile_table = pd.DataFrame({
            "Metric": available_metrics,
            "Value": [
                profile[col] for col in available_metrics
            ],
        })

        st.dataframe(
            profile_table,
            use_container_width=True,
            hide_index=True,
        )

    st.warning(
        "These are event-normalized statistics, not per-90 metrics. "
        "Rankings are not adjusted for player position, age, role, "
        "or minutes played."
    )


# =========================================================
# PAGE 4: PLAYER SIMILARITY
# =========================================================

elif page == "Player Similarity":

    st.header("Player Similarity Explorer")

    st.caption(
        "Find statistically similar player-season profiles "
        "using the current event-based feature set."
    )

    profile_options = sorted(
        profiles["player_season_id"].dropna().unique()
    )

    selected_profile = st.selectbox(
        "Choose Reference Player",
        profile_options,
    )

    reference = profiles[
        profiles["player_season_id"] == selected_profile
    ].iloc[0]

    st.subheader(
        f"{reference['player']} — {reference['season']}"
    )

    results = similarity[
        (
            similarity["reference_player"]
            == reference["player"]
        )
        & (
            similarity["reference_team"]
            == reference["team"]
        )
        & (
            similarity["reference_season"]
            == reference["season"]
        )
    ].sort_values("similarity_rank")

    if results.empty:
        st.warning("No similar-player records found.")
    else:
        st.dataframe(
            results[
                [
                    "similarity_rank",
                    "similar_player",
                    "similar_team",
                    "similar_season",
                    "similarity_score",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        fig = px.bar(
            results,
            x="similarity_score",
            y="similar_player",
            color="similar_team",
            orientation="h",
            template="plotly_dark",
            title="Most Similar Statistical Profiles",
        )

        fig.update_layout(height=400)

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Similarity is exploratory and role-agnostic. "
        "It is not a probability of success, a transfer recommendation, "
        "or proof that players perform the same tactical role."
    )


# =========================================================
# PAGE 5: SEASON TRENDS
# =========================================================

elif page == "Season Trends":

    st.header("Season Performance Trends")

    barca_team = barcelona_teams(team)

    if barca_team.empty:
        st.warning("No Barcelona records found.")
        st.stop()

    trend_options = {
        "Average xG per Match": "xg",
        "Average Shots per Match": "shots",
        "Average Pass Completion (%)": "pass_completion_pct",
        "Average Progressive Passes": "progressive_passes",
        "Average Progressive Carries": "progressive_carries",
        "Average PPDA": None,
    }

    selected_trend = st.selectbox(
        "Choose Indicator",
        list(trend_options.keys()),
    )

    if selected_trend == "Average PPDA":
        barca_ppda = ppda[
            ppda["defending_team"].astype(str).apply(is_barcelona)
        ]

        trend = (
            barca_ppda.groupby("season")["ppda"]
            .mean()
            .reset_index()
        )

        y_column = "ppda"

    else:
        source_column = trend_options[selected_trend]

        trend = (
            barca_team.groupby("season")[source_column]
            .mean()
            .reset_index()
        )

        y_column = source_column

    trend = trend.sort_values("season")

    fig = px.line(
        trend,
        x="season",
        y=y_column,
        markers=True,
        template="plotly_dark",
        title=selected_trend,
    )

    fig.update_layout(height=500)

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Season Summary")

    st.dataframe(
        trend,
        use_container_width=True,
        hide_index=True,
    )


# =========================================================
# PAGE 6: EXPECTED THREAT EXPLORER
# =========================================================

elif page == "xT Explorer":

    st.header("Expected Threat (xT) Explorer")

    st.caption(
        "Explore the empirical 16 × 12 expected-threat grid "
        "fitted from the available event dataset."
    )

    grid = xt_grid.copy()

    required_grid_columns = [
        "x_bin",
        "y_bin",
        "xt_value",
    ]

    if not all(col in grid.columns for col in required_grid_columns):
        st.error("The xT grid does not have the expected columns.")
        st.stop()

    pivot = grid.pivot(
        index="y_bin",
        columns="x_bin",
        values="xt_value",
    ).sort_index(ascending=False)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            colorscale="Viridis",
            colorbar=dict(title="xT"),
            hovertemplate=(
                "X zone: %{x}<br>"
                "Y zone: %{y}<br>"
                "xT: %{z:.5f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Expected Threat Pitch Grid",
        template="plotly_dark",
        height=550,
        xaxis_title="Attacking direction →",
        yaxis_title="Pitch width zone",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Most Threatening Actions")

    top_actions = xt_actions.sort_values(
        "xt_added",
        ascending=False,
    ).head(20)

    st.dataframe(
        top_actions[
            [
                "season",
                "team",
                "player",
                "action",
                "xt_start",
                "xt_end",
                "xt_added",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Positive xT indicates an action ending in a more threatening "
        "zone according to this fitted model. It does not directly "
        "mean the action created a shot or goal."
    )


# =========================================================
# PAGE 7: DATA COVERAGE
# =========================================================

elif page == "Data Coverage":

    st.header("Dataset & Methodology")

    st.subheader("Loaded Dataset Sizes")

    dataset_sizes = pd.DataFrame({
        "Dataset": [
            "Match team metrics",
            "Player season metrics",
            "PPDA",
            "xT actions",
            "xT grid",
            "Player scouting profiles",
            "Player similarity",
            "Season leaders",
        ],
        "Rows": [
            len(data["team"]),
            len(data["players"]),
            len(data["ppda"]),
            len(data["xt_actions"]),
            len(data["xt_grid"]),
            len(data["profiles"]),
            len(data["similarity"]),
            len(data["leaders"]),
        ],
    })

    st.dataframe(
        dataset_sizes,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Season Coverage")

    coverage = (
        team.groupby("season")
        .agg(
            matches=("match_id", "nunique"),
            event_records=("events", "sum"),
        )
        .reset_index()
        .sort_values("season")
    )

    st.dataframe(
        coverage,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Direction Reliability")

    if not data["directions"].empty:
        directions = data["directions"]

        if "direction_reliable" in directions.columns:
            reliable_count = int(
                directions["direction_reliable"].sum()
            )

            total_count = len(directions)

            st.metric(
                "Reliable Direction Estimates",
                f"{reliable_count:,} / {total_count:,}",
            )

            st.dataframe(
                directions.head(30),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Analytical Limitations")

    st.markdown(
        """
        - The dataset is a sample of available StatsBomb Open Data.
        - Event data is not player-tracking data.
        - Progressive actions use a project-defined 10-metre threshold.
        - PPDA uses the project's documented event filters.
        - xT is an empirical model fitted on this dataset.
        - Attacking direction is inferred and has varying reliability.
        - Player statistics are not per-90 metrics.
        - Player similarity is exploratory and not position-adjusted.
        - This platform is independent and is not affiliated with
          FC Barcelona or StatsBomb.
        """
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "BARÇA INTELLIGENCE | Independent Football Analytics Portfolio "
    "| Built with Python, Pandas, DuckDB, Scikit-learn, "
    "Streamlit and Plotly."
)