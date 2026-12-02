
"""
Barca Intelligence
Match Analytics - First Statistical Analysis
"""

from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "barca_intelligence.duckdb"
)


def analyse_match():

    print("\n" + "=" * 70)
    print("BARCA INTELLIGENCE - MATCH ANALYTICS")
    print("Real Madrid 0-5 Barcelona | 17 February 1974")
    print("=" * 70)

    if not DATABASE_FILE.exists():
        print("\nERROR: DuckDB database not found.")
        return

    connection = duckdb.connect(str(DATABASE_FILE), read_only=True)

    try:
        # 1. Dataset overview
        print("\n[1] DATASET OVERVIEW")
        print("-" * 70)

        overview = connection.execute("""
            SELECT
                COUNT(*) AS total_events,
                COUNT(DISTINCT team) AS total_teams,
                COUNT(DISTINCT player) AS total_players,
                COUNT(DISTINCT period) AS total_periods
            FROM raw_events
        """).df()

        print(overview.to_string(index=False))

        # 2. Team event distribution
        print("\n[2] TEAM EVENT DISTRIBUTION")
        print("-" * 70)

        team_stats = connection.execute("""
            SELECT
                team,
                COUNT(*) AS total_events,
                COUNT(*) FILTER (WHERE type = 'Pass') AS passes,
                COUNT(*) FILTER (WHERE type = 'Carry') AS carries,
                COUNT(*) FILTER (WHERE type = 'Pressure') AS pressures,
                COUNT(*) FILTER (WHERE type = 'Ball Recovery') AS recoveries
            FROM raw_events
            WHERE team IS NOT NULL
            GROUP BY team
            ORDER BY total_events DESC
        """).df()

        print(team_stats.to_string(index=False))

        # 3. Barcelona passing overview
        print("\n[3] BARCELONA PASSING OVERVIEW")
        print("-" * 70)

        passing_stats = connection.execute("""
            SELECT
                COUNT(*) AS total_pass_events,
                COUNT(*) FILTER (
                    WHERE pass_outcome IS NULL
                ) AS completed_pass_events,
                COUNT(*) FILTER (
                    WHERE pass_outcome IS NOT NULL
                ) AS unsuccessful_pass_events
            FROM raw_events
            WHERE team = 'Barcelona'
              AND type = 'Pass'
        """).df()

        print(passing_stats.to_string(index=False))

        # 4. Most active Barcelona players by event count
        print("\n[4] MOST ACTIVE BARCELONA PLAYERS")
        print("-" * 70)

        player_stats = connection.execute("""
            SELECT
                player,
                COUNT(*) AS total_events,
                COUNT(*) FILTER (WHERE type = 'Pass') AS passes,
                COUNT(*) FILTER (WHERE type = 'Carry') AS carries
            FROM raw_events
            WHERE team = 'Barcelona'
              AND player IS NOT NULL
            GROUP BY player
            ORDER BY total_events DESC
            LIMIT 10
        """).df()

        print(player_stats.to_string(index=False))

        # 5. Event type distribution
        print("\n[5] TOP 15 MATCH EVENT TYPES")
        print("-" * 70)

        event_distribution = connection.execute("""
            SELECT
                type,
                COUNT(*) AS event_count
            FROM raw_events
            GROUP BY type
            ORDER BY event_count DESC
            LIMIT 15
        """).df()

        print(event_distribution.to_string(index=False))

        print("\n" + "=" * 70)
        print("MATCH ANALYSIS COMPLETED")
        print("=" * 70)

    finally:
        connection.close()


if __name__ == "__main__":
    analyse_match()