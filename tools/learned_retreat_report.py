"""Print the tables of the learned-retreat study over the hit seconds of
`tools/learned_retreat_data.py`, as aligned Markdown.

    uv run python -m tools.learned_retreat_report data/scratch/learned-retreat/players

`--role Reason8` keeps one AI's units in the games of a diagnostic arm.
"""

import argparse
import re
from pathlib import Path

import duckdb

from reason8.markdown import table

SQL = Path(__file__).parent / "sql" / "learned_retreat"
GROUND = "class in ('raider', 'assault', 'artillery', 'antiair', 'support', 'naval')"
#: (title, query, split column, moments)
TABLES = (
    ("Fight entries by class", "leave_rates", "class", "starts_episode"),
    (
        "Fight entries, ground and naval, by game minute",
        "leave_rates",
        "minute_band",
        f"starts_episode and {GROUND}",
    ),
    (
        "Fight entries, ground and naval, by map",
        "leave_rates",
        "map",
        f"starts_episode and {GROUND}",
    ),
    (
        "Fight entries, ground and naval, by player skill",
        "leave_rates",
        "skill_band",
        f"starts_episode and {GROUND}",
    ),
    ("Hit seconds, ground and naval, by health", "leave_rates", "health_band", GROUND),
    ("Hit seconds, ground and naval, by local balance seen", "leave_rates", "balance", GROUND),
    (
        "Hit seconds, ground and naval, at most 50% health, by local balance seen",
        "leave_rates",
        "balance",
        f"{GROUND} and health_pct <= 50",
    ),
    (
        "Threshold crossings (the rule's retreats) by class",
        "leave_rates",
        "class",
        "crosses_threshold",
    ),
    (
        "Outcomes after fight entries, ground and naval, by balance seen",
        "outcomes",
        "balance",
        f"starts_episode and {GROUND}",
    ),
    (
        "Outcomes after threshold crossings, ground and naval, by balance seen",
        "outcomes",
        "balance",
        f"crosses_threshold and {GROUND}",
    ),
    (
        "New orders within 5 s of a fight entry, ground and naval, by balance seen",
        "order_direction",
        "balance",
        f"starts_episode and {GROUND}",
    ),
    (
        "New orders within 5 s of a threshold crossing, ground and naval, by class",
        "order_direction",
        "class",
        f"crosses_threshold and {GROUND}",
    ),
    ("Per player and game, ground and naval, by map", "per_game", "map", GROUND),
    ("Per player and game, all army, by map", "per_game", "map", "true"),
)
#: Tables for a diagnostic arm's games (`--arm`).
ARM_TABLES = (
    ("Rule triggers by class", "retreat_deaths", "class", "crosses_threshold"),
    (
        "Rule triggers, ground and naval, by whether the unit died within 60 s",
        "retreat_deaths",
        "died_60s",
        f"crosses_threshold and {GROUND}",
    ),
    (
        "Rule triggers, ground and naval, by balance seen",
        "retreat_deaths",
        "balance",
        f"crosses_threshold and {GROUND}",
    ),
    (
        "Rule triggers, ground and naval, by distance from start",
        "retreat_deaths",
        "least(floor(home_distance / 2000) * 2000, 8000)",
        f"crosses_threshold and {GROUND}",
    ),
    (
        "Rule triggers, ground and naval, by health",
        "retreat_deaths",
        "health_band",
        f"crosses_threshold and {GROUND}",
    ),
    ("Fight entries by class", "leave_rates", "class", "starts_episode"),
    ("Per player and game, all army", "per_game", "'all'", "true"),
    (
        "Net metal after rule triggers, ground and naval, by balance seen",
        "crossing_net",
        "balance",
        f"crosses_threshold and {GROUND}",
    ),
    (
        "Net metal after rule triggers, ground and naval, by class",
        "crossing_net",
        "class",
        f"crosses_threshold and {GROUND}",
    ),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--role")
    parser.add_argument("--arm", action="store_true", help="a diagnostic arm's tables")
    parser.add_argument("--memory", default="3GB")
    args = parser.parse_args(argv)

    connection = duckdb.connect(config={"memory_limit": args.memory, "threads": 4})
    connection.execute(
        "set variable seconds_glob = $glob", {"glob": str(args.folder / "seconds-*.parquet")}
    )
    connection.execute("set variable games_file = $f", {"f": str(args.folder / "games.parquet")})
    connection.execute("set variable teams_file = $f", {"f": str(args.folder / "teams.parquet")})
    connection.execute((SQL / "03_moments.sql").read_text())
    queries = named_queries((SQL / "04_base_rates.sql").read_text())
    role = f" and role = '{args.role}'" if args.role else ""
    for title, name, by, moments in ARM_TABLES if args.arm else TABLES:
        result = connection.sql(queries[name].format(by=by, moments=f"({moments}){role}"))
        print(f"### {title}\n")
        print("\n".join(table(result.columns, [list(row) for row in result.fetchall()])))
        print()


def named_queries(text: str) -> dict[str, str]:
    parts = re.split(r"^-- name: (\w+)\n", text, flags=re.MULTILINE)
    return {
        name: body.strip().rstrip(";") for name, body in zip(parts[1::2], parts[2::2], strict=True)
    }


if __name__ == "__main__":
    main()
