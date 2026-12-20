"""Show initial factory routes for one validation game and player slot."""

import argparse
import sys
from contextlib import redirect_stdout
from itertools import groupby
from tempfile import TemporaryDirectory

import duckdb

from reason8.context import table
from reason8.paths import data_dir, partitioned_path
from reason8.replays import tables
from reason8.replays.codes import ENGINE_COMMANDS
from tools.mission_review import __main__ as review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=int)
    parser.add_argument("team", type=int)
    parser.add_argument(
        "--details", action="store_true", help="show each unit and first direct order"
    )
    args = parser.parse_args()
    with redirect_stdout(sys.stderr), TemporaryDirectory() as scratch:
        review.use_shared_cache()
        config = {"threads": 2, "memory_limit": "1GB", "temp_directory": scratch}
        with duckdb.connect(config=config) as db:
            review.register(db)
            try:
                rows = routes(db, match=args.match, team=args.team)
            except ValueError as error:
                parser.error(str(error))
    print(f"Game {args.match}, team {args.team} | {len(rows)} finishes | times in frames")
    show(rows, details=args.details)


def routes(db, *, match, team):
    game = db.execute("select replay,until_frame from games where match_id=?", [match]).fetchall()
    if not game:
        raise ValueError(f"Unknown validation game {match}")
    replay, end = game[0]
    for name in ("game", "events", "army_queues"):
        path = partitioned_path(data_dir() / table.STATE_AREA, f"{replay}.{name}.parquet")
        review.read_table(db, path).create_view(name, replace=True)
    teams = "select unnest(teams) as t from game"
    if not db.execute(f"select 1 from ({teams}) where not t.gaia and t.team=?", [team]).fetchall():
        raise ValueError(f"Unknown player {team} in game {match}")
    for name in (tables.COMMANDS, tables.SELECTIONS):
        path = partitioned_path(tables.tables_dir(), tables.table_name(replay[:10], name))
        records = review.read_table(db, path).filter(duckdb.ColumnExpression("replay") == replay)
        records.create_view(name, replace=True)
    for name, value in dict(match_id=match, team=team, end_frame=end).items():
        db.execute(f"set variable {name}=?", [value])
    return db.execute((review.HERE / "routes.sql").read_text()).fetchall()


def show(rows, *, details):
    for (reason, factory, _), group in groupby(rows, key=lambda row: row[:3]):
        units = [unit for _, _, _, unit in group]
        if reason:
            print(f"Unconfirmed | {reason} | {len(units)}")
        else:
            route = " -> ".join(format_order(order, details) for order in units[0]["route"])
            never = sum(unit["direct"] is None for unit in units)
            print(f"Factory {factory} | {len(units)} total, {never} no direct order | {route}")
        if not details:
            continue
        for unit in units:
            direct = format_order(unit["direct"], details) if unit["direct"] else "none"
            line = f"  {unit['key']} {unit['name']} finished {unit['finished']}"
            line += f" | first direct {direct}"
            if not reason:
                exit_move, *orders = unit["orders"]
                points = " -> ".join(
                    f"{ENGINE_COMMANDS[o['command']]}{o['params']}" for o in orders
                )
                line += f" | queue {unit['observed']} exit {exit_move['params']} | {points}"
            print(line)


def format_order(order, details):
    shift = "Shift+" if order["shift"] else ""
    params = [round(x, 2) for x in order["params"]]
    if not details and len(params) >= 3:
        params = f"({params[0]:.0f},{params[2]:.0f})"
    return f"{order['frame']} {shift}{order['command']}{params}"


if __name__ == "__main__":
    main()
