"""Reproduce the five-minute closing screen from saved cortex-first slot B draws.

    uv run python -m tools.general_closing DRAW ENGINE OUT --seed 1 [--blend 0.25]

Use the saved game directory (seed 2) for DRAW and an engine copy with the
corresponding bundle and BARbLimited installed. Omit --blend for the shipped
general. The scenario starts a fresh game with the finished units at 30:00,
without their orders, health history, resources or remembered contacts.
"""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import duckdb

from reason8 import paths
from reason8.bot import events
from reason8.evaluation import games
from reason8.game.maps import encode_option
from reason8.headless import run, tables

SQL = Path(__file__).parent / "sql" / "general_closing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draw", type=Path)
    parser.add_argument("engine", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--blend", choices=("0.0", "0.25", "0.50"))
    args = parser.parse_args()
    script, count = start_script(args.draw, args.seed, args.blend)
    args.out.mkdir(parents=True)
    (args.out / "script.txt").write_text(script)
    play(args.engine, args.out)
    result = score(args.out)
    if result["spawned"] != count:
        raise ValueError("The game did not spawn the saved loadout")
    weight = float(args.blend or 0)
    if result["weights"] != [weight]:
        raise ValueError("The general did not use the requested weight")
    (args.out / "stats.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def start_script(draw, seed, blend):
    source = json.loads((draw / "result.json").read_text())
    if (
        source["identity"]["ais"] != ["BARbLimited", "Reason8"]
        or source["outcome"]["winner_ai"] != "draw"
    ):
        raise ValueError("Expected a saved draw with Reason8 on side 1")
    with duckdb.connect(config={"threads": 1}) as connection:
        units = connection.execute(
            (SQL / "loadout.sql").read_text(), [str(draw / "state.units.parquet")]
        ).fetchall()
    loadout = [dict(name=unit, x=x, z=z, y=0, rot=0, team=team) for unit, x, z, team in units]
    script = (draw / "script.txt").read_text()
    if (
        not units
        or "FixedRNGSeed=2;" not in script
        or "debugcommands=81000:quitforce;" not in script
        or script.count("log_inputs=on;") != 8
    ):
        raise ValueError("Expected a 30-minute snapshot and the original seed 2 full-game script")
    options = "log_inputs=off;"
    if blend is not None:
        options += f" clamp_game_time=off; general_objective_blend=fixed:{blend};"
    scenario = encode_option({"unitloadout": loadout})
    script = (
        script.replace("FixedRNGSeed=2;", f"FixedRNGSeed={seed};")
        .replace(
            "debugcommands=81000:quitforce;",
            f"debugcommands=9000:quitforce;\n\t\tscenariooptions={scenario};",
        )
        .replace("log_inputs=on;", options)
    )
    return script, len(units)


def play(engine, out):
    state = out / "state.jsonl"
    arguments = argparse.Namespace(
        data_dir=str(paths.data_dir() / "bar"),
        engine_dir=str(engine),
        run_dir=str(out / "run"),
        keep=True,
        speed=games.SPEED,
        threads=games.WORKER_THREADS,
        timeout=600,
        widget=[],
        set=[],
        var=[],
        snapshots=True,
        snapshot_seconds=games.SNAPSHOT_SECONDS,
        max_frame=0,
        out=str(state),
        target=str(out / "script.txt"),
    )
    result = run.play(arguments)
    (out / "played.json").write_text(json.dumps(result, indent=2) + "\n")
    outcome = games.read_outcome(state)
    if (
        result["exit_code"]
        or result["timed_out"]
        or result["desyncs"]
        or not outcome
        or (outcome["end_frame"] < 8999 and outcome["end_reason"] != "gameover")
    ):
        raise RuntimeError(f"Incomplete scenario in {out}")
    compressed = out / "state.jsonl.gz"
    with state.open("rb") as source, gzip.open(compressed, "wb", compresslevel=1) as target:
        shutil.copyfileobj(source, target)
    tables.convert(compressed)
    state.unlink()
    (out / "run" / run.STATE_FILE).unlink(missing_ok=True)
    shutil.rmtree(out / "run" / "cache", ignore_errors=True)


def score(out):
    with duckdb.connect(config={"threads": 1}) as connection:
        kinds = paths.data_dir() / "datasets" / "army_v5" / "unit_classes.parquet"
        for name in ("units", "events", "unit_damage", "visibility", "kinds"):
            path = kinds if name == "kinds" else out / f"state.{name}.parquet"
            connection.execute(
                f"create temp table {name} as select * from read_parquet(?, file_row_number=true)",
                [str(path)],
            )
        measurements = connection.execute((SQL / "score.sql").read_text())
        result = dict(
            zip(
                [column[0] for column in measurements.description],
                measurements.fetchone(),
                strict=True,
            )
        )
    decisions = [
        event
        for path in (out / "run/reason8/events").glob("*_Reason8.jsonl")
        for event in events.read_file(path).events
        if event.kind == "general_decision"
    ]
    return dict(
        result,
        decisions=len(decisions),
        weights=sorted({event.objective_blend for event in decisions}),
        teams=len({event.team for event in decisions}),
        slow=sum(event.ms > 50 for event in decisions),
    )


if __name__ == "__main__":
    main()
