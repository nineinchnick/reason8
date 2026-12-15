"""Run extracted fights with a live stock opponent on the orb experiment host."""

import argparse
import json
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from reason8.bot import budget, events
from reason8.evaluation.scenario import load_scenario, scenario_script
from reason8.headless import run
from reason8.headless.state import read_records

ROOT = Path(__file__).resolve().parent
GAME = "Beyond All Reason test-32018-ad135b9"
OPTIONS = dict(army_control="general", general_retreat="learned", general_retreat_cut="0.80")


def batch(engine, split, seeds, options, jobs=2):
    if jobs not in (1, 2):
        raise ValueError("The orb screen reserves at most two engine slots")
    paths = sorted((ROOT / split).glob("*.toml"))
    if not paths:
        raise ValueError(split)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(play, path, seed, engine, options) for seed in seeds for path in paths]
        return [task.result() for task in tasks]


def play(path, seed, engine, options):
    fight = load_scenario(str(path))
    script = scenario_script(fight, game=GAME, ai="Reason8", seed=seed, options=OPTIONS | options)
    script = script.replace(
        "Name=Scripted; ShortName=NullAI; Version=0.1;",
        "Name=BARb; ShortName=BARb; Version=stable;",
    ).replace("1:cheat 1|2:godmode 3|", "")
    if "NullAI" in script or "godmode" in script or fight.enemy.orders:
        raise ValueError(script)
    folder = Path(tempfile.mkdtemp(dir=Path.cwd(), prefix=path.stem))
    target = folder / "script.txt"
    target.write_text(script)
    state = folder / "state.jsonl"
    result = run.play(
        argparse.Namespace(
            data_dir=Path.home() / "data/bar",
            engine_dir=engine,
            run_dir=folder / "run",
            keep=True,
            speed=100,
            threads=1,
            timeout=120,
            widget=[],
            set=[],
            var=[],
            snapshots=True,
            snapshot_seconds=5,
            max_frame=0,
            out=state,
            target=target,
        )
    )
    if result["exit_code"] or result["timed_out"] or result["frames"] < fight.frames - 1:
        raise RuntimeError(folder, result)
    row = score(folder, engine)
    if options.get("tactical_officer", "off") != "off" and not row["ticks"]:
        raise RuntimeError("Officer did not run", folder)
    row.update(fight=path.stem, seed=seed, options=options)
    print(json.dumps(row), flush=True)
    shutil.rmtree(folder)
    return row


def score(folder, engine):
    log = folder / "run/infolog.txt"
    text = log.read_text(errors="replace")
    if "<BARbarIAn-stable>: Load script:" not in text:
        raise RuntimeError("Stock BARb did not load", folder)
    officer = re.search(
        r"officer ticks (\d+) max_ms ([\d.]+) local (\d+) move (\d+) advance (\d+) focus (\d+)",
        text,
    )
    records = events.load(log, ("Reason8",), teams={0})
    totals = {event.kind: event.fields() for event in records.events}
    governor = budget.governor_events(records.events)
    if 0 not in governor or "general_retreats" not in totals:
        raise RuntimeError(folder, totals.keys(), governor)
    retreats = totals["general_retreats"]
    general = totals.get("general_times", {})
    types = json.loads(
        (engine / "AI/Skirmish/Reason8/0.1/reason8/army_general/unit_classes.json").read_text()
    )
    starts = [
        (event.unit, event.frame)
        for event in records.events
        if event.kind == "general_retreat_start"
    ]
    if len(starts) != retreats["started"]:
        raise RuntimeError("Missing accepted retreat records", folder)
    exposed = []
    deaths = []
    losses = [0, 0]
    for event in read_records(folder / "state.jsonl"):
        if event["t"] == "header":
            names = event["unitdefs"]
        if event["t"] == "finished" and event["team"] == 0 and event["f"] < 30:
            if types[names[str(event["d"])]]["class"] in ("raider", "artillery", "assault"):
                exposed.append(event["u"])
        if event["t"] == "destroyed" and event["team"] == 0:
            deaths.append((event["u"], event["f"]))
        if (
            event["t"] != "destroyed"
            or not event.get("built")
            or event.get("reclaimed")
            or event["team"] not in (0, 1)
        ):
            continue
        unit = types[names[str(event["d"])]]
        if unit["class"] in ("raider", "artillery", "assault", "defence"):
            losses[event["team"]] += unit["metal"]
    if not exposed:
        raise RuntimeError("No mobile fighters in opening loadout", folder)
    return dict(
        **survival(exposed, starts, deaths),
        live_peak=governor[0]["windows"]["5 min"]["most"],
        ticks=int(officer[1]) if officer else 0,
        officer_ms=float(officer[2]) if officer else 0,
        local=int(officer[3]) if officer else 0,
        move=int(officer[4]) if officer else 0,
        advance=int(officer[5]) if officer else 0,
        focus=int(officer[6]) if officer else 0,
        lost=losses[0],
        destroyed=losses[1],
        started=retreats["started"],
        died=retreats["lost"],
        active=retreats["at_end"],
        governor=governor[0]["problems"],
        max_ms=max(retreats["max_ms"], general.get("max_ms", 0)),
        decisions=general.get("decisions", 0),
    )


def survival(exposed, starts, deaths):
    with duckdb.connect(config={"threads": 1}) as connection:
        connection.execute("create table events(unit_id integer, frame integer, kind varchar)")
        connection.executemany(
            "insert into events values (?, ?, ?)",
            [
                *((unit, 0, "exposed") for unit in exposed),
                *((unit, frame, "start") for unit, frame in starts),
                *((unit, frame, "death") for unit, frame in deaths),
            ],
        )
        result = connection.execute((ROOT / "survival.sql").read_text())
        return dict(
            zip((column[0] for column in result.description), result.fetchone(), strict=True)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("split", choices=("train", "held"))
    parser.add_argument("repeats", type=int)
    parser.add_argument("--first-seed", type=int, default=1)
    args = parser.parse_args()
    batch(args.engine, args.split, range(args.first_seed, args.first_seed + args.repeats), {})
