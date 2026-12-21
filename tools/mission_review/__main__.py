"""Export a portable blind review of player missions from saved validation games."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import random
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from reason8.analysis import unit_classes
from reason8.army import orders
from reason8.context import army, policy, table
from reason8.game.package import game_packages, read_package
from reason8.game.terrain import map_heights
from reason8.headless.tables import expand_queues
from reason8.paths import REPO_ROOT, data_dir, partitioned_path
from reason8.replays.codes import BAR_CUSTOM_COMMANDS, ENGINE_COMMANDS
from reason8.replays.replay import GAME_SPEED
from reason8.replays.tables import OPTION

HERE = Path(__file__).parent


@dataclass(frozen=True, kw_only=True)
class Window:
    match: int
    team: int
    start: int
    end: int
    sample: str


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--random", type=int, default=3, help="number of distinct validation games")
    parser.add_argument("--seconds", type=int, default=60, help="duration of each random clip")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clip", action="append", default=[], metavar="MATCH:TEAM:START_S:END_S")
    parser.add_argument(
        "--objectives", type=Path, help="player-objectives output directory for post-review marks"
    )
    parser.add_argument(
        "--predictions", type=Path, help="replace built-in guesses with a JSON list"
    )
    parser.add_argument(
        "--reference", type=Path, help="include an exported review of the same clips"
    )
    args = parser.parse_args()
    use_shared_cache()
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        register(db)
        games = db.sql("select match_id,until_frame from games order by match_id").fetchall()
        windows = sample(games, count=args.random, seconds=args.seconds, seed=args.seed)
        for spec in args.clip:
            match, team, start, end = map(int, spec.split(":"))
            windows.append(
                Window(
                    match=match,
                    team=team,
                    start=start * GAME_SPEED,
                    end=end * GAME_SPEED,
                    sample="selected",
                )
            )
        if not windows:
            parser.error("Choose at least one random or selected clip")
        if len({window.match for window in windows}) != len(windows):
            parser.error("Use a separate export for repeated games to keep reviews independent")
        clips, originals = [], []
        for window in windows:
            clips.append(read_clip(db, window))
            originals.append(read_original_orders(db, window))
        milestones = read_milestones(db, windows, directory=args.objectives)
    if args.predictions:
        replace_predictions(clips, json.loads(args.predictions.read_text()))
    reference = json.loads(args.reference.read_text()) if args.reference else None
    write_review(
        args.output, clips, originals=originals, milestones=milestones, saved_review=reference
    )


def use_shared_cache():
    if os.environ.get("REASON8_DATA_DIR") or army.dataset_dir().exists():
        return
    if not (REPO_ROOT / ".git").is_file():
        return
    try:
        worktrees = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "list", "--porcelain", "-z"],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError, subprocess.CalledProcessError:
        return
    # Git lists the main checkout first. Use one root for all tables, maps and packages.
    main = worktrees.stdout.partition("\0")[0].removeprefix("worktree ")
    shared = Path(main) / "data"
    games = army.dataset_dir().relative_to(data_dir()) / "games.parquet"
    if (shared / games).is_file():
        os.environ["REASON8_DATA_DIR"] = str(shared)
        print(f"Reading shared replay data from {shared}")


def register(db):
    directory = army.dataset_dir()
    games = read_table(db, directory / "games.parquet")
    games.filter("split='validation'").create_view("games")
    read_table(db, directory / "unit_classes.parquet").create_view("types")
    read_table(db, directory / "steps/validation.parquet").create_view("steps")
    for name in ("units", "positions", "places", "sight", "work", "features"):
        path = policy.dataset_dir() / f"timelines/{name}/validation.parquet"
        read_table(db, path).create_view(name)


def read_table(db, path):
    if not path.is_file():
        raise SystemExit(
            f"Missing replay table {path}. Set REASON8_DATA_DIR to the cache "
            f"containing datasets/ and {table.STATE_AREA}/."
        )
    return db.read_parquet(str(path))


def sample(games, *, count, seconds, seed):
    if seconds <= 0 or count < 0:
        raise ValueError("Duration must be positive and sample size nonnegative")
    length = seconds * GAME_SPEED
    eligible = [(match, end) for match, end in games if end >= length]
    rng = random.Random(seed)
    windows = []
    for match, end in rng.sample(eligible, count):
        start = rng.randint(0, (end - length) // GAME_SPEED) * GAME_SPEED
        windows.append(
            Window(
                match=match,
                team=rng.randrange(16),
                start=start,
                end=start + length,
                sample="random",
            )
        )
    return windows


def read_clip(db, window):
    game = db.execute(
        "select replay,map,until_frame,game from games where match_id=?", [window.match]
    ).fetchall()
    game = game[0] if game else None
    if not game or not 0 <= window.start < window.end <= game[2]:
        raise ValueError(f"Outside the saved validation games: {window}")
    replay, map_name, _, version = game
    for name in ("game", "events", "unit_damage"):
        path = partitioned_path(data_dir() / table.STATE_AREA, f"{replay}.{name}.parquet")
        read_table(db, path).create_view(name, replace=True)
    for name, value in vars(window).items():
        if name != "sample":
            db.execute(f"set variable clip_{name}=?", [value])
    db.execute((HERE / "clip.sql").read_text())
    db.execute((HERE / "guesses.sql").read_text())
    dimensions = db.execute("select map_x,map_z from game").fetchall()[0]
    if not db.execute("select count(*) from sides where team=?", [window.team]).fetchall()[0][0]:
        raise ValueError(f"Unknown player: {window}")
    clip = dict(vars(window), map=map_name, size=dimensions)
    for name in ("roster", "tracks", "vision", "orders", "hits", "losses", "tasks", "guesses"):
        clip[name] = [
            item for (item,) in db.sql(f"select record from {name} order by record").fetchall()
        ]
    labels = unit_labels(version)
    clip["names"] = {u["name"]: labels[u["name"]] for u in clip["roster"] if u["name"] in labels}
    return clip


def read_original_orders(db, window):
    [(replay,)] = db.sql("select replay from game").fetchall()
    path = partitioned_path(data_dir() / table.STATE_AREA, f"{replay}.army_queues.parquet")
    if not path.is_file():
        print(f"No original orders. Missing {path}")
        return None
    try:
        raw = orders.replay_commands(data_dir() / "tables", replay, window.end)
    except ValueError as error:
        print(f"No original orders. {error}")
        return None
    lives = db.sql("from units where match_id=getvariable('clip_match')").pl()
    types = db.sql("select unit_def,class from types").fetchall()
    army_types = [name for name, kind in types if kind in unit_classes.ARMY]
    packets = orders.player_orders(raw, lives, army_types).with_columns(
        match_id=pl.lit(window.match)
    )
    db.register("replay_commands", raw.to_arrow())
    db.register("packets", packets.to_arrow())
    db.register("move_points", orders.move_targets(packets).to_arrow())
    db.read_parquet(str(path)).create_view("queue_changes", replace=True)
    changes = db.sql((HERE / "queues.sql").read_text()).pl()
    db.register("snapshots", expand_queues(changes).to_arrow())
    db.execute("set variable insert_alt=?", [OPTION["alt"]])
    coverage = policy.dataset_dir() / "timelines/coverage/validation.parquet"
    read_table(db, coverage).create_view("coverage", replace=True)
    db.execute((HERE / "contacts.sql").read_text())
    db.execute((HERE / "original.sql").read_text())

    def records(name):
        return [r for (r,) in db.sql(f"select record from {name} order by record").fetchall()]

    return dict(
        frames=records("original_orders"),
        starts=dict(db.sql("from starts order by key").fetchall()),
        memory=dict(db.sql("from earlier_sight order by key").fetchall()),
        forget=dict(db.sql("from hidden_losses order by key").fetchall()),
        boundaryVision=records("boundary_vision"),
        earlierUnits=records("earlier_units"),
        allyKills=records("ally_kills"),
    )


def read_milestones(db, windows, *, directory=None):
    source = directory or data_dir() / "player-objectives"
    for name in ("players", "milestones"):
        path = source / f"{name}.parquet"
        if not path.is_file():
            if directory is not None:
                raise FileNotFoundError(f"Cannot load milestones without {path}")
            print(f"No post-review milestones. Missing {path}")
            return [None] * len(windows)
        db.read_parquet(str(path)).create_view(f"objective_{name}", replace=True)
    db.execute(
        "create temp table windows(match_id bigint, team int, first_tick int, last_tick int)"
    )
    db.executemany(
        "insert into windows values (?, ?, ?, ?)",
        [(w.match, w.team, w.start, w.end) for w in windows],
    )
    rows = db.execute((HERE / "milestones.sql").read_text()).fetchall()
    by_match = dict(rows)
    return [by_match.get(w.match) for w in windows]


@cache
def unit_labels(version):
    directory = data_dir() / "bar"
    package = game_packages(directory, {version}).get(version)
    if package is None:
        return {}
    files = read_package(directory, package, "language/en/units.json")
    return json.loads(files[""])["units"]["names"] if "" in files else {}


def replace_predictions(clips, predictions):
    by_game = {c["match"]: c for c in clips}
    for clip in clips:
        clip["guesses"] = []
    for prediction in predictions:
        if prediction["match"] not in by_game:
            raise ValueError(f"Unknown prediction game: {prediction['match']}")
        clip = by_game[prediction["match"]]
        ids = prediction["units"]
        start, end = prediction["start"], prediction["end"]
        own = {
            u["key"]
            for u in clip["roster"]
            if u["team"] == clip["team"] and u["born"] <= end and u["gone"] > start
        }
        if (
            prediction["team"] != clip["team"]
            or type(start) is not int
            or type(end) is not int
            or not clip["start"] <= start <= end <= clip["end"]
            or not prediction["kind"].strip()
            or not isinstance(ids, list)
            or not ids
            or len(ids) != len(set(ids))
            or not set(ids) <= own
        ):
            raise ValueError(f"Invalid mission prediction: {prediction}")
        clip["guesses"].append({key: prediction[key] for key in ("kind", "start", "end", "units")})


def write_review(path, clips, *, originals=None, milestones=None, saved_review=None):
    terrain = {name: relief(name) for name in sorted({c["map"] for c in clips})}
    bundle = dict(clips=clips, terrain=terrain, fps=GAME_SPEED)
    # Post-review context must not invalidate existing blind reviews or their pairings.
    bundle_id = hashlib.sha256(encode(bundle)).hexdigest()
    bundle["originals"] = originals
    bundle["commands"] = ENGINE_COMMANDS | BAR_CUSTOM_COMMANDS
    bundle["milestones"] = milestones if milestones is not None else [None] * len(clips)
    reference = [{k: v for k, v in c.items() if k != "guesses"} for c in clips]
    reference_id = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    if saved_review is not None:
        if saved_review["referenceId"] != reference_id:
            raise ValueError("This review belongs to different replay clips.")
        bundle["savedReview"] = {
            key: saved_review[key] for key in ("referenceId", "bundleId", "reviews")
        }
        bundle["reviewKey"] = hashlib.sha256(encode(bundle["savedReview"])).hexdigest()
    html = (HERE / "review.html").read_text().replace("REFERENCE_ID", reference_id)
    html = html.replace(
        "/* SCRIPT */",
        "\n".join(
            (HERE / name).read_text()
            for name in ("scores.js", "map.js", "milestones.js", "review.js")
        ),
    )
    html = html.replace("BUNDLE_ID", bundle_id)
    payload = base64.b64encode(gzip.compress(encode(bundle), mtime=0)).decode()
    html = html.replace("BUNDLE_DATA", payload)
    path.write_text(html)
    print(f"{path}   {len(clips)} clips   {len(html) / 1e6:.1f} MB")


def encode(bundle):
    return json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode()


@cache
def relief(name):
    try:
        heights = map_heights(name)
    except FileNotFoundError:
        return None
    samples = heights[:-1:4, :-1:4]
    dz, dx = np.gradient(samples)
    light = np.clip(100 + samples / 6 + dx - dz, 30, 235)
    pixels = np.where(samples < 0, 0, light).astype(np.uint8)
    return dict(width=pixels.shape[1], values=base64.b64encode(pixels.tobytes()).decode())


if __name__ == "__main__":
    main()
