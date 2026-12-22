import argparse
from itertools import groupby
from pathlib import Path

import duckdb

SQL = Path(__file__).parent / "sql/officer"


def build(data: Path, output: Path, packets_only=False):
    output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(
        config={"threads": 4, "memory_limit": "3GB", "temp_directory": str(output / "spill")}
    ) as db:
        db.execute("set preserve_insertion_order=false")
        db.execute("set variable catalog=?", [str(data / "datasets/clean_games/games.parquet")])
        games = db.sql((SQL / "games.sql").read_text()).fetchall()
        metadata(data, output, games)
        ownership(db, data, output, games)
        for day, rows in groupby(games, lambda game: game[1][:10]):
            batch = list(rows)
            packets = output / f"{day}.packets"
            if not packets.exists():
                for kind in ("commands", "selections"):
                    db.execute(
                        f"set variable {kind}=?",
                        [str(data / f"tables/date={day}/{day}.{kind}.parquet")],
                    )
                db.execute("set variable names=?", [[g[1] for g in batch]])
                db.sql((SQL / "packets.sql").read_text()).write_parquet(str(output / "pending"))
                (output / "pending").replace(packets)
            print(day, len(batch), flush=True)
            if not packets_only:
                for game in batch:
                    extract(db, data, output, packets, game)


def metadata(data, output, games):
    import json

    import numpy as np
    from scipy.ndimage import label

    from reason8.game.terrain import cell_terrain

    manifest = {
        str(match): dict(split=split, map=name, replay=replay, horizon=horizon)
        for match, replay, name, split, horizon in games
    }
    path = output / "games.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Different replay slice in {path}")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name in sorted({game[2] for game in games}):
        ground = cell_terrain(name, 128, data / "bar/maps")[:, :, 2]
        regions, _ = label(ground >= 0.5)
        np.savez(output / f"{name}.npz", ground=ground, regions=regions)


def ownership(db, data, output, games):
    directory = output / "ownership"
    directory.mkdir(exist_ok=True)
    for match, replay, *_ in games:
        path = directory / f"{match}.parquet"
        if path.exists():
            continue
        events = data / f"state-v8/date={replay[:10]}/{replay}.events.parquet"
        db.execute("set variable events=?", [str(events)])
        db.sql((SQL / "ownership.sql").read_text()).write_parquet(str(directory / "pending"))
        (directory / "pending").replace(path)


def extract(db, data, output, packets, game):
    match, replay, map_name, split, horizon = game
    dest = output / split / f"{match}.parquet"
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True)
    prefix = data / f"state-v8/date={replay[:10]}" / replay
    for name in (
        "game",
        "events",
        "units",
        "positions",
        "visibility",
        "unit_damage",
        "army_queues",
    ):
        db.read_parquet(f"{prefix}.{name}.parquet", file_row_number=True).create_view(
            "header" if name == "game" else name, replace=True
        )
    if not db.sql(
        "select count(*) from header where version=8 and complete "
        "and position_frames=30 and damage_frames=30"
    ).fetchall()[0][0]:
        raise ValueError(replay)
    db.read_parquet(str(data / "datasets/army_v5/unit_classes.parquet")).create_view(
        "kinds", replace=True
    )
    db.execute(
        "create or replace temp table packets as from read_parquet(?) where replay=?",
        [str(packets), replay],
    )
    db.execute("set variable horizon=?", [horizon])
    for name in ("place_commands", "send_commands"):
        db.execute(f"set variable {name}=[10,16]")
    for path in (SQL / "state.sql", SQL.parent / "general/queue_ends.sql", SQL / "tasks.sql"):
        db.execute(path.read_text())
    db.sql((SQL / "samples.sql").read_text()).write_parquet(
        str(output / "pending"), compression="zstd"
    )
    (output / "pending").replace(dest)
    print(split, match, map_name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packets-only", action="store_true")
    build(**vars(parser.parse_args()))
