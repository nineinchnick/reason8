"""Report a locked mission's orders and recorded losses as JSON."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from tools.mission_review import __main__ as review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--clip", type=int, default=1, help="clip number, starting at 1")
    parser.add_argument("--mission", type=int, default=1, help="mission number, starting at 1")
    parser.add_argument(
        "--scout-orders", action="store_true", help="include the context before ground scout orders"
    )
    args = parser.parse_args()
    saved = json.loads(args.export.read_text())
    with redirect_stdout(sys.stderr), TemporaryDirectory() as scratch:
        review.use_shared_cache()
        config = {"threads": 2, "memory_limit": "1GB", "temp_directory": scratch}
        with duckdb.connect(config=config) as db:
            review.register(db)
            try:
                result = report(
                    db, saved, clip=args.clip, mission=args.mission, scout_orders=args.scout_orders
                )
            except (ValueError, duckdb.InvalidInputException) as error:
                parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


def report(db, saved, *, clip, mission, scout_orders=False):
    windows = saved["windows"]
    if len(windows) != len(saved["reviews"]) or not 1 <= clip <= len(windows):
        raise ValueError(f"Check the exported windows and reviews for clip {clip}")
    window = windows[clip - 1]
    if sum(w["match"] == window["match"] for w in windows) != 1:
        raise ValueError("Use one window per game so overlapping missions stay together")
    answer = saved["reviews"][clip - 1]
    missions = answer["missions"]
    if answer["state"] != "locked" or not 1 <= mission <= len(missions):
        raise ValueError(f"No locked mission {mission} in clip {clip}")
    bounds = {k: window[k] for k in ("match", "team", "start", "end", "sample")}
    review.read_clip(db, review.Window(**bounds))
    for number, item in enumerate(missions, 1):
        if not (
            type(item["start"]) is int
            and type(item["end"]) is int
            and window["start"] <= item["start"] <= item["end"] <= window["end"]
            and item["units"]
            and len(set(item["units"])) == len(item["units"])
        ):
            raise ValueError(f"Invalid times or participants for mission {number}")

    db.execute("set variable missions=?", [missions])
    db.execute("set variable selected_mission=?", [mission])
    evidence = db.execute((review.HERE / "costs.sql").read_text()).fetchone()[0]
    selected = missions[mission - 1]
    if scout_orders:
        evidence["scout_orders"] = read_scout_orders(db, selected)
    totals = dict(own=0, participants_only=0, shared=0, uncertain=0)
    for death in evidence["deaths"]:
        if death["category"] in totals:
            totals[death["category"]] += death["metal"]
    return dict(
        clip=bounds,
        mission=mission,
        kind=selected["kind"],
        start=selected["start"],
        end=selected["end"],
        at_clip_start=selected["start"] == window["start"],
        at_clip_end=selected["end"] == window["end"],
        price_basis="Metal from the army table's newest available unit definition for each type. "
        "Replay prices may differ.",
        metal=dict(
            named_finishes=totals["participants_only"] + totals["shared"] + totals["uncertain"],
            **totals,
        ),
        caveat="Last attacker can inherit anonymous damage. Recorded sources do not prove intent "
        "or unaided kills. Totals exclude overlapping and unpriced deaths.",
        **evidence,
    )


def read_scout_orders(db, mission):
    db.execute("set variable scout_start=?", [mission["start"]])
    db.execute("set variable scout_end=?", [mission["end"]])
    db.execute("set variable scout_members=?", [mission["units"]])
    return [row for (row,) in db.execute((review.HERE / "scout_orders.sql").read_text()).fetchall()]


if __name__ == "__main__":
    main()
