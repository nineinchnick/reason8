"""Suggest ground scout raids for blind review. Never use these guesses as labels."""

import argparse
import json
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import duckdb

from reason8.analysis import unit_classes
from reason8.army import orders
from reason8.paths import data_dir
from tools.mission_review import __main__ as review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON with the viewer's windows")
    parser.add_argument("output", type=Path, help="comparison HTML and adjacent evidence JSON")
    args = parser.parse_args()
    saved = json.loads(args.manifest.read_text())
    windows = [
        review.Window(**{name: w[name] for name in ("match", "team", "start", "end", "sample")})
        for w in saved["windows"]
    ]
    if not windows or len({w.match for w in windows}) != len(windows):
        parser.error("Choose one opening per game")
    if (
        args.output.suffix != ".html"
        or args.output.with_suffix(".json").resolve() == args.manifest.resolve()
    ):
        parser.error("Choose an HTML output with a separate name for the evidence JSON")
    review.use_shared_cache()
    clips = []
    evidence = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "2GB"}) as db:
        review.register(db)
        for window in windows:
            clip = review.read_clip(db, window)
            missions = detect(db, window)
            clip["guesses"] = [m["guess"] for m in missions if m["guess"]["kind"] == "Raid"]
            clips.append(clip)
            evidence.append(dict(**vars(window), missions=missions))
        milestones = review.read_milestones(db, windows)
    review.write_review(args.output, clips, milestones=milestones)
    args.output.with_suffix(".json").write_text(json.dumps(evidence, indent=2) + "\n")


def detect(db, window):
    [(replay,)] = db.execute("select replay from games where match_id=?", [window.match]).fetchall()
    commands = orders.replay_commands(data_dir() / "tables", replay, window.end)
    lives = db.table("units").filter(f"match_id={window.match}").pl()
    kinds = [
        name
        for name, kind in db.sql("select unit_def,class from types").fetchall()
        if kind in unit_classes.ARMY
    ]
    packets = orders.player_orders(commands, lives, kinds)
    db.register("packets", packets.to_arrow())
    db.execute((review.HERE / "raids.sql").read_text())
    gestures = db.sql("from raid_orders order by frame,gesture_seq").pl().to_dicts()
    ground = {u["key"]: u for u in db.table("raid_ground").pl().to_dicts()}
    missions = recognize(gestures, ground, window.end)
    if missions:
        db.execute("set variable participation=?", [[m["participants"] for m in missions]])
        for mission, (damage,) in zip(
            missions, db.sql((review.HERE / "raid_damage.sql").read_text()).fetchall(), strict=True
        ):
            mission["extractor_damage"] = damage
    return missions


@dataclass(eq=False, kw_only=True)
class _Group:
    orders: list[dict] = field(default_factory=list)
    approach: list[dict] = field(default_factory=list)
    left: dict[str, int] = field(default_factory=dict)
    scouts: set[str] = field(default_factory=set)


def recognize(gestures, ground, clip_end):
    scouts = {key for key, unit in ground.items() if unit["scout"]}
    missions = []
    for group in _groups(gestures, ground, scouts):
        route = group.orders
        for switch, resume in _defences(route, scouts):
            before = route[:switch]
            # An interrupted assembly has no enemy target to date the commitment.
            # Use the first advance of the assembled selection that turned back.
            start = next(
                (
                    i
                    for i, o in enumerate(before)
                    if o["advancing"]
                    and o["assembled"]
                    and o["members"] == route[switch]["members"]
                ),
                None,
            )
            if start is not None:
                missions.append(_record("Raid", before[start:], group, ground, before[-1]["frame"]))
            defence = route[switch:resume]
            missions.append(_record("Defend economy", defence, group, ground, defence[-1]["frame"]))
            route = route[resume:]
        if not route:
            continue
        direct = any(o["targeted"] for o in route)
        if direct and route is group.orders:
            probe = _probe(group, scouts)
            if probe:
                turn, reinforced = probe
                scouting = group.approach + route[: turn + 1]
                missions.append(_record("Scout", scouting, group, ground, route[turn]["frame"]))
                route = route[reinforced:]
        start = next(
            (
                i
                for i, o in enumerate(route)
                if o["targeted"]
                or (
                    o["advancing"] and (direct or o["across"]) and scouts.intersection(o["members"])
                )
            ),
            None,
        )
        if start is None:
            continue
        raid = route[start:]
        participants = {k for o in raid for k in o["members"]}
        losses = {
            k: ground[k]["until_frame"]
            for k in participants
            if ground[k]["lost"] and ground[k]["until_frame"] <= group.left.get(k, clip_end)
        }
        # Without a direct target, require a deep run and the loss of a scout
        # group. A lone scout dying or firing on the way is ambiguous.
        if not direct and not (
            len(scouts.intersection(losses)) >= 2 and any(o["deep"] for o in raid)
        ):
            continue
        end = max(raid[-1]["frame"], max(losses.values(), default=0))
        if raid[0]["frame"] < end and scouts.intersection(participants):
            missions.append(_record("Raid", raid, group, ground, end))
    return missions


def _groups(gestures, ground, scouts):
    groups = []
    assigned = {}
    outbound = {}
    for order in gestures:
        keys = order["members"]
        frame = order["frame"]
        previous = {assigned[k] for k in keys if k in assigned}
        for group in list(previous):
            if any(
                ground[k]["until_frame"] is None or ground[k]["until_frame"] >= frame
                for k in group.scouts
            ):
                continue
            # A new command to survivors after the last scout left no longer
            # describes the scout run. Keep losses up to that command.
            for key in list(assigned):
                if assigned[key] is group:
                    assigned.pop(key).left[key] = frame
            previous.remove(group)
        boundary = order["command"] in {"STOP", "GUARD", "PATROL", "WAIT"}
        if boundary and order["shift"]:
            continue
        # A returning member starts a new group so the old assignment cannot
        # silently span the time spent on another job.
        rejoined = any(k in group.left for group in previous for k in keys)
        if boundary or len(previous) > 1 or rejoined:
            for key in keys:
                outbound.pop(key, None)
                if key in assigned:
                    prior = assigned.pop(key)
                    prior.left[key] = frame
                    prior.scouts.discard(key)
            if boundary:
                continue
            previous.clear()
        if len(previous) == 1:
            group = next(iter(previous))
        elif scouts.intersection(keys) and (len(keys) > 1 or order["targeted"]):
            approach = [outbound[k] for k in keys if k in outbound]
            group = _Group(approach=sorted(approach, key=lambda o: o["frame"]))
            if len(keys) == 1:
                group.orders.extend(approach)
            groups.append(group)
        else:
            if len(keys) == 1 and keys[0] in scouts:
                if order["across"]:
                    outbound.setdefault(keys[0], order)
                else:
                    outbound.pop(keys[0], None)
            continue
        group.orders.append(order)
        group.scouts.update(scouts.intersection(keys))
        for key in keys:
            outbound.pop(key, None)
            assigned[key] = group
    return groups


def _probe(group, scouts):
    if not group.approach:
        return None
    for i, order in enumerate(group.orders):
        if order["targeted"] or not set(order["members"]) <= scouts:
            return None
        if not order["inward"] or order["shift"] or order["last_extractor"] is None:
            continue
        if order["last_extractor"] < group.approach[0]["frame"]:
            continue
        for j in range(i + 1, len(group.orders)):
            move = group.orders[j]
            if move["targeted"]:
                return None
            if move["advancing"] and set(order["members"]) < set(move["members"]):
                return i, j
    return None


def _defences(route, scouts):
    offset = 0
    for i, (previous, order) in enumerate(pairwise(route), 1):
        if i <= offset or not order["inward"] or order["shift"] or not order["incoming"]:
            continue
        if order["incoming"] < previous["frame"] or not scouts.intersection(order["members"]):
            continue
        if previous["members"] != order["members"]:
            continue
        home = next(
            (j for j in range(i, len(route)) if route[j]["at_home"] or route[j]["across"]), None
        )
        if home is None or not route[home]["at_home"]:
            continue
        resume = next(
            (
                j
                for j in range(home + 1, len(route))
                if route[j]["targeted"]
                or (
                    route[j]["advancing"]
                    and (route[j]["across"] or route[j]["members"] != order["members"])
                )
            ),
            len(route),
        )
        yield i - offset, resume - offset
        offset = resume


def _record(kind, route, group, ground, end):
    joins = {}
    for order in route:
        for key in order["members"]:
            joins.setdefault(key, order["frame"])
    participants = []
    for key, join in sorted(joins.items()):
        until = ground[key]["until_frame"]
        leave = group.left.get(key)
        if leave is not None and leave <= end and (until is None or leave < until):
            reason = "reassigned"
        elif until is not None and until <= end:
            reason = "lost" if ground[key]["lost"] else "ownership ended"
            leave = until
        else:
            reason = "last evidence"
            leave = end
        participants.append(dict(key=key, join=join, leave=leave, reason=reason))
    return dict(
        guess=dict(kind=kind, start=route[0]["frame"], end=end, units=sorted(joins)),
        participants=participants,
    )


if __name__ == "__main__":
    main()
