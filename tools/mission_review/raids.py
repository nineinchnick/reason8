"""Suggest ground scout raids for blind review. Never use these guesses as labels."""

import argparse
import json
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import duckdb

from tools.mission_review import __main__ as review
from tools.mission_review import recon, recon_outcomes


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
    reviews = saved.get("reviews", [None] * len(windows))
    if len(reviews) != len(windows):
        parser.error("Expected one review per opening")
    review.use_shared_cache()
    clips = []
    originals = []
    evidence = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "2GB"}) as db:
        review.register(db)
        for window, marks in zip(windows, reviews, strict=True):
            clip = review.read_clip(db, window)
            original, baseline = read_opening(db, window)
            originals.append(original)
            report = recon.recognize(db)
            missions = [
                dict(
                    guess=dict(kind="Raid", start=t["start"], end=t["end"], units=t["units"]),
                    routes=t["routes"],
                )
                for t in report["deep"]
            ]
            clip["guesses"] = [m["guess"] for m in missions]
            clips.append(clip)
            measured = marks["missions"] if marks and marks["state"] == "locked" else []
            version = db.sql("select game from game").fetchall()[0][0]
            outcomes = recon_outcomes.measure(db, measured, version=version)
            evidence.append(
                dict(
                    **vars(window),
                    missions=missions,
                    front=report["front"],
                    baseline=baseline,
                    reviewed_outcomes=outcomes,
                )
            )
        milestones = review.read_milestones(db, windows)
    review.write_review(
        args.output,
        clips,
        originals=originals,
        milestones=milestones,
        saved_review=saved if "reviews" in saved else None,
    )
    args.output.with_suffix(".json").write_text(json.dumps(evidence, indent=2) + "\n")


def read_opening(db, window):
    original = review.read_original_orders(db, window)
    if original is None:
        raise ValueError(f"Cannot check scout routes without original orders for {window.match}")
    db.execute((review.HERE / "raids.sql").read_text())
    gestures = db.sql("from raid_orders order by frame,gesture_seq").pl().to_dicts()
    routes = {
        anchor: dict(queued=queued, frame=confirmed)
        for anchor, queued, confirmed in db.sql(
            (review.HERE / "raid_routes.sql").read_text()
        ).fetchall()
    }
    for gesture in gestures:
        gesture["route"] = routes.get(gesture["gesture_seq"])
    ground = {u["key"]: u for u in db.table("raid_ground").pl().to_dicts()}
    missions = recognize(gestures, ground, window.end)
    if missions:
        db.execute("set variable participation=?", [[m["participants"] for m in missions]])
        for mission, (damage,) in zip(
            missions, db.sql((review.HERE / "raid_damage.sql").read_text()).fetchall(), strict=True
        ):
            mission["extractor_damage"] = damage
    return original, missions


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
        offset = 0
        for switch, resume in _defences(group.orders, scouts):
            before = group.orders[offset:switch]
            evidence = _raid_evidence(before, scouts, until=group.orders[switch]["frame"])
            if evidence:
                start, support = evidence
                end = max(before[-1]["frame"], support["frame"])
                raid = _record("Raid", before[start:], group, ground, end)
                missions.append(raid | {"support": support})
            defence = group.orders[switch:resume]
            missions.append(_record("Defend economy", defence, group, ground, defence[-1]["frame"]))
            offset = resume

        route = group.orders[offset:]
        if not offset and any(order["targeted"] for order in route):
            probe = _probe(group, scouts)
            if probe:
                turn, reinforced = probe
                scouting = group.approach + route[: turn + 1]
                missions.append(_record("Scout", scouting, group, ground, route[turn]["frame"]))
                route = route[reinforced:]
        evidence = _raid_evidence(route, scouts)
        if evidence is None:
            continue
        start, support = evidence
        raid = route[start:]
        participants = {key for order in raid for key in order["members"]}
        losses = [
            ground[key]["until_frame"]
            for key in participants
            if ground[key]["lost"] and ground[key]["until_frame"] <= group.left.get(key, clip_end)
        ]
        end = max(raid[-1]["frame"], support["frame"], max(losses, default=0))
        missions.append(_record("Raid", raid, group, ground, end) | {"support": support})
    return missions


def _raid_evidence(route, scouts, *, until=None):
    crossing = None
    for i, order in enumerate(route):
        selected = scouts.intersection(order["members"])
        if order["advancing"] and selected and order["across"] and crossing is None:
            crossing = i
        if order["targeted"] and (selected or crossing is not None):
            anchor = i if crossing is None else crossing
            support = dict(reason="visible extractor target", frame=order["frame"])
            return _departure(route, anchor), support
        # Without a target, require a joint deep run. A lone scout dying or
        # firing on the way is ambiguous. Losses only bound the engagement.
        if crossing is not None and order["deep"] and len(selected) >= 2:
            support = dict(reason="joint deep advance", frame=order["frame"])
            return _departure(route, crossing), support
        plan = order["route"]
        if plan and (until is None or plan["frame"] < until):
            anchor = i if crossing is None else crossing
            return _departure(route, anchor), dict(reason="travel on queued route", **plan)
    return None


def _departure(route, anchor):
    # A later order cannot establish the purpose of an earlier move at home.
    # Require continuous outward motion of the earlier selection up to that order.
    travel = {p["key"]: p for p in route[anchor]["travel"]}
    for i, order in enumerate(route[:anchor]):
        if not order["advancing"]:
            continue
        if all(
            key in travel and travel[key]["since"] <= order["frame"] < travel[key]["tick"]
            for key in order["members"]
        ):
            return i
    return anchor


def _groups(gestures, ground, scouts):
    groups = []
    assigned = {}
    outbound = {}
    for order in gestures:
        # Only the active selection assigns members. A corroborated waypoint
        # can support that group's objective without reassigning its units.
        if order["shift"]:
            continue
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
        # A returning member starts a new group so the old assignment cannot
        # silently span the time spent on another job.
        rejoined = any(k in group.left for group in previous for k in keys)
        group = None if boundary or rejoined else _continuing_group(previous)
        for key in keys:
            if key in assigned and assigned[key] is not group:
                prior = assigned.pop(key)
                prior.left[key] = frame
                prior.scouts.discard(key)
        if boundary:
            for key in keys:
                outbound.pop(key, None)
            continue
        if group is None and scouts.intersection(keys) and (len(keys) > 1 or order["targeted"]):
            approach = [outbound[k] for k in keys if k in outbound]
            group = _Group(approach=sorted(approach, key=lambda o: o["frame"]))
            if len(keys) == 1:
                group.orders.extend(approach)
            groups.append(group)
        if group is None:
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


def _continuing_group(previous):
    if len(previous) <= 1:
        return next(iter(previous), None)
    # A shared move by reinforcements is not a second objective. Preserve a
    # uniquely supported raid, but do not merge two independent attacks.
    attacking = [group for group in previous if any(o["targeted"] for o in group.orders)]
    if not attacking:
        attacking = [
            group for group in previous if any(o["advancing"] and o["across"] for o in group.orders)
        ]
    return attacking[0] if len(attacking) == 1 else None


def _probe(group, scouts):
    if not group.approach:
        return None
    for i, order in enumerate(group.orders):
        if order["targeted"] or not set(order["members"]) <= scouts:
            return None
        if not order["inward"] or order["last_extractor"] is None:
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
    joint = ((i, order) for i, order in enumerate(route) if len(order["members"]) > 1)
    for (prior, previous), (i, order) in pairwise(joint):
        if prior < offset or not order["inward"] or order["incoming"] is None:
            continue
        if order["incoming"] < previous["frame"] or not scouts.intersection(order["members"]):
            continue
        if set(previous["members"]).isdisjoint(order["members"]):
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
        yield i, resume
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
