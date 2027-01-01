"""What the unified player did in a game, from the records of its teams, and whether it
played alone, without a queue of commands waiting for the budget (ADR 0004, ADR 0006)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from reason8.bot.events import Event, is_finite_number, is_whole

#: Notices after which the network does not play the game, or not every decision of it.
FAILED_NOTICES = frozenset({"unified_player_failed", "unified_player_run_failed"})
#: The gestures of the network's contract: ``ACTION_NAMES`` of `ai/native/UnifiedContract.h`.
ACTIONS = frozenset(
    {
        "MOVE",
        "MOVE_FORMATION",
        "FIGHT",
        "FIGHT_FORMATION",
        "PATROL",
        "ATTACK_TARGET",
        "ATTACK_GROUND",
        "AREA_ATTACK",
        "BUILD_STRUCTURE",
        "BUILD_DRAG",
        "PRODUCE_UNIT",
        "FACTORY_REPEAT",
        "AREA_REPAIR",
        "AREA_RECLAIM",
        "AREA_RESURRECT",
        "AREA_RECLAIM_TYPE",
        "AREA_GUARD",
        "REPAIR_TARGET",
        "RECLAIM_TARGET",
        "RECLAIM_OWN_BUILDING",
        "RESURRECT_TARGET",
        "GUARD_TARGET",
        "STOP",
        "WAIT",
        "SELF_DESTRUCT",
        "SHARE_UNITS",
        "PING",
        "OTHER_SPECIAL",
    }
)
#: What the governor counts of commands it kept for later. It withdraws every command of
#: BARb's managers at once, so ``withdrawn`` says nothing of a queue.
WAITED = ("deferred", "sent_later", "collapsed", "expired", "held")
#: What the player counts over the game (``unified_times``).
COUNTS = ("decisions", "empty", "orders", "refused", "pauses", "failed_runs")
#: The caps the player says it keeps, by the governor's windows (`reason8.bot.budget`). A
#: network's manifest may ask for less than its band allows.
CAPS = {
    "1 s": "cap_1s",
    "10 s": "cap_10s",
    "60 s, first 2 min": "cap_60s_opening",
    "60 s": "cap_60s",
    "5 min": "cap_5m",
}
#: What only another model that plays writes. BARb's scripts still load the policy and the
#: factories' counts at the start, so those records say nothing.
OTHER_PLAYERS = frozenset(
    {
        "decision",
        "order",
        "carried_out",
        "barb_ordered",
        "gesture",
        "army_control",
        "general_decision",
    }
)


def summary(records: Iterable[Event]) -> dict | None:
    """One team's play, or None for a team that another model played."""
    models, totals = [], []
    actions: Counter[str] = Counter()
    nothing: Counter[str] = Counter()
    others: Counter[str] = Counter()
    unreadable: Counter[str] = Counter()
    succeeded_frames: list[int] = []
    for event in records:
        match event.kind:
            case "unified_model":
                models.append(event)
            case "unified_times":
                totals.append(event)
            case "unified_decision":
                unreadable.update(_unreadable(event))
                if event.nothing is None:
                    actions[str(event.action)] += 1
                    if is_whole(event.given) and event.given > 0 and is_whole(event.frame):
                        succeeded_frames.append(event.frame)
                else:
                    nothing[str(event.nothing)] += 1
            case kind if kind in OTHER_PLAYERS:
                others[kind] += 1
    if not models:
        return None
    return {
        "tag": models[-1].tag,
        "sha256": models[-1].sha256,
        "caps": {window: getattr(models[-1], field) for window, field in CAPS.items()},
        "decisions": actions.total(),
        "succeeded_frames": succeeded_frames,
        "actions": dict(actions.most_common()),
        "nothing": dict(nothing.most_common()),
        "totals": totals[-1].fields() if totals else None,
        "other_players": dict(sorted(others.items())),
        "unreadable": dict(unreadable.most_common()),
    }


def problems(found: Mapping, governor: Mapping | None) -> list[str]:
    """What makes the game of a team with this `summary` invalid. `governor` is what
    `budget.check_team` says of the team."""
    errors = [
        f"{count} {kind} records: another model plays too"
        for kind, count in found["other_players"].items()
    ]
    errors += [f"{count} decisions with {what}" for what, count in found["unreadable"].items()]
    errors += _governor_problems(found["caps"], governor, found.get("succeeded_frames", ()))
    if (totals := found["totals"]) is None:
        return [*errors, "no totals: the AI did not end cleanly"]
    if damaged := {name: totals[name] for name in COUNTS if not _is_count(totals[name])}:
        return [*errors, f"totals that are no counts: {damaged}"]
    if totals["failed_runs"]:
        errors.append(f"{totals['failed_runs']} failed network runs")
    if totals["decisions"] != found["decisions"]:
        errors.append(f"{found['decisions']} decisions logged of {totals['decisions']}")
    if not totals["decisions"]:
        errors.append("the network made no decision")
    # A blocked place that is tried over and over is logged once.
    blocked = sum(found["nothing"].values())
    if blocked > totals["empty"] or (totals["empty"] and not blocked):
        errors.append(f"{blocked} decisions without an order logged of {totals['empty']}")
    return errors


def _unreadable(decision: Event) -> list[str]:
    """What of a decision's record is not as the library writes it."""
    found = []
    if not isinstance(decision.action, str) or decision.action not in ACTIONS:
        found.append(f"the unknown action {decision.action!r}")
    if not is_finite_number(decision.decision_ms) or decision.decision_ms < 0:
        found.append(f"the time {decision.decision_ms!r}")
    if not _is_count(decision.frame):
        found.append(f"the frame {decision.frame!r}")
    if not _is_count(decision.given):
        found.append(f"the given count {decision.given!r}")
    return found


def _governor_problems(
    caps: Mapping, governor: Mapping | None, succeeded_frames: Iterable[int]
) -> list[str]:
    """Whether the governor's records show that the player alone gave commands, that none of
    them waited and that it kept its own caps."""
    if governor is None or governor.get("mode") is None:
        return ["no governor records"]
    errors = []
    if governor.get("control") != "player":
        errors.append("the governor's records do not say that it alone gave commands")
    if governor["mode"] == "off":
        return errors
    if (total := governor.get("total")) is None:
        return [*errors, "no governor totals"]
    if damaged := {name: total.get(name) for name in WAITED if not _is_count(total.get(name))}:
        errors.append(f"governor totals that are no counts: {damaged}")
    elif waited := {name: total[name] for name in WAITED if total[name]}:
        errors.append(f"commands waited in a queue: {waited}")
    needed = Counter(succeeded_frames)
    if not _is_count(total.get("actions")):
        errors.append(f"governor actions count is invalid: {total.get('actions')!r}")
    elif "action_frames" in governor:
        if uncharged := needed - Counter(governor["action_frames"]):
            sample = sorted(uncharged.elements())[:5]
            errors.append(
                f"{uncharged.total()} successful gestures not charged to the governor "
                f"(frames {sample})"
            )
    elif needed.total() > 0 and total["actions"] < needed.total():
        errors.append(
            f"{total['actions']} governor actions charged for {needed.total()} successful gestures"
        )
    for name, kept in governor.get("windows", {}).items():
        if name not in caps:
            continue
        if not _is_count(caps[name]):
            errors.append(f"a cap of {caps[name]!r} actions in {name}")
        elif kept["most"] > caps[name]:
            errors.append(f"{kept['most']} actions in {name}, over its cap of {caps[name]}")
    return errors


def _is_count(value: object) -> bool:
    return is_whole(value) and value >= 0
