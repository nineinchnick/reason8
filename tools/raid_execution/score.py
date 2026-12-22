"""Compare free play, order timing and steering against the same replay frames."""

import math
from collections import Counter
from itertools import zip_longest

from reason8.analysis.unit_classes import DEFENCE
from reason8.army.network import CELL
from reason8.context.army_loader import CLASS_INDEX
from reason8.replays.replay import GAME_SPEED
from tools.raid_execution.data import PRIORITY, TARGET_COMMANDS, Example, Gesture
from tools.raid_execution.model import MAX_GESTURES, Execution

MIN_GAIN = 0.02


class Evaluation:
    def __init__(self):
        self.free = Counter()
        self.timing = Counter()
        self.steering = Counter()

    def add_frame(self, model: Execution, example: Example):
        scene = example.scene
        scores = model(scene, MAX_GESTURES + 1)
        predicted = model.decode(scene, scores)
        self.free.update(count(example, predicted))

        probabilities = scores.mode[0].softmax(-1)
        act = probabilities[1:].sum().item()
        would_act = act > probabilities[0].item()
        if not example.gestures:
            self.timing.update(wait_frames=1, false_alarms=int(would_act), act_on_wait=act)
            return
        self.timing.update(order_frames=1, misses=int(not would_act), act_on_order=act)
        steering = predicted or model.decode(scene, scores, order_due=True)
        self.steering.update(count(example, steering))

    def add_game(self, game: Evaluation):
        self.free.update(game.free)
        self.timing.update(game.timing)
        self.steering.update(game.steering)

    def report(self):
        timing = self.timing
        orders, waits = timing["order_frames"], timing["wait_frames"]
        return dict(
            report(self.free),
            timing=dict(
                order_frames=orders,
                wait_frames=waits,
                misses=timing["misses"],
                false_alarms=timing["false_alarms"],
                mean_act_on_order=_ratio(timing["act_on_order"], orders),
                mean_act_on_wait=_ratio(timing["act_on_wait"], waits),
            ),
            steering=report(self.steering, steering=True) if orders else None,
        )


def count(example: Example, predicted: tuple[Gesture, ...]) -> Counter:
    if example.excluded:
        raise ValueError(example.excluded)
    scene = example.scene
    members = scene.members
    exposed = any(
        c.sense == "sight"
        and c.role == CLASS_INDEX[DEFENCE]
        and math.dist(c.point, u.point) <= c.reach
        for c in scene.contacts
        for u in scene.army
        if u.id in members
    )
    extractors = {c.id for c in scene.contacts if c.sense == "sight" and c.extractor}
    actual = example.gestures
    totals = Counter(frames=1, actions=len(actual), predicted_actions=len(predicted))
    totals["frames_with_area"] += int(scene.assignment.area is not None)
    if not actual:
        totals.update(waits=1, kept=int(not predicted))
    if exposed:
        totals.update(
            exposed_frames=1, exposed_actions=len(actual), exposed_predictions=len(predicted)
        )
    for truth, guess in zip_longest(actual, predicted):
        expected = truth.destinations if truth else {}
        given = guess.destinations if guess else {}
        totals.update(
            units=len(expected),
            predicted_units=len(given),
            correct_units=len(given.keys() & expected.keys()),
            outsiders=len(given.keys() - members),
        )
        if not truth:
            continue
        same_command = bool(guess and guess.command == truth.command)
        same_mode = bool(guess and guess.shift == truth.shift)
        totals["correct_commands"] += int(same_command)
        totals["correct_shift"] += int(same_mode)
        if truth.command == PRIORITY:
            mode = "priority"
        else:
            mode = "queue" if truth.shift else "replace"
        totals["attacks"] += int(truth.command == "ATTACK")
        totals[mode] += 1
        exact = same_mode and same_command and given.keys() == expected.keys()
        for uid, destination in expected.items():
            same = False
            if truth.command in TARGET_COMMANDS:
                totals["targets"] += 1
                same = same_command and given.get(uid) == destination
                totals["correct_targets"] += int(same)
                if destination in extractors:
                    totals["extractor_targets"] += 1
                    totals["correct_extractor_targets"] += int(same)
            else:
                totals["routes"] += 1
                same = same_command and uid in given and math.dist(given[uid], destination) <= CELL
                totals["correct_routes"] += int(same)
            exact &= same
        totals[f"correct_{mode}"] += int(exact)
        totals["correct_actions"] += int(exact)
        if exposed:
            totals["exposed_correct"] += int(exact)
    return totals


def report(totals: Counter, *, steering=False):
    result = dict(
        totals,
        action_f1=_ratio(
            2 * totals["correct_actions"], totals["actions"] + totals["predicted_actions"]
        ),
        unit_f1=_ratio(2 * totals["correct_units"], totals["units"] + totals["predicted_units"]),
        exposed_f1=_ratio(
            2 * totals["exposed_correct"], totals["exposed_actions"] + totals["exposed_predictions"]
        ),
        route_recall=_ratio(totals["correct_routes"], totals["routes"]),
        target_recall=_ratio(totals["correct_targets"], totals["targets"]),
        extractor_target_recall=_ratio(
            totals["correct_extractor_targets"], totals["extractor_targets"]
        ),
    )
    if steering:
        return dict(
            result,
            command_match_rate=_ratio(totals["correct_commands"], totals["actions"]),
            shift_match_rate=_ratio(totals["correct_shift"], totals["actions"]),
        )
    return dict(
        result,
        apm=_ratio(totals["actions"] * 60 * GAME_SPEED, totals["frames"]),
        predicted_apm=_ratio(totals["predicted_actions"] * 60 * GAME_SPEED, totals["frames"]),
    )


def missing_evidence(totals):
    required = {
        "routes": "route orders",
        "attacks": "direct attacks",
        "exposed_actions": "orders within visible defence range",
        "queue": "queued waypoints",
    }
    return [name for key, name in required.items() if not totals.get(key)]


def passes(assigned, baseline, *, games):
    paired = games["assigned"]
    if len(paired) < 2 or paired.keys() != games["without"].keys():
        return False
    wins = sum(
        1
        for match, result in paired.items()
        if result["actions"]
        and result["action_f1"] >= games["without"][match]["action_f1"] + MIN_GAIN
    )
    if 2 * wins <= len(paired):
        return False
    metrics = ("unit_f1", "route_recall", "target_recall", "exposed_f1")
    if missing_evidence(assigned):
        return False
    return (
        assigned["outsiders"] == baseline["outsiders"] == 0
        and assigned["action_f1"] >= baseline["action_f1"] + MIN_GAIN
        and all(assigned[m] >= baseline[m] for m in metrics)
        and assigned["correct_queue"] >= baseline["correct_queue"]
        and abs(assigned["predicted_apm"] - assigned["apm"])
        <= abs(baseline["predicted_apm"] - baseline["apm"])
    )


def _ratio(a, b):
    return a / b if b else None
