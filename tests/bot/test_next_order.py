"""Tests for `reason8 bot export-next-order` and the log of the model's orders (no engine, no
data needed)."""

import polars as pl
import pytest

from reason8.bot import events, next_order
from reason8.game.unitdefs import UnitDef


def extractor_order(match_id: int, seq_idx: int, x: float, z: float, position: str = "P1") -> dict:
    return {
        "match_id": match_id,
        "player_slot": 0,
        "seq_idx": seq_idx,
        "x": x,
        "z": z,
        "map": "Some Map",
        "position": position,
    }


def test_usual_metal_spots_in_the_usual_order():
    orders, openings = [], []
    for match_id in range(40):
        spot_a = (1000 + (match_id % 3) * 8.0, 1000)  # a little off the spot's centre
        spot_b = (500, 500)
        # three players in four take A first
        first, second = (spot_a, spot_b) if match_id % 4 else (spot_b, spot_a)
        orders.append(extractor_order(match_id, 1, *first))
        orders.append(extractor_order(match_id, 2, *second))
        orders.append(extractor_order(match_id, 3, *second))  # again: not a new spot
        if match_id < 5:  # one player in eight: not usual
            orders.append(extractor_order(match_id, 4, 3000, 3000))
        openings.append(
            {"match_id": match_id, "player_slot": 0, "map": "Some Map", "position": "P1"}
        )
    for match_id in range(40, 45):  # too few openings for P2
        orders.append(extractor_order(match_id, 1, 500, 500, "P2"))
        openings.append(
            {"match_id": match_id, "player_slot": 0, "map": "Some Map", "position": "P2"}
        )
    starts = {("Some Map", "P1"): (700.0, 700.0), ("Some Map", "P2"): (9.0, 9.0)}
    (row,) = next_order.usual_metal_spots(pl.DataFrame(orders), pl.DataFrame(openings), starts)
    assert (row["map"], row["position"], row["start"], row["openings"]) == (
        "Some Map",
        "P1",
        [700, 700],
        40,
    )
    assert [(spot["x"], spot["z"]) for spot in row["spots"]] == [(1008, 1000), (500, 500)]
    assert [spot["median_rank"] for spot in row["spots"]] == [1.0, 2.0]
    assert all(spot["share"] == 1.0 for spot in row["spots"])


def test_openings_built_away_from_their_start_are_left_out():
    openings = pl.DataFrame(
        {
            "match_id": [1, 2, 3],
            "player_slot": [0, 0, 0],
            "first_places_distance": [150.0, 900.0, None],
        }
    )
    assert next_order.near_their_start(openings)["match_id"].to_list() == [1, 3]
    # a dataset built before it had the column: the distances are given
    without = openings.drop("first_places_distance")
    distances = openings.filter(pl.col("first_places_distance").is_not_null())
    assert next_order.near_their_start(without, distances)["match_id"].to_list() == [1, 3]
    with pytest.raises(ValueError, match="first_places_distance"):
        next_order.near_their_start(without)


def test_spot_centres_merge_orders_of_one_spot():
    points = pl.DataFrame(
        {"x": [100.0, 110.0, 130.0, 160.0, 900.0], "z": [100.0, 96.0, 104.0, 100.0, 900.0]}
    )
    centres = next_order._spot_centres(points)
    assert len(centres) == 2
    assert centres[0] == pytest.approx((120.0, 100.0))
    assert next_order._nearest_spot(points, [])["spot"].null_count() == points.height


def test_structure_tasks():
    unit_defs = {
        "armmex": UnitDef("armmex", {"extractsmetal": 0.001}),
        "armwin": UnitDef("armwin", {"windgenerator": 25}),
        "armpw": UnitDef("armpw", {"speed": 80, "weapons": [{}]}),
        "armdrag": UnitDef("armdrag", {}),
    }
    assert next_order.structure_tasks(unit_defs) == {"armmex": "mex", "armwin": "energy"}
    assert next_order.extractor_names(unit_defs) == ["armmex"]


ORDER_LINES = [
    "model neural_policy_v9 (the neural policy) from reason8/policy.r8policy: 590000 weights, "
    "489 answers, 281 inputs and the entities, read in 2.8 s, 2.3 MB",
    "map 'M', start 711 7215: position P1 (start 681 7376), 9 usual metal spots",
    "frame 25: armcom 18284 commander: model chose armmex 0.40; 2 of 9 possible of 9 at 10% "
    "or more: armwin 0.40 armmex 0.29",
    "frame 25: armcom 18284: armmex on usual spot 1 of 9, BARb's spot 84 at 4888 11320",
    "frame 900: armcom 18284 commander: model chose assist 0.20; 3 of 9 possible of 9 at 10% "
    "or more: armwin 0.40",
    "frame 900: armcom 18284 commander: cannot carry out assist: BARb has no assist task for it; "
    "left to BARb",
    "frame 1900: armlab 3 factory: below threshold, best armck 0.08; 0 of 12 possible of 12 "
    "at 10% or more: armck 0.08; left to BARb",
    "frame 2000: armnanotc 7 tower: no answers; 0 of 0 possible of 0 at 10% or more; left to BARb",
    "frame 2100: armcom 18284 commander: model chose armmex 0.30; 1 of 1 possible of 4 at 10% "
    "or more: armmex 1.00",
    "frame 2100: armcom 18284: armmex on BARb's metal spot",
    "frame 2500: armcom 18284 commander: cannot carry out armmex: its task ended unfinished; "
    "left to BARb",
    "model orders ended at frame 6450, contact: first contact at frame 6433, armflash by corak; "
    "BARb takes over",
]


def test_model_orders_log_counts():
    teams: dict[int, dict] = {}
    for line in ORDER_LINES:
        next_order.count_line(teams, 4, line)
    team = next_order.summary(teams[4])
    assert (team["model"], team["position"], team["usual_spots"]) == ("neural_policy_v9", "P1", 9)
    assert team["idle_builders"] == 5
    assert team["outcomes"] == {
        "model chose": 3,
        "below threshold": 1,
        "nothing possible": 0,
        "no answers": 1,
    }
    assert team["not_given"] == 1 and team["unfinished"] == 1
    assert team["not_given_reasons"] == {"BARb has no assist task for it": 1}
    assert team["decided_by_model"] == 2 and team["decided_by_model_share"] == 0.4
    assert team["left_to_barb"] == 3 and team["left_to_barb_share"] == 0.6
    assert team["by_kind"]["commander"] == {
        "idle_builders": 3,
        "model_chose": 3,
        "carried_out": 0,
        "ended_at_once": 0,
        "left_to_barb": 1,
    }
    assert team["by_kind"]["factory"] == {
        "idle_builders": 1,
        "model_chose": 0,
        "carried_out": 0,
        "ended_at_once": 0,
        "left_to_barb": 1,
    }
    assert [(minute["idle_builders"], minute["left_to_barb"]) for minute in team["by_minute"]] == [
        (2, 1),
        (3, 2),
    ]
    assert team["orders_chosen"] == {"armmex": 2, "assist": 1}
    assert team["extractors"] == {"usual spot": 1, "BARb's metal spot": 1}
    assert team["ended"]["reason"] == "contact" and team["ended"]["frame"] == 6450


def test_model_orders_that_ended_at_once_by_kind_of_answer():
    lines = [
        # an extractor whose task ended at once (a log of the library that says so)
        "frame 100: armcom 1 commander: model chose armmex 0.50; 1 of 9 possible of 9 at 10% "
        "or more: armmex 0.50",
        "frame 104: armcom 1 commander: armmex ended unfinished after 4 frames",
        "frame 104: armcom 1 commander: cannot carry out armmex: its task ended at once, "
        "unfinished; left to BARb",
        # an assist decided again within a second (an older log: no task ends)
        "frame 400: armcom 1 commander: model chose assist 0.50; 1 of 9 possible of 9 at 10% "
        "or more: assist 0.50",
        "frame 410: armcom 1 commander: model chose assist 0.50; 1 of 9 possible of 9 at 10% "
        "or more: assist 0.50",
        # that one carried out: the next decision is minutes later
        "frame 450: armcom 1 commander: carried out assist, chosen at frame 410",
        # a factory helped build, carried out
        "frame 5000: armcom 1 commander: model chose armlab 0.50; 1 of 9 possible of 9 at 10% "
        "or more: armlab 0.50",
        "frame 5000: armcom 1: armlab: helps build the one the team is building",
        "frame 5030: armcom 1 commander: carried out armlab, chosen at frame 5000",
        # a repair with no target: not given, not "ended at once"
        "frame 6000: armck 2 construction: model chose repair 0.50; 1 of 9 possible of 9 at "
        "10% or more: repair 0.50",
        "frame 6000: armck 2 construction: cannot carry out repair: no target for repair; left "
        "to BARb",
        "frame 6010: armck 2 construction: model chose armwin 0.50; 1 of 9 possible of 9 at "
        "10% or more: armwin 0.50",
        # a unit, by a factory, carried out
        "frame 7000: armlab 3 factory: model chose armck 0.50; 1 of 9 possible of 9 at 10% or "
        "more: armck 0.50",
    ]
    teams: dict[int, dict] = {}
    for line in lines:
        next_order.count_line(teams, 1, line)
    team = next_order.summary(teams[1])
    assert "events" not in team
    assert team["idle_builders"] == 7 and team["carried_out"] == 2 and team["helped_build"] == 1
    assert team["unfinished"] == 1 and team["not_given"] == 1
    assert team["ended_at_once"] == 2 and team["ended_at_once_share"] == round(2 / 7, 3)
    assert team["left_to_barb"] == 1
    assert team["by_answer"] == {
        "assist": {"chosen": 2, "not_given": 0, "ended_at_once": 1, "carried_out": 1},
        "repair": {"chosen": 1, "not_given": 1, "ended_at_once": 0, "carried_out": 0},
        "extractor": {"chosen": 1, "not_given": 0, "ended_at_once": 1, "carried_out": 0},
        "factory": {"chosen": 1, "not_given": 0, "ended_at_once": 0, "carried_out": 1},
        "other structure": {"chosen": 1, "not_given": 0, "ended_at_once": 0, "carried_out": 0},
        "unit": {"chosen": 1, "not_given": 0, "ended_at_once": 0, "carried_out": 0},
    }
    # by game minute: 0-1 (frames 100 to 450), 2 (5000) and 3 (6000 to 7000)
    assert [
        (minute["idle_builders"], minute["carried_out"], minute["ended_at_once"])
        for minute in team["by_minute"]
    ] == [(3, 1, 2), (0, 0, 0), (1, 1, 0), (3, 0, 0)]
    assert team["by_minute"][3]["left_to_barb"] == 1  # the repair not given
    assert team["by_kind"]["construction"]["left_to_barb"] == 1


def test_answer_kinds():
    tasks = {"armmex": "mex", "armlab": "factory", "armwin": "energy"}
    assert next_order.answer_kind("reclaim", "commander", tasks) == "reclaim"
    assert next_order.answer_kind("armmex", "commander", tasks) == "extractor"
    assert next_order.answer_kind("armlab", "construction", tasks) == "factory"
    assert next_order.answer_kind("armwin", "construction", tasks) == "other structure"
    assert next_order.answer_kind("armck", "factory", tasks) == "unit"


def test_model_orders_log_without_idle_builders():
    team = next_order.summary(next_order.new_team())
    assert team["idle_builders"] == 0 and team["decided_by_model_share"] is None


def test_learned_model_log_counts():
    teams: dict[int, dict] = {}
    for line in [
        "model neural_policy_v2_no_strategy (the neural policy) from reason8/policy.r8policy: "
        "590000 weights, 489 answers, 281 inputs and the entities, read in 2.8 s, 2.3 MB; "
        "skill 45.5 (the 0.9 quantile of training); 90 metal spots, the first worth 2.1; "
        "batches of at most 8",
        "first contact at frame 6433, armflash by corak; the model goes on",
        "map 'M', start 711 7215: position P1 (start 681 7376), role sea, 10 usual metal spots",
        "frame 25: armcom 18284 commander: model chose armmex 0.98; 1 of 29 possible of 414 at "
        "10% or more: armmex 0.98",
        "frame 25: armcom 18284 commander: inputs faction=Armada; position=P1; time_s=0.833",
        "frame 2417: armcom 18284 commander: BARb ordered armlab",
    ]:
        next_order.count_line(teams, 0, line)
    team = next_order.summary(teams[0])
    assert team["model"] == "neural_policy_v2_no_strategy"
    assert team["skill"] == 45.5
    assert team["skill_source"] == "the 0.9 quantile of training"
    assert (team["model_read_seconds"], team["model_megabytes"]) == (2.8, 2.3)
    assert team["contact_frame"] == 6433 and team["ended"] is None
    assert (team["position"], team["role"], team["usual_spots"]) == ("P1", "sea", 10)
    assert team["idle_builders"] == 1 and team["inputs_logged"] == 1 and team["barb_orders"] == 1


def test_a_choice_drawn_again_is_part_of_its_decision():
    lines = [
        # a rezbot's repair has no target: drawn again, resurrect, carried out
        "frame 100: armrectr 5 other: model chose repair 0.50; 2 of 3 possible of 9 at 10% or "
        "more: repair 0.50 resurrect 0.40 reclaim 0.10",
        "frame 100: armrectr 5 other: cannot carry out repair: no target for repair; drawn again",
        "frame 100: armrectr 5 other: drawn again: model chose resurrect 0.80; 2 of 2 possible "
        "of 9 at 10% or more: resurrect 0.80 reclaim 0.20; held back after it could not carry "
        "them out: repair",
        "frame 130: armrectr 5 other: carried out resurrect, chosen at frame 100",
        # a turret: nothing is left after its only job: left to BARb
        "frame 4000: armnanotc 6 tower: model chose assist 1.00; 1 of 1 possible of 9 at 10% or "
        "more: assist 1.00",
        "frame 4000: armnanotc 6 tower: cannot carry out assist: no target for assist; drawn again",
        "frame 4000: armnanotc 6 tower: drawn again: nothing possible; 0 of 0 possible of 9 at "
        "10% or more; held back after it could not carry them out: assist; left to BARb",
    ]
    teams: dict[int, dict] = {}
    for line in lines:
        next_order.count_line(teams, 2, line)
    team = next_order.summary(teams[2])
    assert team["idle_builders"] == 2 and team["drawn_again"] == 2
    assert team["not_given"] == 2 and team["not_given_reasons"] == {
        "no target for repair": 1,
        "no target for assist": 1,
    }
    assert team["decided_by_model"] == 1 and team["left_to_barb"] == 1
    assert team["by_answer"]["repair"] == {
        "chosen": 1,
        "not_given": 1,
        "ended_at_once": 0,
        "carried_out": 0,
    }
    assert team["by_answer"]["resurrect"]["carried_out"] == 1
    assert team["by_kind"]["other"] == {
        "idle_builders": 1,
        "model_chose": 1,
        "carried_out": 1,
        "ended_at_once": 0,
        "left_to_barb": 0,
    }
    assert team["by_kind"]["tower"]["left_to_barb"] == 1
    assert team["orders_chosen"] == {"assist": 1, "repair": 1, "resurrect": 1}


def test_guards_are_counted_by_kind_of_builder():
    lines = [
        "frame 3000: armcom 1 commander: gave assist: guard, factory armlab 9 at 1 2, the "
        "nearest of 1 target",
        "frame 6000: armcom 1 commander: assist ended not needed after 3000 frames",
        "frame 9000: armnanotc 4 tower: gave assist: guard, factory armlab 9 at 1 2, the "
        "nearest of 1 target",
        "frame 10800: armnanotc 4 tower: assist ended timed out after 1800 frames",
        "frame 12000: armcom 1 commander: gave assist: guard, factory armlab 9 at 1 2, the "
        "nearest of 1 target",
    ]
    teams: dict[int, dict] = {}
    for line in lines:
        next_order.count_line(teams, 0, line)
    guards = next_order.summary(teams[0])["guards"]
    # the commander's first guard: 100 s, 80 of them in the first 3 minutes (to frame 5400);
    # the second has not ended
    assert guards["commander"] == {
        "guards": 1,
        "seconds": 100.0,
        "early_seconds": 80.0,
        "ended": {"not needed": 1},
    }
    assert guards["tower"]["seconds"] == 60.0 and guards["tower"]["early_seconds"] == 0.0
    assert "open_guards" not in next_order.summary(teams[0])


def test_turrets_on_fight_take_no_decisions():
    lines = [
        "frame 900: armnanotc 6 tower: on fight next to its own place; the model does not "
        "decide for it",
        "frame 950: armcom 1 commander: model chose armmex 0.90; 1 of 2 possible of 9 at 10% or "
        "more: armmex 0.90",
        "frame 2000: armnanotc 6 tower: fight ended done after 1100 frames",
    ]
    teams: dict[int, dict] = {}
    for line in lines:
        next_order.count_line(teams, 0, line)
    team = next_order.summary(teams[0])
    assert team["towers_on_fight"] == 1 and teams[0]["own_ends"] == {}
    assert team["idle_builders"] == 1 and "tower" not in team["by_kind"]


def test_a_fallback_is_part_of_its_decision():
    lines = [
        # nothing reaches 10% but what cannot be given: the library falls back to the next
        "frame 200: armck 7 construction: model chose reclaim 0.60; 1 of 9 possible of 561 at "
        "10% or more: reclaim 0.60 armwin 0.05",
        "frame 200: armck 7 construction: cannot carry out reclaim: no target for reclaim; "
        "drawn again",
        "frame 200: armck 7 construction: drawn again: below threshold, best armwin 0.13; 0 of "
        "8 possible of 561 at 10% or more: armwin 0.13; held back after it could not carry "
        "them out: reclaim",
        "frame 200: armck 7 construction: cannot carry out repair: no target for repair; the "
        "next one falls back",
        "frame 200: armck 7 construction: falls back to armwin 0.13, the most likely answer "
        "that can be given, 2 of 8 possible",
        "frame 230: armck 7 construction: carried out armwin, chosen at frame 200",
    ]
    teams: dict[int, dict] = {}
    for line in lines:
        next_order.count_line(teams, 2, line)
    team = next_order.summary(teams[2])
    assert team["idle_builders"] == 1 and team["fell_back"] == 1
    assert team["not_given"] == 2
    assert team["by_kind"]["construction"]["carried_out"] == 1
    assert team["by_kind"]["construction"]["idle_builders"] == 1


def test_site_searches_the_budget_refused_are_counted_by_minute():
    lines = [
        "frame 1900: armck 7 construction: model chose armwin 0.60; 1 of 9 possible of 561 at "
        "10% or more: armwin 0.60",
        "frame 1900: armck 7 construction: cannot carry out armwin: the site search budget of "
        "this decision or frame is used up; drawn again",
        "frame 3700: armck 7 construction: armwin not placed again: the site search budget of "
        "this decision or frame is used up",
        "frame 3800: armck 7 construction: armwin not placed again: no site to build it near "
        "the builder",
    ]
    teams: dict[int, dict] = {}
    for line in lines:
        next_order.count_line(teams, 2, line)
    team = next_order.summary(teams[2])
    assert team["search_refused_by_minute"] == {"1": 1, "2": 1}


OWN_ORDER_LINES = [
    # an extractor on a usual spot, carried out and built
    "frame 25: armcom 1 commander: model chose armmex 0.98; 1 of 29 possible of 561 at 10% or "
    "more: armmex 0.98",
    "frame 25: armcom 1 commander: gave armmex: build armmex, usual spot 1 of 10, metal spot 58 "
    "at 808 7416, the nearest of 90 spots",
    "frame 54: armcom 1 commander: carried out armmex, chosen at frame 25",
    "frame 378: armcom 1 commander: armmex ended done after 353 frames",
    # a job with no target, drawn again: a wind turbine whose site the engine refused once
    "frame 1977: armcom 1 commander: model chose assist 0.81; 1 of 29 possible of 561 at 10% or "
    "more: assist 0.81 armwin 0.07",
    "frame 1977: armcom 1 commander: cannot carry out assist: no target for assist; drawn again",
    "frame 1977: armcom 1 commander: drawn again: model chose armwin 0.40; 2 of 28 possible of "
    "561 at 10% or more: armwin 0.40 armmex 0.39; held back after it could not carry them out: "
    "assist",
    "frame 1977: armcom 1 commander: gave armwin: build armwin, a free site at 968 7224, the "
    "nearest of 1 site",
    "frame 2010: armcom 1 commander: armwin placed again, attempt 2 of 3: nothing started at a "
    "free site at 968 7224, the nearest of 1 site; now a free site at 900 7100, the nearest of 1 "
    "site",
    "frame 2040: armcom 1 commander: carried out armwin, chosen at frame 1977",
    # a rezbot whose reclaim ended at once, then nothing is possible: it waits
    "frame 3600: armrectr 2 other: model chose reclaim 1.00; 1 of 3 possible of 561 at 10% or "
    "more: reclaim 1.00",
    "frame 3600: armrectr 2 other: gave reclaim: reclaim, cycas6 26769 at 1674 8478, the "
    "nearest of 4 targets",
    "frame 3620: armrectr 2 other: reclaim ended done after 20 frames",
    "frame 3620: armrectr 2 other: cannot carry out reclaim: its order ended at once, done; "
    "decided again",
    "frame 3650: armrectr 2 other: model chose repair 1.00; 1 of 1 possible of 561 at 10% or "
    "more: repair 1.00; held back after it could not carry them out: reclaim",
    "frame 3650: armrectr 2 other: cannot carry out repair: no target for repair; drawn again",
    "frame 3650: armrectr 2 other: drawn again: nothing possible; 0 of 0 possible of 561 at 10% "
    "or more; held back after it could not carry them out: reclaim repair; waits",
    "frame 3650: armrectr 2 other: waits 5 s, then the model decides again",
    # a turret helps build, and a unit the model has no answers for is left to BARb
    "frame 3700: armnanotc 3 tower: model chose assist 0.90; 1 of 2 possible of 561 at 10% or "
    "more: assist 0.90",
    "frame 3700: armnanotc 3 tower: gave assist: help build, armwin 9 under construction at 1 2, "
    "the nearest of 1 target",
    "frame 3800: armthing 4 other: no answers; 0 of 0 possible of 0 at 10% or more; left to BARb",
]


def test_own_orders_are_counted_per_minute_and_builder():
    teams: dict[int, dict] = {}
    for line in OWN_ORDER_LINES:
        next_order.count_line(teams, 0, line)
    team = next_order.summary(teams[0])
    own = team["own_orders"]
    assert {name: own[name] for name in next_order.OWN_EVENTS} == {
        "given": 4,
        "carried_out": 2,
        "refused": 2,
        "redrawn": 2,
        "ended_at_once": 1,
        "placed_again": 1,
        "waits": 1,
    }
    assert own["ended"] == {"done": 2}
    assert [minute["given"] for minute in own["by_minute"]] == [1, 1, 2]
    assert own["by_minute"][2]["waits"] == 1 and own["by_minute"][1]["placed_again"] == 1
    assert own["by_builder"]["armcom"]["placed_again"] == 1
    assert own["by_builder"]["armrectr"] == {
        "given": 1,
        "carried_out": 0,
        "refused": 1,
        "redrawn": 1,
        "ended_at_once": 1,
        "placed_again": 0,
        "waits": 1,
    }
    assert team["helped_build"] == 1 and team["extractors"]["usual spot"] == 1
    # a decision without an order waits; only the one with no answers is left to BARb
    assert team["left_to_barb"] == 1 and team["without_order"] == 1
    assert "without_order" in team["by_kind"]["other"]
    assert "left_to_barb" not in team["by_kind"]["other"]


def test_orders_given_as_barbs_tasks_have_no_own_orders():
    teams: dict[int, dict] = {}
    for line in ORDER_LINES:
        next_order.count_line(teams, 4, line)
    assert next_order.summary(teams[4])["own_orders"] is None


POLICY_LINES = [
    "model neural_policy_v1_no_strategy (the neural policy) from reason8/policy.r8policy: "
    "554175 weights, 561 answers, 510 inputs and the entities, read in 0.004 s, 2.26 MB; "
    "skill 45.5 (the 0.9 quantile of training); 90 metal spots, the first worth 9.02; "
    "batches of at most 8",
    "frame 25: armcom 18284 commander: model chose armmex 0.99; 1 of 29 possible of 561 at 10% "
    "or more: armmex 0.99",
    "frame 25: armcom 18284 commander: order 2 of the batch: then armmex 0.99",
    "frame 25: armcom 18284 commander: order 3 of the batch: then armwin 0.87",
    "frame 25: armcom 18284 commander: order 4 of the batch, armwin, cannot be given: no site "
    "to build it near the policy's place (64 cells tried); the batch ends",
    "frame 25: armcom 18284 commander: entities at 711 7215; units "
    "18284:50:0:-1:0:0:100:100:12:15; features; spots 0:5745:-6903:9.02:0",
    "the policy's decisions take 0.6 ms to gather the inputs and 0.7 ms in the network, "
    "a mean of 1",
    "frame 25: armcom 18284 commander: gave armmex: build armmex, usual spot 1 of 10, "
    "metal spot 58 at 808 7416, the policy's choice 1, p 0.73, of 90 it sees of 90 spots",
    "frame 25: armcom 18284 commander: queued armmex: build armmex, metal spot 54 at 536 7168, "
    "the policy's choice 2, p 0.24, of 89 it sees of 89 spots; order 2 of the batch",
    "frame 25: armcom 18284 commander: queued armwin: build armwin, a cell near the order "
    "before at 808 7120, the policy's place 3, p 0.08; order 3 of the batch",
    "frame 54: armcom 18284 commander: carried out armmex, chosen at frame 25",
    "frame 54: armcom 18284 commander: carried out armmex, queued at frame 25",
    "frame 54: armcom 18284 commander: carried out armwin, queued at frame 25",
    "frame 2545: armrectr 9533 other: model chose reclaim 0.99; 1 of 3 possible of 561 at 10% or "
    "more: reclaim 0.99",
    "frame 2545: armrectr 9533 other: gave reclaim: reclaim, cycas8 12447 at 1658 8494, the "
    "nearest of 2 targets, none of which the policy sees",
    "frame 2600: armck 22070 construction: model chose armlab 0.44; 1 of 33 possible of 561 at 10% "
    "or more: armlab 0.44",
    "frame 2600: armck 22070 construction: gave armlab: build armlab, a free site at 912 7152 near "
    "the policy's place, after 64 cells that cannot be built on",
]


def test_policy_batches_and_picks_are_counted():
    teams: dict[int, dict] = {}
    for line in POLICY_LINES:
        next_order.count_line(teams, 0, line)
    team = next_order.summary(teams[0])
    policy = team["policy"]
    assert team["model"] == "neural_policy_v1_no_strategy"
    assert policy["batches"] == 1 and policy["queued"] == 2
    assert policy["queued_by_position"] == {"2": 1, "3": 1}
    assert policy["queued_chosen"] == {"armmex": 1, "armwin": 1}
    assert policy["queued_carried_out"] == 2 and policy["batch_ended_not_given"] == 1
    assert policy["spots"] == {"policy": 2, "its_first": 1, "nearest_unseen": 0}
    assert policy["targets"] == {"policy": 0, "its_first": 0, "nearest_unseen": 1}
    assert policy["places"] == {
        "policy_cell": 1,
        "its_first": 0,
        "site_finder": 1,
        "median_cell_rank": 3,
    }
    assert policy["entities_logged"] == 1 and policy["network_ms"] == 0.7
    # the queued orders are no decisions of their own, and their extractors are counted
    assert team["idle_builders"] == 3 and team["carried_out"] == 1
    assert team["extractors"] == {"usual spot": 1, "BARb's metal spot": 0, "other free spot": 1}


def test_slow_decisions_are_counted_with_worst_breakdown():
    teams: dict[int, dict] = {}
    first = events.RECORDS["slow_decision"](
        kind="slow_decision",
        frame=1200,
        team=2,
        ai=0,
        unit=101,
        unit_def="armck",
        builder_kind="construction",
        ms=62.5,
        ended_ms=0.1,
        decided_ms=40.0,
        prepared_ms=20.0,
        fell_back_ms=0.0,
        batched_ms=2.0,
        given_ms=0.4,
        search_ms=18.5,
        search_places=12000,
        write_ms=0.2,
        draws=2,
        answer="armwin",
    )
    second = events.RECORDS["slow_decision"](
        kind="slow_decision",
        frame=4800,
        team=2,
        ai=0,
        unit=202,
        unit_def="armcom",
        builder_kind="commander",
        ms=115.2,
        ended_ms=0.2,
        decided_ms=85.0,
        prepared_ms=25.0,
        fell_back_ms=1.0,
        batched_ms=3.5,
        given_ms=0.5,
        search_ms=22.0,
        search_places=25000,
        write_ms=0.3,
        draws=3,
        answer="armlab",
    )
    next_order.count_event(teams, first)
    next_order.count_event(teams, second)
    team = next_order.summary(teams[2])
    assert team["slow_decisions"] == {
        "count": 2,
        "max_ms": 115.2,
        "worst": {
            "frame": 4800,
            "unit": 202,
            "unit_def": "armcom",
            "builder_kind": "commander",
            "ms": 115.2,
            "ended_ms": 0.2,
            "decided_ms": 85.0,
            "prepared_ms": 25.0,
            "fell_back_ms": 1.0,
            "batched_ms": 3.5,
            "given_ms": 0.5,
            "search_ms": 22.0,
            "search_places": 25000,
            "write_ms": 0.3,
            "draws": 3,
            "answer": "armlab",
        },
    }
    empty = next_order.summary(next_order.new_team())
    assert empty["slow_decisions"] == {"count": 0, "max_ms": None, "worst": None}


def test_looks_at_factories_are_counted_by_what_they_do():
    def check(changes):
        fields = {"unit": 7, "x": 10.0, "z": 20.0, "p": 0.5, "changes": changes}
        return events.make("factory_check", team=0, builder_kind="factory", **fields)

    def queue(running, taken_out, repeat, was_repeat):
        return events.make(
            "factory_queue",
            team=0,
            unit=7,
            running=running,
            answers=["armpw"],
            p_replace=0.5,
            replaces=bool(taken_out),
            taken_out=taken_out,
            p_repeat=0.5,
            repeat=repeat,
            was_repeat=was_repeat,
        )

    teams: dict[int, dict] = {}
    for event in [
        *map(check, (False, False, True, True)),
        check(True),  # nothing could be given
        queue(running=True, taken_out=0, repeat=True, was_repeat=True),
        queue(running=True, taken_out=9, repeat=False, was_repeat=True),
        queue(running=False, taken_out=0, repeat=True, was_repeat=False),
        queue(running=True, taken_out="9", repeat=True, was_repeat=True),
        check(None),
    ]:
        next_order.count_event(teams, event)
    assert next_order.summary(teams[0])["factory_looks"] == {
        "checks": 5,
        "left_alone": 2,
        "added": 1,
        "replaced": 1,
        "units_taken_out": 9,
        "repeat_turned_off": 1,
        "idle_looks": 1,
        "idle_looks_left_on_repeat": 1,
        "malformed": 2,
    }


def test_a_policy_without_answers_about_queues_has_no_looks():
    assert next_order.summary(next_order.new_team())["factory_looks"] is None
