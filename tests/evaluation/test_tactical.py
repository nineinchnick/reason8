"""Checks for the fixed tactical screen that need no game engine."""

from collections import Counter

import pytest

from reason8.evaluation.scenario import load_scenario
from tools.tactical.report import interval
from tools.tactical.screen import ROOT
from tools.tactical.search import metrics, options


def test_fights_keep_source_games_separate():
    sources = set()
    for split, expected in (("train", 10), ("held", 6)):
        paths = list((ROOT / split).glob("*.toml"))
        assert len(paths) == expected
        maps = Counter()
        for path in paths:
            source = path.read_text().splitlines()[0]
            assert source not in sources
            sources.add(source)
            fight = load_scenario(str(path))
            assert fight.frames == 1350
            assert not fight.enemy.orders
            maps[fight.map_name] += 1
        assert len(maps) == 3
        if split == "held":
            assert set(maps.values()) == {2}


def test_only_one_withdrawal_dimension_changes_in_each_ablation():
    baseline = options(80, 0)
    assert baseline == {"tactical_officer": "off", "general_retreat_cut": "0.80"}
    assert options(65, 0) == baseline | {"general_retreat_cut": "0.65"}
    assert options(80, 240) == baseline | {"tactical_officer": "local.240.90.0.0.0"}
    assert options(65, 0, (85, -20, 10, 5)) == options(65, 0) | {
        "tactical_officer": "full.0.85.-20.10.5"
    }


def test_trade_and_deaths_pool_counts_including_fights_without_retreats():
    games = [
        dict(seed=1, destroyed=10, lost=20, died=0, started=0),
        dict(seed=2, destroyed=50, lost=10, died=2, started=2),
        dict(seed=3, destroyed=20, lost=10, died=1, started=2),
    ]
    assert metrics(games) == (2, 0.75)
    improved = [row | {"destroyed": row["destroyed"] + row["lost"], "died": 0} for row in games]
    for row in games + improved:
        row.update(exposed=5, standing=3, followed=0, survived=0)
    trade, deaths, survival, cohort, *_ = interval(games, improved, "seed")
    assert survival == (None, None, None)
    assert cohort == (0, 0, 0)
    assert trade == pytest.approx((1, 1, 1))
    assert deaths[0] == 75
    assert deaths[1] < deaths[0] < deaths[2]


def test_follow_up_ignores_return_and_second_trigger_and_censors_late_starts():
    from tools.tactical.screen import survival

    counts = survival(
        exposed=[1, 2, 3, 4, 5],
        starts=[(1, 150), (1, 300), (2, 750), (3, 751), (4, 150)],
        deaths=[(1, 750), (2, 1349), (3, 800), (4, 749), (6, 100)],
    )
    assert counts == dict(exposed=5, standing=1, followed=3, late=1, survived=1)


def test_replay_peak_can_veto_clean_live_governor():
    from tools.tactical.smoke import audit

    teams = [str(i) for i in range(8)]
    timings = {team: {"max_ms": 50} for team in teams}
    live = {team: {"ok": True, "windows": {"5 min": {"most": 250}}} for team in teams}
    check = {
        "ok": True,
        "log": {
            "governor_by_team": live,
            "general_times_by_team": timings,
            "general_retreats_by_team": timings,
        },
        "teams": [
            {"team": team, "replay_budget": {"windows": {"5 min": {"most": 250}}}} for team in teams
        ],
    }
    log = "\n".join(f"team {team}: officer ticks 600 max_ms 1.99" for team in teams)
    assert audit(check, log)["passed"]
    check["teams"][-1]["replay_budget"]["windows"]["5 min"]["most"] = 251
    assert not audit(check, log)["passed"]
    with pytest.raises(ValueError, match="eight teams"):
        audit(check, log.split("\n", 1)[1])
