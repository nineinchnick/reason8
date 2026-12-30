"""Governor diagnostics use only verified Reason8 seats and the available event fields."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from reason8.bot import events
from reason8.evaluation import diagnose
from tests.evaluation.diagnose_fixtures import (
    FPM,
    ROLE_LOOKUP,
    SYNTHETIC_PKG_BYTES,
    UNIT_META,
    _make_game,
)


@pytest.fixture(autouse=True)
def _synthetic_game_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "synthetic.sdp"
    pkg.write_bytes(SYNTHETIC_PKG_BYTES)
    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg)


def test_phases_pool_whole_minutes_and_include_partial_waits(tmp_path: Path) -> None:
    minutes = [_minute(i, actions=22) for i in range(1, 46)]
    minutes[0] = replace(minutes[0], actions=23, action_frames=[-1, *minutes[0].action_frames])
    minutes[10] = _minute(11, actions=0)
    minutes[19] = _minute(20, actions=59, wait=29)
    minutes[20] = _minute(21, actions=60, wait=30)
    minutes[29] = _minute(30, actions=60, wait=89)
    minutes[30] = _minute(31, actions=60, wait=90)
    minutes[44] = replace(_minute(45, actions=1, wait=300), part=True)
    extra = [
        events.make("control_gesture", frame=20 * FPM, team=0, given=1),
        events.make("control_gesture", frame=20 * FPM, team=0, given=3),
        events.make("control_gesture", frame=20 * FPM, team=0, given=0),
        events.make("control_gesture", frame=20 * FPM, team=0, given=True),
        replace(_minute(21, actions=10), team=8),
    ]
    _make_game(
        tmp_path / "g",
        end_frame=45 * FPM - 300,
        extra_bot_events=minutes + extra,
        compress_events=True,
    )
    report = _diagnose(tmp_path)
    health = report["candidate"]["governor"]
    phases = health["phases"]
    assert phases["0-10m"]["apm"] == 22
    assert phases["10-20m"]["apm"] == (8 * 22 + 59) / 10
    assert phases["10-20m"]["wait_1s_pct"] == 0
    assert phases["20-30m"]["busy_pct"] == 20
    assert phases["20-30m"]["wait_1s_pct"] == 20
    assert phases["20-30m"]["wait_3s_pct"] == 0
    assert phases["30-45m"]["whole_minutes"] == 14
    assert phases["20m+"]["rows"] == 25
    assert phases["20m+"]["wait_3s_pct"] == 8
    assert phases["20m+"]["max_wait_s"] == 10
    assert phases["20m+"]["single_gesture_pct"] == 50
    assert phases["Overall"]["apm"] == (39 * 22 + 59 + 3 * 60) / 44
    assert health["human_apm"]["Overall"] == 38.21
    rendered = diagnose.render_markdown(report)
    assert "## 7. Governor & APM Health" in rendered
    assert "Human 30-40 38.2" in rendered
    assert "20m+ seen" in rendered
    assert "Verified 20m+ retreat logs by seat: 0/8" in rendered
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(("actions", "status"), [(21, "flagged"), (22, "passed")])
def test_short_screen_skips_late_checks(tmp_path: Path, actions: int, status: str) -> None:
    minutes = [_minute(i, actions=actions) for i in range(1, 11)]
    _make_game(tmp_path / "g", end_frame=10 * FPM, extra_bot_events=minutes)
    report = _diagnose(tmp_path)
    outcomes = _outcomes(report)
    assert outcomes["opening_apm"] == status
    assert outcomes["late_deferred_pct"] == outcomes["late_wait_3s_pct"] == "not_evaluated"
    rendered = diagnose.render_markdown(report)
    assert rendered.count("Late governor checks skipped") == 1
    assert "20m+ seen" not in rendered
    assert "20m+ retreats:" not in rendered


@pytest.mark.parametrize(("rows", "status"), [(4, "flagged"), (5, "passed")])
def test_late_flags_include_exact_quarter(tmp_path: Path, rows: int, status: str) -> None:
    minutes = [_minute(21 + i, actions=1, wait=90 if i == 0 else 0) for i in range(rows)]
    _make_game(tmp_path / "g", end_frame=45 * FPM, extra_bot_events=minutes)
    outcomes = _outcomes(_diagnose(tmp_path))
    assert outcomes["late_deferred_pct"] == outcomes["late_wait_3s_pct"] == status
    assert outcomes["opening_apm"] == "not_evaluated"


def test_recipient_shares_pool_priorities_and_bound_waits_at_dispatch(tmp_path: Path) -> None:
    # Each class sent two, one or two of them late. A deferred order from
    # last minute can be one of the three delayed sends.
    row = replace(
        _minute(21, actions=1),
        seen=6,
        deferred=2,
        sent_later=3,
        sent_at_once=1,
        worst_delay=60,
        by_recipient={
            "army": {"normal": _split(1, sent=1, deferred=1, delay=60), "high": _split(1, sent=1)},
            "builder": {"high": _split(4, sent=2, deferred=1, delay=30)},
        },
    )
    _make_game(tmp_path / "g", extra_bot_events=[row])
    report = _diagnose(tmp_path)
    recipients = report["candidate"]["governor"]["phases"]["20m+"]["by_recipient"]
    assert recipients["army"]["seen_pct"] == pytest.approx(100 / 3)
    assert recipients["army"]["deferred_pct"] == 50
    assert recipients["builder"]["deferred_pct"] == 25
    assert recipients["army"]["mean_wait_min_s"] == 1
    assert recipients["army"]["mean_wait_max_s"] == 2
    assert recipients["builder"]["mean_wait_min_s"] == 0.5
    assert recipients["All"]["mean_wait_min_s"] == recipients["All"]["mean_wait_max_s"] == 1
    assert recipients["factory"]["mean_wait_min_s"] is None
    assert "1.00-2.00" in diagnose.render_markdown(report)


def test_missing_or_malformed_splits_do_not_distort_phase_counts(tmp_path: Path) -> None:
    split = _split(1, sent=1)
    invalid = [
        None,
        [],
        {"army": None},
        {"army": {"high": {}}},
        {"army": {"high": split | {"seen": 2}}},
        {"army": {"high": split | {"delay_frames": -1}}},
    ]
    invalid += [{"army": {"high": split | {key: False}}} for key in split]
    rows = [
        replace(_minute(i, actions=1), by_recipient=value) for i, value in enumerate(invalid, 1)
    ]
    rows.extend(
        [
            replace(_minute(20, actions=1), actions=True),
            replace(_minute(21, actions=1), worst_delay=True),
            replace(_minute(22, actions=1), part=0),
            replace(_minute(23, actions=1), action_frames=[True]),
        ]
    )
    _make_game(tmp_path / "g", extra_bot_events=rows)
    report = _diagnose(tmp_path)
    phase = report["candidate"]["governor"]["phases"]["Overall"]
    assert phase["rows"] == len(invalid)
    assert phase["by_recipient"] == {}
    rendered = diagnose.render_markdown(report)
    assert "Valid by_recipient rows: 0/" in rendered
    assert "Commands and Deferrals by Recipient" not in rendered


def test_absent_files_and_legacy_logs_disclose_coverage(tmp_path: Path) -> None:
    no_events = _make_game(tmp_path / "cand" / "game")
    for path in events.event_files(no_events / "run"):
        path.unlink()
    _make_game(tmp_path / "base" / "game")
    report = _diagnose(tmp_path / "cand", baseline_dir=tmp_path / "base")
    assert set(_outcomes(report).values()) == {"not_evaluated"}
    rendered = diagnose.render_markdown(report)
    assert "Missing Reason8 event files in 1/1 games" in rendered
    assert "Played models and settings unverified" in rendered
    assert "Baseline: Governor checks skipped" in rendered
    assert "## 7." not in rendered


def test_retreat_budget_uses_prior_charges_including_previous_minute(tmp_path: Path) -> None:
    start = 20 * FPM
    minutes = [_minute(i, actions=0) for i in range(1, 22)]
    minutes[19] = replace(_minute(20, actions=2), action_frames=[start - 1, start - 1])
    minutes[20] = replace(_minute(21, actions=2), action_frames=[start + 10, start + 10])
    inputs = [
        events.make("general_retreat_inputs", frame=frame, team=0, risk=risk, inputs=[hp])
        for frame, risk, hp in (
            (start - 1, 0.8, 40),
            (start, 0.5, 95),
            (start + 1, 0.49, 50),
            (start + 2, 0.9, 98),
            (start + 10, 0.6, 70),
        )
    ]
    extra = [
        *minutes,
        _total(minutes),
        *inputs,
        events.make("general_retreats", team=0, started=3, rated=5),
    ]
    _make_game(tmp_path / "g", end_frame=21 * FPM, extra_bot_events=extra)
    report = _diagnose(tmp_path)
    health = report["candidate"]["governor"]
    assert health["checked_seats"] == health["retreat_seats"] == 1
    assert health["late_retreats"] == 2
    assert health["empty_budget"] == 1
    assert "1/2 (50.0%)" in diagnose.render_markdown(report)


@pytest.mark.parametrize(
    ("risk", "rated", "started"), [(True, 1, 1), (0.9, 2, 1), (0.9, 1, 0), (0.9, 1, True)]
)
def test_unverified_retreats_leave_a_gap_instead_of_a_zero(
    tmp_path: Path, risk: float, rated: int, started: int
) -> None:
    minutes = [_minute(i, actions=0) for i in range(1, 22)]
    extra = [
        *minutes,
        _total(minutes),
        events.make("general_retreat_inputs", frame=20 * FPM, team=0, risk=risk, inputs=[40]),
        events.make("general_retreats", team=0, started=started, rated=rated),
    ]
    _make_game(tmp_path / "g", end_frame=21 * FPM, extra_bot_events=extra)
    report = _diagnose(tmp_path)
    assert report["candidate"]["governor"]["late_retreats"] is None
    assert "Verified 20m+ retreat logs by seat: 0/8" in diagnose.render_markdown(report)


def test_late_commands_can_be_absent_despite_valid_minutes(tmp_path: Path) -> None:
    quiet = replace(_minute(21, actions=0), seen=0, sent_at_once=0, by_recipient={})
    cutoff = replace(_minute(22, actions=1, wait=90), part=True)
    _make_game(tmp_path / "g", end_frame=21 * FPM, extra_bot_events=[quiet, cutoff])
    report = _diagnose(tmp_path)
    late = report["candidate"]["governor"]["phases"]["20m+"]
    assert late["whole_minutes"] == late["rows"] == 1
    assert late["apm"] == 0
    assert late["deferred_pct"] is None
    assert _outcomes(report)["late_deferred_pct"] == "not_evaluated"
    assert _outcomes(report)["late_wait_3s_pct"] == "passed"


def test_rolling_cap_crosses_minute_boundary_and_only_flags_candidate(tmp_path: Path) -> None:
    start = 20 * FPM
    minutes = [
        replace(_minute(20, actions=5), action_frames=[start - 1] * 5),
        replace(_minute(21, actions=4), action_frames=[start] * 4),
    ]
    _make_game(tmp_path / "bad" / "g", extra_bot_events=minutes + [_total(minutes)])
    _make_game(tmp_path / "good" / "g", extra_bot_events=[_minute(1, actions=0)])
    report = _diagnose(tmp_path / "bad", baseline_dir=tmp_path / "good")
    assert _outcomes(report)["governor_violations"] == "flagged"
    reverse = _diagnose(tmp_path / "good", baseline_dir=tmp_path / "bad")
    assert _outcomes(reverse)["governor_violations"] == "not_evaluated"
    assert reverse["baseline"]["governor"]["violations"] == 1
    assert "Governor & APM by Phase (bad)" in diagnose.render_markdown(reverse)


def _diagnose(directory: Path, **kwargs: Any) -> dict:
    return diagnose.diagnose_runs(directory, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP, **kwargs)


def _outcomes(report: dict) -> dict[str, str]:
    return {
        entry["metric"]: entry["status"]
        for entry in report["check_outcomes"]
        if entry["category"] == "governor"
    }


def _minute(minute: int, *, actions: int, wait: int = 0) -> events.Event:
    first = (minute - 1) * FPM
    seen = max(1, actions)
    deferred = int(wait > 0)
    return events.make(
        "governor_minute",
        frame=minute * FPM,
        team=0,
        minute=minute,
        part=False,
        actions=actions,
        action_frames=[first + i * 30 for i in range(actions)],
        seen=seen,
        sent_at_once=seen - deferred,
        deferred=deferred,
        sent_later=deferred,
        worst_delay=wait,
        collapsed=0,
        withdrawn=0,
        expired=0,
        dropped=0,
        failed=0,
        held=0,
        by_recipient={"army": {"normal": _split(seen, sent=seen, deferred=deferred, delay=wait)}},
    )


def _split(seen: int, *, sent: int, deferred: int = 0, delay: int = 0) -> dict[str, int]:
    return {"seen": seen, "sent": sent, "deferred": deferred, "delay_frames": delay, "held": 0}


def _total(minutes: list[events.Event]) -> events.Event:
    counts = {key: sum(getattr(row, key) for row in minutes) for key in events.GOVERNOR_COUNTERS}
    return events.make("governor_total", team=0, frame=minutes[-1].frame, **counts)
