"""Tests for the plan's cache (`reason8.workflow.cache`): it changes no verdict of the plan,
notices a file that changed, and survives a cache file it cannot trust."""

import hashlib
import io
import json
import os
import shutil

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.headless import tables as state_tables
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables
from reason8.workflow import cache, plan
from tests.bot.test_build import write_rapid_package
from tests.workflow.conftest import write_replay_tables, write_state

PARTS = ("game tables of", "unit files of", "replay tables in")


def planned(args, capsys, *, no_cache=False):
    """The plan's exit code, its stdout without the first line, which holds the time it
    took, and the outcome of each slow part it reported on stderr, by part."""
    args.no_cache = no_cache
    code = plan.run(args)
    out, err = capsys.readouterr()
    return code, out.split("\n", 1)[1], outcomes(err)


def outcomes(err):
    found = {part: [] for part in PARTS}
    for line in err.splitlines():
        part = next((part for part in PARTS if line.startswith(part)), None)
        if part is None or line.endswith(" ..."):
            continue
        what_and_outcome, _, seconds = line.rpartition(", ")
        assert seconds.endswith(" s")
        found[part].append(what_and_outcome.split(": ", 1)[1])
    return found


def test_a_warm_cache_and_no_cache_give_the_cold_plan(built, capsys):
    args, _, _ = built
    cold = planned(args, capsys)
    warm = planned(args, capsys)
    again = planned(args, capsys, no_cache=True)
    assert cold[:2] == warm[:2] == again[:2]
    assert cold[1].rstrip().endswith("nothing to do")
    for run in (cold, again):
        assert run[2]["game tables of"][0] == "0 from the cache, 1 read"
        assert run[2]["unit files of"] == ["read, now in the cache"]
        assert run[2]["replay tables in"] == ["1 days, 0 from the cache, 1 read"]
    assert set(warm[2]["game tables of"]) == {"1 from the cache, 0 read"}
    assert warm[2]["unit files of"] == ["from the cache"]
    assert warm[2]["replay tables in"] == ["1 days, 1 from the cache, 0 read"]


def test_a_refused_plan_is_the_same_from_the_cache(data, capsys):
    args, _, _ = data
    write_state(args.state_dir, "game", game="Missing Version")
    cold = planned(args, capsys)
    warm = planned(args, capsys)
    assert cold[0] == warm[0] == 1
    assert cold[1] == warm[1]
    assert "'Missing Version' (1 games)" in warm[1]


def test_the_plan_notices_a_state_file_written_again(built, capsys):
    args, _, _ = built
    assert planned(args, capsys)[0] == 0
    # another game version: a new size or time keys the file anew, and the plan reads it
    write_state(args.state_dir, "game", game="Missing Version", tables=("game",))
    code, out, parts = planned(args, capsys)
    assert code == 1
    assert "'Missing Version' (1 games)" in out
    assert parts["game tables of"][0] == "0 from the cache, 1 read"


def test_the_plan_notices_a_game_version_changed(built, capsys, tmp_path):
    args, _, _ = built
    assert planned(args, capsys)[0] == 0
    shutil.rmtree(tmp_path / "bar" / "packages")
    shutil.rmtree(tmp_path / "bar" / "rapid")
    write_rapid_package(tmp_path / "bar", "Selected", {"units/armcom.lua": b"return {1}"})
    code, out, parts = planned(args, capsys)
    assert code == 0
    assert "changed rebuild inputs (packages)" in out
    assert parts["unit files of"] == ["read, now in the cache"]


def test_the_plan_notices_a_pooled_unit_file_gone(built, capsys, tmp_path):
    args, _, _ = built
    assert planned(args, capsys)[0] == 0
    for pooled in (tmp_path / "bar" / "pool").rglob("*.gz"):
        pooled.unlink()
    code, out, _ = planned(args, capsys)
    assert code == 1
    assert "decision table" in out and "an input cannot be read" in out


def test_the_plan_notices_a_replay_day_written_again(data, capsys):
    args, _, _ = data
    assert planned(args, capsys)[0] == 0
    shutil.rmtree(replay_tables.tables_dir())
    write_replay_tables("another")
    code, out, parts = planned(args, capsys)
    assert code == 1
    assert "replay tables: none of 1 re-simulated games parsed" in out
    assert parts["replay tables in"] == ["1 days, 0 from the cache, 1 read"]


def rewrite(path, *, header=None, payload=None):
    """A cache file with its header or payload changed, its checksum made to fit unless
    the header is given whole."""
    first, _, rest = path.read_bytes().partition(b"\n")
    written = json.loads(first)
    rest = rest if payload is None else payload(rest)
    if header is None:
        header = {**written, "sha256": hashlib.sha256(rest).hexdigest()}
    else:
        header = {**written, **header}
        header["sha256"] = hashlib.sha256(rest).hexdigest()
    path.write_bytes(json.dumps(header).encode() + b"\n" + rest)


def change_last_byte(payload):
    return payload[:-1] + bytes([payload[-1] ^ 1])


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.write_bytes(b""),
        lambda path: path.write_bytes(b"not a cache"),
        lambda path: path.write_bytes(path.read_bytes()[:-3]),
        lambda path: rewrite(path, payload=lambda rest: b'{"other": [1, 2]}'),
        lambda path: rewrite(path, payload=lambda rest: b"\xff\xfe"),
        lambda path: rewrite(path, header={"code": "other code"}),
        lambda path: rewrite(path, header={"data_dir": "/elsewhere"}),
    ],
    ids=[
        "empty",
        "garbage",
        "cut short",
        "entries of other kinds",
        "payload of no format",
        "other code",
        "other data directory",
    ],
)
def test_a_cache_file_that_cannot_be_trusted_is_read_again(built, capsys, damage):
    args, _, _ = built
    cold = planned(args, capsys)
    for path in cache.directory().iterdir():
        damage(path)
    damaged = planned(args, capsys)
    assert damaged[:2] == cold[:2]
    assert damaged[2]["game tables of"][0] == "0 from the cache, 1 read"
    assert damaged[2]["unit files of"] == ["read, now in the cache"]
    assert damaged[2]["replay tables in"] == ["1 days, 0 from the cache, 1 read"]
    warm = planned(args, capsys)
    assert warm[2]["unit files of"] == ["from the cache"]
    assert warm[2]["replay tables in"] == ["1 days, 1 from the cache, 0 read"]


def test_a_payload_changed_after_its_checksum_is_not_trusted(built, capsys):
    args, _, _ = built
    planned(args, capsys)
    unit_files = cache.directory() / cache.UNIT_FILES_FILE
    first, _, rest = unit_files.read_bytes().partition(b"\n")
    sets = json.loads(rest)
    sets[0]["digest"] = "0" * 64
    # still a valid list of sets, but not the one the checksum was taken of
    unit_files.write_bytes(first + b"\n" + json.dumps(sets).encode())
    days = cache.directory() / cache.REPLAY_DAYS_FILE
    first, _, rest = days.read_bytes().partition(b"\n")
    days.write_bytes(first + b"\n" + rest.replace(b'"stored": {', b'"stored": {"x": 1, ', 1))
    states = cache.directory() / cache.GAME_STATES_FILE
    first, _, rest = states.read_bytes().partition(b"\n")
    states.write_bytes(first + b"\n" + change_last_byte(rest))
    found = cache.PlanCache(cache.directory(), cache.Progress(io.StringIO()))
    assert found._states.is_empty() and not found._unit_sets and not found._days
    _, out, parts = planned(args, capsys)
    assert out.rstrip().endswith("nothing to do")
    assert parts["unit files of"] == ["read, now in the cache"]


def test_game_states_are_the_rebuilds_for_any_mix_of_cached_and_new(tmp_path):
    states = tmp_path / "state"
    for replay, game in (("a", "A"), ("b", "B"), ("c", "C")):
        write_state(states, replay, game=game, tables=("game",))
    # files of no row and of two rows: every row keeps the file it came from
    for replay, rows in (("empty", []), ("two", ["T1", "T2"])):
        pl.DataFrame(
            [{"replay": replay, "game": game} for game in rows],
            schema=state_tables.TABLE_SCHEMAS["game"],
        ).write_parquet(state_tables.table_path(decision_table.state_stem(states, replay), "game"))
    # read together, the two files give two rows, one each by count only
    asked = [
        ["empty", "two"],
        ["b", "b"],
        ["a", "two"],
        ["c", "missing", "empty", "two", "a", "b"],
        ["empty"],
        ["two", "a", "two"],
        ["a", "a"],
        ["a"],
    ]
    kept = tmp_path / "kept"
    first = cache.PlanCache(kept, cache.Progress(io.StringIO()))
    for replays in asked:
        assert_frame_equal(
            first.game_states(states, replays), decision_table.game_states(states, replays)
        )
    first.save()
    second = cache.PlanCache(kept, cache.Progress(io.StringIO()))
    for replays in asked:
        assert_frame_equal(
            second.game_states(states, replays), decision_table.game_states(states, replays)
        )
    write_state(states, "a", game="A, again", tables=("game",))
    found = cache.PlanCache(kept, cache.Progress(io.StringIO())).game_states(states, ["b", "a"])
    assert_frame_equal(found, decision_table.game_states(states, ["b", "a"]))
    assert found["game"].to_list() == ["B", "A, again"]


def test_the_cache_is_lent_only_while_the_plan_runs(tmp_path):
    originals = (decision_table.game_states, rebuild._unit_files, replay_tables.stored_replays)
    kept = cache.PlanCache(tmp_path / "kept", cache.Progress(io.StringIO()))
    with pytest.raises(RuntimeError, match="first"), cache.lent(kept):
        assert decision_table.game_states == kept.game_states
        assert rebuild._unit_files == kept.unit_files
        assert replay_tables.stored_replays == kept.stored_replays
        with pytest.raises(RuntimeError, match="already lent"), cache.lent(kept):
            pass
        raise RuntimeError("first")
    assert (decision_table.game_states, rebuild._unit_files, replay_tables.stored_replays) == (
        originals
    )


def test_cache_stored_replays_forwards_and_bypasses_on_allow_corrupt(tmp_path):
    day = "2026-11-01"
    day_dir = tmp_path / f"date={day}"
    day_dir.mkdir()
    (day_dir / f"{day}.{replay_tables.TABLES[0]}.parquet").write_bytes(b"corrupt")
    kept = cache.PlanCache(tmp_path / "kept", cache.Progress(io.StringIO()))
    with pytest.raises(pl.exceptions.ComputeError):
        kept.stored_replays(day_dir, day)
    assert kept.stored_replays(day_dir, day, allow_corrupt=True) is None
    assert str(day_dir) not in kept._days


def test_a_cache_that_cannot_be_written_leaves_the_plan_alone(built, capsys):
    args, _, _ = built
    blocked = data_dir() / cache.AREA
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("a file where the cache's folder belongs")
    args.no_cache = False
    assert plan.run(args) == 0
    out, err = capsys.readouterr()
    assert out.rstrip().endswith("nothing to do")
    assert "was not written" in err
    assert not any(name.endswith(".tmp") for name in os.listdir(blocked.parent))
