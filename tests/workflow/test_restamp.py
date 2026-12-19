"""Tests for renewing the rebuild's records (`reason8.workflow.restamp`): a change of code or
dependencies that changes no rows renews the records of its step and of those after it, and
any difference, other change or step that cannot be compared refuses and leaves the records
as they were."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import polars as pl
import pytest

from reason8 import cli
from reason8.context import rebuild
from reason8.context.rebuild_cache import MARKER
from reason8.paths import data_dir
from reason8.workflow import plan, restamp
from reason8.workflow import run as building


@pytest.fixture
def stored(data, monkeypatch, tmp_path):
    """The tiny data directory built by builders whose rows depend on the games they are
    given and on the code they run: `changes` holds what the base's code and this code add
    to each step's rows, as a code change that alters rows would."""
    args, paths, calls = data
    changes = {"base": {"decisions": 0.0, "policy": 0.0}, "new": {"decisions": 0.0, "policy": 0.0}}

    def rows(sample, step, side):
        return pl.DataFrame(
            {
                "match_id": [match for match in sample["match_id"] for _ in range(3)],
                "value": [
                    index + float(match) + changes[side][step]
                    for match in sample["match_id"]
                    for index in range(3)
                ],
            }
        )

    def write(out, sample, step, side):
        work = out.with_name(out.name + ".building")
        work.mkdir(parents=True, exist_ok=True)
        rows(sample, step, side).write_parquet(work / "train.parquet")
        sample.select("match_id", "replay_file_name", "map", "split").with_columns(
            replay=pl.col("replay_file_name").str.strip_suffix(".sdfz"), game=pl.lit("Selected")
        ).write_parquet(work / "games.parquet")
        pl.DataFrame({"unit_def": ["mobile"]}).write_parquet(work / "unit_types.parquet")
        built = time.time_ns()
        manifest = {
            "built_at": str(built),
            "code": {"commit": f"{built:x}", "dirty": False},
            "build_seconds": built % 1000,
            "bytes": {"train.parquet": built % 7},
            "games": sample.height,
        }
        (work / "manifest.json").write_text(json.dumps(manifest))
        (work / "README.md").write_text(f"- built: {built}\n")
        work.rename(out)

    monkeypatch.setattr(
        rebuild.decision_table,
        "build_table",
        lambda out, sample, **settings: write(out, sample, "decisions", "base"),
    )
    monkeypatch.setattr(
        rebuild.policy,
        "build_policy_table",
        lambda out, *, decisions, **settings: write(
            out, pl.read_parquet(decisions / "games.parquet"), "policy", "base"
        ),
    )
    assert rebuild.run(args) == 0
    calls.clear()
    base_tree = tmp_path / "base tree"
    base_tree.mkdir()
    (base_tree / "uv.lock").write_text(LOCK)
    new_tree = tmp_path / "this tree"
    new_tree.mkdir()
    (new_tree / "uv.lock").write_text(LOCK)
    monkeypatch.setattr(restamp, "REPO_ROOT", new_tree)
    built = []

    def build_in(tree, request):
        side = "base" if tree == base_tree else "new"
        built.append((side, request["step"]))
        out = Path(request["out"])
        if request["step"] == "decisions":
            write(out, pl.read_parquet(request["sample"]), "decisions", side)
        else:
            write(
                out, pl.read_parquet(Path(request["decisions"]) / "games.parquet"), "policy", side
            )

    monkeypatch.setattr(restamp, "build_in", build_in)
    monkeypatch.setattr(restamp, "Base", lambda ref, tree: FakeBase(ref, base_tree, paths))
    args.games, args.base = restamp.GAMES, "base-commit"
    return args, paths, changes, built


#: A lock file with one package, as uv writes them.
LOCK = """version = 1

[[package]]
name = "polars"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "reason8"
version = "0.1.0"
source = { editable = "." }
dependencies = [
    { name = "polars" },
]

[package.metadata]
requires-dist = [{ name = "polars", specifier = ">=1" }]

[[package]]
name = "tools"
version = "0.1.0"
source = { editable = "tools" }
"""


class FakeBase:
    """The base commit, its fingerprints those the records hold, as the code that built
    the stored tables gives them."""

    def __init__(self, ref, tree, paths):
        self.ref, self.tree = ref, tree
        self.recorded = {
            step: json.loads((paths[step] / MARKER).read_text())["inputs"] for step in paths
        }

    def fingerprints(self):
        return {
            "code": {step: self.recorded[step]["code"] for step in restamp.COMPARED},
            "files": {step: self.files(step) for step in restamp.COMPARED},
            "dependencies": self.recorded["decisions"]["dependencies"],
        }

    def files(self, step):
        """This code's files, but for those written into the base's tree."""
        package = self.tree / restamp.CODE_ROOT.name
        return {
            name: restamp.code_files(step, package)[name] if (package / name).is_file() else digest
            for name, digest in restamp.code_files(step).items()
        }


def edited_base(stored_args, name, old, new):
    """Writes into the base's tree this code's `name` with `old` replaced by `new`, as an
    edit since the base makes it."""
    text = (restamp.CODE_ROOT / name).read_text()
    assert text.count(old) == 1
    path = restamp.REPO_ROOT.parent / "base tree" / restamp.CODE_ROOT.name / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace(old, new))


def changed(monkeypatch, function, step, name):
    """Makes the rebuild's fingerprint `name` of `step` read as changed, as an edit of the
    step's code or of uv.lock makes it."""
    original = getattr(rebuild, function)

    def fingerprinted(*given):
        inputs = original(*given)
        if function != "sample_inputs" or given[0] == step:
            inputs = {**inputs, name: inputs[name] + "-changed"}
        return inputs

    monkeypatch.setattr(rebuild, function, fingerprinted)


def records(paths):
    return {step: (path / MARKER).read_bytes() for step, path in paths.items()}


def add_package(tree, name="doit", version="0.37.0"):
    with (tree / "uv.lock").open("a") as lock:
        lock.write(f'\n[[package]]\nname = "{name}"\nversion = "{version}"\n')


def test_a_lock_file_that_only_adds_a_package_renews_every_record(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    changed(monkeypatch, "decision_inputs", "decisions", "dependencies")
    lock = restamp.REPO_ROOT / "uv.lock"
    lock.write_text(
        lock.read_text().replace(
            '    { name = "polars" },', '    { name = "doit" },\n    { name = "polars" },'
        )
    )
    add_package(restamp.REPO_ROOT)
    assert plan.make_plan(args).decisions["decisions"].builds
    before = records(paths)
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "decision table: changed inputs (dependencies)" in out
    assert (
        "dependencies: uv.lock adds doit; every package of base-commit is locked as it was" in out
    )
    for title in ("policy table", "policy samples", "army table", "army samples"):
        assert f"{title}: changed inputs" in out
    assert out.count("renewed record, of the same files") == 4
    assert built == []
    after = records(paths)
    assert all(after[step] != before[step] for step in paths)
    made = plan.make_plan(args)
    assert not any(made.decisions[step].builds for step in paths)
    assert not (data_dir() / "scratch" / "workflow-restamp" / f"rebuild{args.suffix}").exists()


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            lambda tree: (tree / "uv.lock").write_text(LOCK.replace("1.0.0", "1.0.1")),
            "uv.lock: polars is locked otherwise, now as 1.0.1",
        ),
        (
            lambda tree: add_package(tree, "polars", "1.0.1"),
            "uv.lock: polars is locked otherwise, now as 1.0.0, 1.0.1",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text(
                LOCK.replace(
                    LOCK[LOCK.index("[[package]]") : LOCK.index('name = "reason8"')], ""
                ).replace("version = 1\n", "version = 1\n\n[[package]]\n", 1)
            ),
            "uv.lock: polars was removed",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text("version = 1\n"),
            "uv.lock: the project's own entry was removed",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text(
                LOCK.replace("version = 1\n", "version = 2\n", 1)
            ),
            "uv.lock: its version changed",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text(
                LOCK.replace('    { name = "polars" },\n', "")
            ),
            "uv.lock: the project, dependencies: {'name': 'polars'} was removed or changed",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text(
                LOCK.replace(
                    '{ name = "polars" },', '{ name = "polars", marker = "os_name == \'nt\'" },'
                )
            ),
            "uv.lock: the project, dependencies: {'name': 'polars'} was removed or changed",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text(
                LOCK.replace('specifier = ">=1"', 'specifier = ">=2"')
            ),
            "uv.lock: the project, metadata, requires-dist: {'name': 'polars', 'specifier': '>=1'} "
            "was removed or changed",
        ),
        (
            lambda tree: (tree / "uv.lock").write_text(
                LOCK.replace(
                    'version = "0.1.0"\nsource = { editable = "tools" }',
                    'version = "0.2.0"\nsource = { editable = "tools" }',
                )
            ),
            "uv.lock: tools is locked otherwise, now as 0.2.0",
        ),
    ],
    ids=[
        "a version",
        "a second version",
        "a removal",
        "the project's removal",
        "the lock's own field",
        "a dependency of the project",
        "a marker of the project's dependency",
        "a requirement of the project",
        "another editable package",
    ],
)
def test_a_lock_file_that_changes_a_package_is_refused(
    stored, monkeypatch, capsys, change, problem
):
    args, paths, _, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "dependencies")
    change(restamp.REPO_ROOT)
    before = records(paths)
    assert restamp.run(args) == 1
    assert f"refused: {problem}" in capsys.readouterr().out
    assert records(paths) == before


def test_a_code_change_is_compared_on_both_codes_builds(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "decision table: built on 1 games with the code of base-commit and with this code" in out
    assert "policy table: built on 1 games with the code of base-commit and with this code" in out
    assert "code: files that differ from base-commit: none" in out
    assert "1 on Map; 1 game versions" in out
    assert "train.parquet" in out and "3 rows equal, row by row" in out
    assert "manifest.json" in out and "equal but for built_at, code, build_seconds, bytes" in out
    assert "README.md" in out and "not compared: it repeats the manifest in words" in out
    assert built == [
        ("base", "decisions"),
        ("new", "decisions"),
        ("base", "policy"),
        ("new", "policy"),
    ]
    assert not any(plan.make_plan(args).decisions[step].builds for step in paths)


def test_a_second_restamp_has_nothing_to_renew(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 0
    before = records(paths)
    assert restamp.run(args) == 0
    assert records(paths) == before
    assert capsys.readouterr().out.count("its record matches, nothing to renew") == 5


def test_a_decision_code_change_that_changes_only_policy_rows_is_refused(
    stored, monkeypatch, capsys
):
    args, paths, changes, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    changes["new"]["policy"] = 1.0
    before = records(paths)
    for _ in range(2):
        assert restamp.run(args) == 1
        out = capsys.readouterr().out
        assert "decision table: changed inputs (code)" in out
        assert "refused: train.parquet: match 7, row 0, column value: base 7.0, new 8.0" in out
        assert records(paths) == before


@pytest.mark.parametrize(
    "first",
    [("decision_inputs", "decisions", "code"), ("decision_inputs", "decisions", "dependencies")],
    ids=["decision code", "an added package"],
)
def test_the_base_is_checked_against_the_records_before_restamp_renewed_them(
    stored, monkeypatch, capsys, first
):
    args, paths, _, _ = stored
    changed(monkeypatch, *first)
    add_package(restamp.REPO_ROOT)
    changed(monkeypatch, "policy_inputs", "policy", "code")
    assert restamp.run(args) == 0, capsys.readouterr().out
    assert not any(plan.make_plan(args).decisions[step].builds for step in paths)


def test_what_the_rebuild_checks_besides_the_records_is_checked(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    refused = plan.Decision(plan.Action.REFUSE, "the unit classes were made from other games")
    monkeypatch.setattr(plan, "_classes_problem", lambda outputs: refused)
    before = records(paths)
    assert restamp.run(args) == 1
    assert "refused: army table: the unit classes were made from other games" in (
        capsys.readouterr().out
    )
    after = records(paths)
    assert after["army"] == before["army"] and after["army samples"] == before["army samples"]


def test_the_files_found_equal_are_printed_before_a_difference(stored, monkeypatch, capsys):
    args, _, changes, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    changes["new"]["decisions"] = 0.5
    assert restamp.run(args) == 1
    out = capsys.readouterr().out
    assert out.index("games.parquet") < out.index("refused: train.parquet")


def test_a_build_inherits_the_runs_lock(monkeypatch, tmp_path):
    given = {}

    def ran(command, **options):
        given.update(options)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr(restamp.subprocess, "run", ran)
    restamp.run_in(tmp_path, {"fingerprints": []})
    assert given["close_fds"] is False


def test_a_code_change_that_changes_a_row_is_refused(stored, monkeypatch, capsys):
    args, paths, changes, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    changes["new"]["decisions"] = 0.5
    before = records(paths)
    assert restamp.run(args) == 1
    assert (
        "refused: train.parquet: match 7, row 0, column value: base 7.0, new 7.5"
        in capsys.readouterr().out
    )
    assert records(paths) == before


def test_the_policy_table_is_built_on_decisions_of_the_same_code(stored, monkeypatch, capsys):
    args, paths, changes, built = stored
    changed(monkeypatch, "policy_inputs", "policy", "code")
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "decision table: its record matches" in out
    assert built == [
        ("base", "decisions"),
        ("base", "policy"),
        ("new", "decisions"),
        ("new", "policy"),
    ]
    changes["new"]["policy"] = 1.0
    changed(monkeypatch, "policy_inputs", "policy", "code")
    assert restamp.run(args) == 1
    assert "column value: base 7.0, new 8.0" in capsys.readouterr().out


def test_a_base_that_did_not_build_the_tables_is_refused(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    monkeypatch.setattr(FakeBase, "fingerprints", lambda self: {"code": {"decisions": "other"}})
    assert restamp.run(args) == 1
    assert "the code of base-commit is not the code that built it" in capsys.readouterr().out
    assert built == []


def test_a_base_whose_decision_code_differs_is_refused_for_the_policy_table(
    stored, monkeypatch, capsys
):
    args, paths, _, built = stored
    changed(monkeypatch, "policy_inputs", "policy", "code")
    recorded = FakeBase.fingerprints

    def other_decisions(self):
        fingerprints = recorded(self)
        return {**fingerprints, "code": {**fingerprints["code"], "decisions": "other"}}

    monkeypatch.setattr(FakeBase, "fingerprints", other_decisions)
    assert restamp.run(args) == 1
    assert "refused: decision table: the code of base-commit is not the code that built it" in (
        capsys.readouterr().out
    )
    assert built == []


def test_a_base_with_another_lock_file_is_refused(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "dependencies")
    add_package(restamp.REPO_ROOT)
    other = {"code": {}, "dependencies": "another lock file"}
    monkeypatch.setattr(FakeBase, "fingerprints", lambda self: other)
    assert restamp.run(args) == 1
    assert "uv.lock of base-commit is not the one the tables were built with" in (
        capsys.readouterr().out
    )


def test_the_base_is_the_commit_the_decision_tables_manifest_names(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    args.base = None
    named = json.loads((paths["decisions"] / "manifest.json").read_text())["code"]["commit"]
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 0
    assert f"with the code of {named} and with this code" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("manifest", "commit"),
    [
        ({"code": {"commit": "abc", "dirty": False}}, "abc"),
        ({"code": {"commit": "abc", "dirty": True}}, None),
        ({"code": {"commit": "abc"}}, None),
        ({}, None),
        (None, None),
    ],
    ids=["clean", "dirty", "unknown", "no code", "no manifest"],
)
def test_only_a_clean_commit_of_the_manifest_is_a_base(tmp_path, manifest, commit):
    if manifest is not None:
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert restamp._built_from(tmp_path) == commit


def test_without_a_base_a_code_change_is_refused(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    args.base = None
    monkeypatch.setattr(restamp, "_built_from", lambda decisions: None)
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 1
    assert "give --base" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("function", "step", "name", "reason"),
    [
        ("decision_inputs", "decisions", "state", "decision table: changed inputs (state)"),
        ("decision_inputs", "decisions", "sample", "decision table: changed inputs (sample)"),
        (
            "sample_inputs",
            "policy samples",
            "code",
            "policy samples: its code changed, and it cannot be built on a few games yet",
        ),
    ],
    ids=["state", "sample", "samples' code"],
)
def test_what_it_cannot_renew_is_refused(stored, monkeypatch, capsys, function, step, name, reason):
    args, paths, _, _ = stored
    changed(monkeypatch, function, step, name)
    before = records(paths)
    assert restamp.run(args) == 1
    assert f"refused: {reason}" in capsys.readouterr().out
    assert records(paths) == before


def test_an_earlier_record_a_rebuild_rewrote_is_not_renewed_after_it(stored, capsys):
    args, paths, _, _ = stored
    marker = paths["decisions"] / MARKER
    marker.write_text(marker.read_text().replace('"files"', '"files" ', 1))
    assert restamp.run(args) == 1
    assert "refused: policy table: changed inputs (decisions)" in capsys.readouterr().out


def test_changed_files_are_refused(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    (paths["decisions"] / "train.parquet").write_bytes(b"other")
    assert restamp.run(args) == 1
    assert "its files changed since its record was written" in capsys.readouterr().out


def test_it_refuses_while_a_run_holds_the_lock(stored, capsys):
    args, _, _, _ = stored
    (data_dir() / building.DOIT_AREA).mkdir(parents=True, exist_ok=True)
    with building.only_run(data_dir() / building.DOIT_AREA / "lock") as held:
        assert held
        assert restamp.run(args) == 1
    assert "still runs" in capsys.readouterr().out


@pytest.mark.parametrize("suffix", ["-v6/../other", "..", "-v 6"])
def test_a_suffix_that_is_no_name_is_refused(stored, capsys, suffix):
    args, _, _, _ = stored
    args.suffix = suffix
    assert restamp.run(args) == 1
    assert "may hold letters" in capsys.readouterr().out


def test_the_base_commit_gives_the_fingerprints_of_its_own_code(tmp_path):
    base = restamp.Base("HEAD", tmp_path / "base")
    fingerprints = base.fingerprints()
    assert sorted(fingerprints["code"]) == sorted(restamp.COMPARED)
    with (base.tree / "reason8" / "context" / "table.py").open("a") as code:
        code.write("# an edit of the base's decision table code\n")
    edited = json.loads(restamp.run_in(base.tree, {"fingerprints": list(restamp.COMPARED)}))
    assert edited["code"]["decisions"] != fingerprints["code"]["decisions"]
    table = "context/table.py"
    assert edited["files"]["decisions"][table] != fingerprints["files"]["decisions"][table]
    assert fingerprints["files"]["policy"] == edited["files"]["policy"]
    assert fingerprints["files"]["decisions"] == {
        **restamp.code_files("decisions", base.tree / "reason8"),
        table: fingerprints["files"]["decisions"][table],
    }
    assert edited["dependencies"] == fingerprints["dependencies"]


def test_an_unknown_base_is_refused(tmp_path):
    with pytest.raises(restamp.Refused, match="--base no-such-commit"):
        restamp.Base("no-such-commit", tmp_path / "base").fingerprints()


@pytest.mark.parametrize("games", ["0", "-3"])
def test_at_least_one_game_is_compared(games, capsys):
    with pytest.raises(SystemExit):
        cli.make_parser().parse_args(["workflow", "restamp", "--games", games])
    assert "--games" in capsys.readouterr().err


def games_of(counts):
    """Games on maps named by `counts`, each a number of game versions of a number of
    games."""
    rows = []
    for map_name, versions in counts.items():
        for version, games in enumerate(versions):
            rows.extend((map_name, f"v{version:03d}") for _ in range(games))
    return pl.DataFrame(
        {
            "match_id": range(1, len(rows) + 1),
            "map": [map_name for map_name, _ in rows],
            "game": [game for _, game in rows],
        }
    )


def test_the_games_are_spread_over_maps_and_versions():
    games = games_of({"B": [10] * 30, "A": [40, 40], "C": [2, 2, 2]})
    chosen = restamp.choose_games(games, 20)
    assert chosen.group_by("map").len().sort("map").rows() == [("A", 7), ("B", 7), ("C", 6)]
    of_b = chosen.filter(pl.col("map") == "B")["game"]
    # seven of thirty versions, from the oldest third to the newest
    assert of_b.n_unique() == 7 and of_b.min() < "v005" and of_b.max() > "v025"
    assert chosen.equals(restamp.choose_games(games.reverse(), 20))
    assert chosen["match_id"].is_sorted()


def test_a_map_with_fewer_games_than_its_share_leaves_it_to_the_others():
    chosen = restamp.choose_games(games_of({"A": [100], "B": [3]}), 20)
    assert chosen.group_by("map").len().sort("map").rows() == [("A", 17), ("B", 3)]
    assert restamp.choose_games(games_of({"A": [4], "B": [3]}), 20).height == 7


def write_build(directory, files):
    directory.mkdir(parents=True)
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        match content:
            case pl.DataFrame():
                content.write_parquet(path)
            case dict():
                path.write_text(json.dumps(content))
            case _:
                path.write_text(content)


ROWS = pl.DataFrame({"match_id": [1, 1, 2], "value": [1.0, 2.0, None], "kinds": [["a"], [], None]})


def test_equal_builds_are_compared_every_file(tmp_path):
    files = {
        "train.parquet": ROWS,
        "types/units.parquet": pl.DataFrame({"unit_def": ["x", "y"]}),
        "manifest.json": {
            "built_at": "then",
            "games": 2,
            "source": {"built_at": "earlier", "code": {"commit": "a"}},
            "build_seconds": 30,
            "bytes": {"train.parquet": 100},
        },
        "README.md": "built then",
        "splits/train.txt": "1\n2\n",
    }
    write_build(tmp_path / "base", files)
    later = {
        **files,
        "manifest.json": {
            "built_at": "now",
            "games": 2,
            "source": {"built_at": "x", "code": {"commit": "b"}},
            "build_seconds": 20,
            "bytes": {"train.parquet": 90},
        },
        "README.md": "built now",
    }
    write_build(tmp_path / "new", later)
    assert list(restamp.compare_builds(tmp_path / "base", tmp_path / "new")) == [
        restamp.Compared("README.md", 0, "not compared: it repeats the manifest in words"),
        restamp.Compared("manifest.json", 0, "equal but for built_at, code, build_seconds, bytes"),
        restamp.Compared("splits/train.txt", 0, "equal, byte for byte"),
        restamp.Compared("train.parquet", 3, "equal, row by row"),
        restamp.Compared("types/units.parquet", 2, "equal, row by row"),
    ]


@pytest.mark.parametrize(
    ("new", "problem"),
    [
        (
            {"train.parquet": ROWS[[1, 0, 2]]},
            "train.parquet: match 1, row 0, column value: base 1.0, new 2.0",
        ),
        ({"train.parquet": ROWS.head(2)}, "train.parquet: 3 rows in the base build, 2 in the new"),
        (
            {"train.parquet": ROWS.with_columns(value=pl.Series([1.0, 2.0, 0.0]))},
            "train.parquet: match 2, row 2, column value: base None, new 0.0",
        ),
        (
            {"train.parquet": ROWS.with_columns(kinds=pl.Series([["a"], ["b"], None]))},
            "train.parquet: match 1, row 1, column kinds",
        ),
        (
            {"train.parquet": ROWS.cast({"value": pl.Float32})},
            "train.parquet: other columns or types",
        ),
        (
            {"train.parquet": ROWS, "extra.parquet": ROWS},
            "extra.parquet: only the new build has it",
        ),
        ({}, "train.parquet: only the base build has it"),
        ({"train.parquet": ROWS, "manifest.json": {"games": 3}}, "manifest.json: differs"),
        ({"train.parquet": ROWS, "splits/train.txt": "2\n"}, "splits/train.txt: differs"),
        ({"train.parquet": ROWS, "roles.json": {"code": 2}}, "roles.json: differs"),
    ],
    ids=[
        "order",
        "a row less",
        "a null",
        "a list",
        "a type",
        "a file more",
        "a file less",
        "manifest",
        "a list of games",
        "a JSON file other than the manifest",
    ],
)
def test_a_difference_names_the_first(tmp_path, new, problem):
    base = {"train.parquet": ROWS}
    if "manifest.json" in new:
        base["manifest.json"] = {"games": 2}
    if "splits/train.txt" in new:
        base["splits/train.txt"] = "1\n2\n"
    if "roles.json" in new:
        base["roles.json"] = {"code": 1}
    write_build(tmp_path / "base", base)
    write_build(tmp_path / "new", new)
    with pytest.raises(restamp.Refused, match="^" + re.escape(problem)):
        list(restamp.compare_builds(tmp_path / "base", tmp_path / "new"))


def test_games_the_decision_table_left_out_are_built_too(tmp_path):
    held = games_of({"A": [60], "B": [60]})
    statuses = ["ok"] * 120
    statuses[3:30] = ["short state"] * 27
    statuses[40] = "no state"
    held.with_columns(status=pl.Series(statuses)).write_parquet(tmp_path / "games.parquet")
    args = argparse.Namespace(games=20)
    builds = restamp.Builds(args, {"decisions": tmp_path}, pl.DataFrame(), tmp_path, None, {})
    chosen = builds.games().join(pl.read_parquet(tmp_path / "games.parquet"), on="match_id")
    assert chosen.group_by("status").len().sort("status").rows() == [
        ("no state", 1),
        ("ok", 20),
        ("short state", 2),
    ]
    assert chosen["match_id"].is_sorted()


def test_a_decision_table_without_a_game_to_build_is_refused(tmp_path):
    games = games_of({"A": [2]}).with_columns(status=pl.lit("failed"))
    games.write_parquet(tmp_path / "games.parquet")
    args = argparse.Namespace(games=20)
    builds = restamp.Builds(args, {"decisions": tmp_path}, pl.DataFrame(), tmp_path, None, {})
    with pytest.raises(restamp.Refused, match="no game of it can be built"):
        builds.games()


@pytest.mark.parametrize(
    ("name", "old", "new", "problem"),
    [
        (
            "context/rebuild.py",
            "keep_roles=inputs_and_answers.load(args.inputs).roles",
            "keep_roles=()",
            "decision table: context/rebuild.py changed: restamp builds the steps as the "
            "rebuild of base-commit does",
        ),
        (
            "game/package.py",
            "def read_package(",
            "def read_package_before(",
            "decision table: read_package of game/package.py changed, and the ",
        ),
    ],
    ids=["the rebuild", "a definition a later step calls"],
)
def test_an_edit_the_builds_cannot_show_is_refused(
    stored, monkeypatch, capsys, name, old, new, problem
):
    args, paths, _, built = stored
    edited_base(args, name, old, new)
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    before = records(paths)
    assert restamp.run(args) == 1
    out = capsys.readouterr().out
    assert f"code: files that differ from base-commit: {name}" in out
    assert f"refused: {problem}" in out
    assert records(paths) == before and built == []


def test_an_edit_of_the_policy_tables_code_the_samples_call_is_refused(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    edited_base(args, "context/entities.py", "def build_rows(", "def build_rows_before(")
    changed(monkeypatch, "policy_inputs", "policy", "code")
    assert restamp.run(args) == 1
    assert (
        "refused: policy table: build_rows of context/entities.py changed, and the policy "
        "samples' builder calls it too"
    ) in capsys.readouterr().out
    assert built == []


@pytest.mark.parametrize(
    ("old", "new", "shown"),
    [
        ("def game_states(", "def game_states_before(", "game_states (context/table.py)"),
        ('"""Build the decision table:', '"""Build, as edited, the decision table:', "none"),
    ],
    ids=["a definition only the decision table calls", "a docstring"],
)
def test_an_edit_only_the_compared_builds_call_is_compared(
    stored, monkeypatch, capsys, old, new, shown
):
    args, paths, _, built = stored
    edited_base(args, "context/table.py", old, new)
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "code: files that differ from base-commit: context/table.py" in out
    assert f"none of them called by a later step's builder: {shown}" in out
    assert len(built) == 4


def test_what_an_earlier_restamp_left_is_not_built_on(stored, monkeypatch, capsys):
    args, _, _, _ = stored
    scratch = data_dir() / "scratch" / "workflow-restamp" / f"rebuild{args.suffix}"
    scratch.mkdir(parents=True)
    (scratch / "sample.parquet").write_text("of an earlier run")
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 0, capsys.readouterr().out
    assert not scratch.exists()


def test_a_sample_that_cannot_be_read_is_refused(stored, tmp_path, capsys):
    args, _, _, _ = stored
    args.sample = tmp_path / "no sample.parquet"
    assert restamp.run(args) == 1
    assert "refused: the sample of games cannot be read" in capsys.readouterr().out


def test_an_input_that_cannot_be_read_is_refused(stored, monkeypatch, capsys):
    args, paths, _, _ = stored

    def missing(*given):
        raise FileNotFoundError("the game packages' pool")

    monkeypatch.setattr(rebuild, "decision_inputs", missing)
    before = records(paths)
    assert restamp.run(args) == 1
    assert "refused: decision table: an input cannot be read: the game packages' pool" in (
        capsys.readouterr().out
    )
    assert records(paths) == before


def test_a_decision_code_change_checks_the_policy_tables_base_and_edits_too(
    stored, monkeypatch, capsys
):
    args, paths, _, built = stored
    edited_base(args, "context/entities.py", "def build_rows(", "def build_rows_before(")
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    changed(monkeypatch, "policy_inputs", "policy", "code")
    assert restamp.run(args) == 1
    assert "refused: policy table: build_rows of context/entities.py changed" in (
        capsys.readouterr().out
    )
    assert built == []


def test_a_decision_code_change_refuses_a_base_of_other_policy_code(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    recorded = FakeBase.fingerprints

    def other_policy(self):
        fingerprints = recorded(self)
        return {**fingerprints, "code": {**fingerprints["code"], "policy": "other"}}

    monkeypatch.setattr(FakeBase, "fingerprints", other_policy)
    before = records(paths)
    assert restamp.run(args) == 1
    assert "refused: policy table: the code of base-commit is not the code that built it" in (
        capsys.readouterr().out
    )
    assert built == [] and records(paths) == before


def test_a_check_besides_the_records_that_cannot_read_is_refused(stored, monkeypatch, capsys):
    args, paths, _, _ = stored

    def unreadable(step, outputs):
        raise FileNotFoundError("the clean players")

    monkeypatch.setattr(plan, "reuse_problem", unreadable)
    assert restamp.run(args) == 1
    assert "refused: decision table: an input cannot be read: the clean players" in (
        capsys.readouterr().out
    )


def test_unreadable_games_of_the_decision_table_are_refused(tmp_path):
    (tmp_path / "games.parquet").write_text("not parquet")
    builds = restamp.Builds(
        argparse.Namespace(games=20), {"decisions": tmp_path}, pl.DataFrame(), tmp_path, None, {}
    )
    with pytest.raises(restamp.Refused, match="the decision table's games cannot be read"):
        builds.games()


def test_decision_games_without_a_column_it_chooses_by_are_refused(tmp_path):
    games_of({"A": [2]}).drop("game").write_parquet(tmp_path / "games.parquet")
    builds = restamp.Builds(
        argparse.Namespace(games=20), {"decisions": tmp_path}, pl.DataFrame(), tmp_path, None, {}
    )
    with pytest.raises(restamp.Refused, match="it has no column game"):
        builds.games()


def test_a_definition_only_the_bases_later_builder_called_is_refused(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    edited_base(args, "context/table.py", "def game_states(", "def game_states_before(")
    samples = restamp.REPO_ROOT.parent / "base tree" / "reason8" / "policy" / "samples.py"
    samples.parent.mkdir(parents=True, exist_ok=True)
    samples.write_text(
        "from reason8.context import table\n\n\n"
        "def prepare():\n    return table.game_states_before()\n\n\n"
        "def check_player_selection():\n    pass\n"
    )
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    assert restamp.run(args) == 1
    assert (
        "refused: decision table: game_states_before of context/table.py changed, and the "
        "policy samples' builder calls it too"
    ) in capsys.readouterr().out
    assert built == []


def test_the_samples_description_goes_with_the_games_built(tmp_path):
    decisions = tmp_path / "decisions"
    decisions.mkdir()
    games = games_of({"A": [3]})
    games.write_parquet(decisions / "games.parquet")
    sample = tmp_path / "sample.parquet"
    games.write_parquet(sample)
    restamp.description_path(sample).write_text('{"drawn": "by a stated rule"}')
    args = argparse.Namespace(games=2, sample=sample)
    scratch = tmp_path / "scratch"
    built = restamp.Builds(args, {"decisions": decisions}, games, scratch, None, {})._sample()
    assert pl.read_parquet(built).height == 2
    assert restamp.description_path(built).read_text() == '{"drawn": "by a stated rule"}'


@pytest.mark.parametrize("column", ["map", "match_id"])
def test_decision_games_without_a_map_or_match_are_refused(tmp_path, column):
    games = games_of({"A": [2]}).with_columns(pl.Series(column, [None, None]).cast(pl.String))
    games.with_columns(pl.col("match_id").cast(pl.Int64, strict=False)).write_parquet(
        tmp_path / "games.parquet"
    )
    builds = restamp.Builds(
        argparse.Namespace(games=20), {"decisions": tmp_path}, pl.DataFrame(), tmp_path, None, {}
    )
    with pytest.raises(restamp.Refused, match=f"a game has no {column}"):
        builds.games()


def test_code_edited_while_restamp_compared_it_is_refused(stored, monkeypatch, capsys):
    args, paths, _, _ = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    changed(monkeypatch, "policy_inputs", "policy", "code")
    hashes, compare = restamp.code_files, restamp.compare_builds
    compared = []

    def compared_and_edited(base, new):
        yield from compare(base, new)
        compared.append(new)

    def edited_later(step, root=None):
        files = hashes(step, root)
        if step == "policy" and root is None and len(compared) == 2:
            files = {**files, "context/entities.py": "edited since"}
        return files

    monkeypatch.setattr(restamp, "compare_builds", compared_and_edited)
    monkeypatch.setattr(restamp, "code_files", edited_later)
    before = records(paths)
    assert restamp.run(args) == 1
    assert "refused: policy table: its code changed while restamp compared it" in (
        capsys.readouterr().out
    )
    assert records(paths)["policy"] == before["policy"]


def test_a_record_without_a_code_fingerprint_is_refused(stored, monkeypatch, capsys):
    args, paths, _, built = stored
    changed(monkeypatch, "decision_inputs", "decisions", "code")
    recorded = restamp._completed_record

    def without_code(output):
        record = recorded(output)
        return {**record, "inputs": {k: v for k, v in record["inputs"].items() if k != "code"}}

    monkeypatch.setattr(restamp, "_completed_record", without_code)
    assert restamp.run(args) == 1
    assert "the code of base-commit is not the code that built it" in capsys.readouterr().out
    assert built == []
