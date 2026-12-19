"""Whether the code of a table still makes the rows the table holds, told from a few games.

When nothing but the code of the decision table or the policy table changed since its
record, the plan does not build it again at once: it asks for a comparison
(`Action.COMPARE`). ``reason8 workflow compare``, which the run starts, builds the
comparison games (`choose`) with the code as it is now, each table into a folder of its
own, and compares every table whose code changed with what the stored one holds of those
games. It writes a verdict per table (`verdict_path`). With a verdict of equal rows the plan
renews the record (`reason8.workflow.renewals`), and the steps after it with it; with any
difference it builds the table again, apart from the old one.

The accepted risk: a change of the code that alters only the rows of games outside the
comparison games goes unseen, and the stored output keeps the old rows of those games.

The samples and the army table are not compared: the samples number units and categories
over all the games of a build, and the army table classes units by the builders of all the
games of its policy table, so a build of a few games comes out otherwise than the stored
one where nothing changed. A change of their code rebuilds them.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import polars.testing

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, fingerprint, read_record
from reason8.context.sample import description_path
from reason8.context.views_sql import connect, table_of
from reason8.openings import clean
from reason8.paths import data_dir
from reason8.workflow.steps import NotCompared, NotTheSame

#: How many games are built and compared, spread over the maps as evenly as they go.
GAMES = 20
#: The processes a comparison builds with: the comparison games leave out the heaviest, so
#: each takes a step's usual peak (`reason8.context.rebuild.PEAK_GB`).
WORKERS = 2
#: The threads and memory the comparison asks of the job queue: its two processes, at most
#: the policy table's 4.5 GB each, and its own process.
JOB_THREADS = 4
JOB_MEMORY_GB = 2 * 4.5 + 6.0
#: The code that decides a verdict besides the steps': a verdict of other code is not used.
COMPARISON_CODE = (Path(__file__), Path(__file__).with_name("comparison_games.sql"))
#: Where the verdicts are kept, in the data directory.
VERDICTS = Path("cache") / "workflow-compare"
#: Where a comparison builds its games, in the data directory; built anew every time.
BUILDS = Path("scratch") / "workflow-compare"
#: The query that chooses the comparison games (`choose`).
GAMES_SQL = Path(__file__).with_name("comparison_games.sql")


@dataclass(frozen=True)
class Rule:
    """How a file of a step's output is compared: `kind` says what of the stored file
    belongs to the comparison games, `key` by which column."""

    kind: str
    key: str | None = None
    #: a column that numbers the rows over all the games of a build, left out
    numbering: str | None = None
    #: the stored files, and their column, that name the `key`s the comparison games need
    source: tuple[str, str] | None = None
    #: whether the order of a game's rows is part of what is compared
    ordered: bool = True


#: The rows of the comparison games, in the order the stored file holds them within a game.
BY_GAME = Rule("game", "match_id")
#: The rows of the comparison games as a set: the builder gives them no order within a game.
BY_GAME_UNORDERED = Rule("game", "match_id", ordered=False)
#: The file is the same in both, its bytes.
WHOLE = Rule("whole")
#: Not compared: when and by which commit the output was built, or its record.
SKIP = Rule("skip")
#: One match id a line.
LINES = Rule("lines")


def by_value(key: str, source: tuple[str, str], numbering: str | None = None) -> Rule:
    """The stored rows of the `key`s the comparison games need, by `source`, or that the
    build holds, as a set: what the games need of a vocabulary, such as the units of a game
    version. A key the games need that the build lost is a difference."""
    return Rule("value", key, numbering, source)


_KEPT = (("manifest.json", SKIP), (MARKER, SKIP), ("README.md", SKIP))
#: The steps compared and the rules of their files, by the first pattern that matches a
#: file's path in the output; a file no rule names counts as a difference.
RULES: dict[str, tuple[tuple[str, Rule], ...]] = {
    "decisions": (
        *_KEPT,
        ("builder_types.parquet", by_value("game", ("games.parquet", "game"))),
        ("splits/*.txt", LINES),
        ("*.parquet", BY_GAME),
    ),
    "policy": (
        *_KEPT,
        ("builder_types.parquet", by_value("game", ("games.parquet", "game"))),
        ("metal_spots.parquet", by_value("map", ("games.parquet", "map"))),
        (
            "unit_types.parquet",
            by_value("unit_def", ("timelines/units/*.parquet", "unit_def"), numbering="type"),
        ),
        ("*.parquet", BY_GAME),
        ("timelines/*/*.parquet", BY_GAME_UNORDERED),
    ),
}
#: What a step needs built before it, of the steps compared.
NEEDS = {
    "decisions": ("decisions",),
    "policy": ("decisions", "policy"),
}


def same_rows(step: str, output: Path) -> Callable[[str | None, str], str]:
    """For `Step.still_the_same` of the code of `step`, whose stored output is `output`:
    why a changed code counts as the same, from the verdict of a comparison with it."""

    def judged(_recorded: str | None, current: str) -> str:
        verdict = _verdict(step, output, current)
        if verdict is None:
            raise NotCompared(
                f"the run builds {GAMES} games with the new code and compares them with "
                f"{output.name}; it renews the record when they match"
            )
        games = len(verdict["games"])
        if not verdict["equal"]:
            first = verdict["differences"][0]
            raise NotTheSame(f"{games} games built with it differ from {output.name}: {first}")
        return f"{games} games built with it hold the rows {output.name} holds of them"

    return judged


def verdict_path(output: Path) -> Path:
    return data_dir() / VERDICTS / f"{output.name}.json"


def comparison_fingerprint() -> str:
    """The comparison's own code, by content and its place in the package: a job runs the
    code in a tree unpacked elsewhere, and its verdict counts where the plan runs."""
    return fingerprint(COMPARISON_CODE, contents=True, base=Path(__file__).parents[1])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    rebuild.add_build_options(parser)


def run(args: argparse.Namespace) -> int:
    """Builds the comparison games through the last step whose code changed and writes a
    verdict for each of those steps."""
    started = time.monotonic()

    def log(message: str) -> None:
        print(f"[{time.monotonic() - started:7.0f} s] {message}", file=sys.stderr, flush=True)

    stored = rebuild.names(args.suffix)
    compared = to_compare(stored)
    if not compared:
        log("no step's code changed since its record: nothing to compare")
        return 0
    sample = pl.read_parquet(args.sample)
    if problem := _other_games(args, sample, stored["decisions"]):
        log(problem)
        return 1
    try:
        chosen = choose(stored["decisions"], sample)
    except ValueError as error:
        log(str(error))
        return 1
    games = sample.filter(pl.col("match_id").is_in(chosen))
    replays = games["replay_file_name"].str.strip_suffix(".sdfz")
    found = set(decision_table.game_states(args.state_dir, replays)["replay"])
    if missing := sorted(set(replays) - found):
        log(f"the state of comparison games is missing in {args.state_dir}: {missing}")
        return 1
    root = data_dir() / BUILDS / f"suffix{args.suffix}"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    games.write_parquet(root / "sample.parquet")
    if description_path(args.sample).is_file():
        shutil.copyfile(description_path(args.sample), description_path(root / "sample.parquet"))
    built = {name: root / path.name for name, path in stored.items()}
    log(f"comparing {', '.join(compared)} on {games.height} games in {root}")
    # taken before the build, so that an edit while it runs cannot vouch for rows it missed
    codes = {name: rebuild.code_fingerprint(name) for name in NEEDS[compared[-1]]}
    comparison_code = comparison_fingerprint()
    build(args, root / "sample.parquet", built, stored, compared, log)
    if codes != {name: rebuild.code_fingerprint(name) for name in codes}:
        log("the code changed while the comparison games were built: run it again")
        return 1
    for name in compared:
        differences = compare(name, built[name], stored[name], games["match_id"].to_list())
        verdict = {
            "step": name,
            "record": fingerprint([stored[name] / MARKER], contents=True),
            "code": codes,
            "comparison": comparison_code,
            "games": games["match_id"].to_list(),
            "equal": not differences,
            "differences": differences,
        }
        path = verdict_path(stored[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".writing")
        temporary.write_text(json.dumps(verdict, indent=2) + "\n")
        temporary.replace(path)
        log(f"{name}: {'equal' if not differences else differences[0]}")
    return 0


def to_compare(stored: dict[str, Path]) -> list[str]:
    """The steps compared, in the rebuild's order, with a complete record made by other
    code."""
    found = []
    for name in RULES:
        try:
            record = read_record(stored[name] / MARKER)
        except ValueError:
            continue
        inputs = record.get("inputs")
        if "files" in record and isinstance(inputs, dict):
            if inputs.get("code") != rebuild.code_fingerprint(name):
                found.append(name)
    return found


def _other_games(args: argparse.Namespace, sample: pl.DataFrame, decisions: Path) -> str | None:
    """Why the comparison games of `args` would not be those of the stored tables: another
    sample, or other state of its games. Only the code may differ, or a verdict would vouch
    for a build of other games."""
    record = read_record(decisions / MARKER).get("inputs", {})
    current = rebuild.decision_inputs(args, sample)
    changed = [name for name in ("sample", "state") if record.get(name) != current[name]]
    if not changed:
        return None
    return f"{decisions.name} was built from another {' and '.join(changed)}: nothing to compare"


def choose(decisions: Path, sample: pl.DataFrame) -> list[int]:
    """The comparison games among `sample`'s, by the rows the decision table `decisions`
    holds of them (``comparison_games.sql``): a fixed choice while the table stays. Raises
    ValueError when a map has too few games in the middle of its rows."""
    maps = sorted(set(sample["map"]))
    per_map = pl.DataFrame(
        {
            "map": maps,
            "games": [
                GAMES // len(maps) + (1 if index < GAMES % len(maps) else 0)
                for index in range(len(maps))
            ],
        }
    )
    connection = connect(threads=4, memory_limit="4GB")
    try:
        tables = [str(decisions / f"{split}.parquet") for split in ("train", "validation", "test")]
        connection.execute("set variable tables = ?", [tables])
        clean_games = clean.dataset_dir() / clean.GAMES_FILE
        connection.execute("set variable clean_games = ?", [str(clean_games)])
        table_of(connection, "sample", sample.select("match_id", "map"))
        table_of(connection, "per_map", per_map)
        chosen = connection.sql(GAMES_SQL.read_text()).pl()["match_id"].to_list()
    finally:
        connection.close()
    if len(chosen) < GAMES:
        raise ValueError(
            f"{len(chosen)} of the {GAMES} comparison games found among the sample's: "
            "too few clean games in the middle of a map's rows"
        )
    return chosen


def build(
    args: argparse.Namespace,
    sample_path: Path,
    built: dict[str, Path],
    stored: dict[str, Path],
    compared: list[str],
    log,
) -> None:
    """Builds the steps the last of `compared` needs into `built`, as the rebuild would with
    the games of `sample_path`, the decision table with the columns of the stored one."""
    options = argparse.Namespace(
        **{**vars(args), "sample": sample_path, "replace": False},
    )
    options.workers = min(args.workers, WORKERS)
    sample = pl.read_parquet(sample_path)
    needed = NEEDS[compared[-1]]
    # the roles, and so the columns, come from all the training games of the stored table
    manifest = json.loads((stored["decisions"] / "manifest.json").read_text())
    roles = manifest["unit_roles"]["roles"]
    rebuild.build_decisions(options, built, sample, log, roles=roles)
    if "policy" in needed:
        rebuild.build_policy_table(options, built, sample, log)


def compare(step: str, built: Path, stored: Path, games: list[int]) -> list[str]:
    """What differs between `built`, the comparison games' build of `step`, and the stored
    output `stored` of them: a line per file, none when they hold the same."""
    files = sorted(
        {
            path.relative_to(folder).as_posix()
            for folder in (built, stored)
            for path in folder.rglob("*")
            if path.is_file()
        }
    )
    differences = []
    for name in files:
        rule = _rule(step, name)
        if rule is None:
            differences.append(f"{name}: no rule compares it")
            continue
        match rule.kind:
            case "skip":
                continue
            case "whole" | "lines" | "game" | "value":
                if not (built / name).is_file() or not (stored / name).is_file():
                    where = "the build" if (built / name).is_file() else "the stored output"
                    differences.append(f"{name}: only in {where}")
                    continue
                if problem := _compare_file(rule, built, stored, name, games):
                    differences.append(f"{name}: {problem}")
            case _:
                raise ValueError(f"{step}: no comparison of kind {rule.kind}")
    return differences


def _rule(step: str, name: str) -> Rule | None:
    for pattern, rule in RULES[step]:
        if fnmatch.fnmatchcase(name, pattern) and name.count("/") == pattern.count("/"):
            return rule
    return None


def _compare_file(
    rule: Rule, built_root: Path, stored_root: Path, name: str, games: list[int]
) -> str | None:
    built, stored = built_root / name, stored_root / name
    match rule.kind:
        case "whole":
            return None if built.read_bytes() == stored.read_bytes() else "differs"
        case "lines":
            wanted = {str(game) for game in games}
            stored_lines = sorted(set(stored.read_text().split()) & wanted)
            built_lines = sorted(built.read_text().split())
            return None if stored_lines == built_lines else "lists other games"
        case "game":
            new = pl.read_parquet(built).sort(rule.key, maintain_order=True)
            old = (
                pl.scan_parquet(stored)
                .filter(pl.col(rule.key).is_in(games))
                .collect()
                .sort(rule.key, maintain_order=True)
            )
            if not rule.ordered:
                new, old = new.sort(pl.all()), old.sort(pl.all())
            return _frames_differ(new, old)
        case "value":
            new = pl.read_parquet(built)
            pattern, column = rule.source
            needed = (
                pl.scan_parquet(stored_root / pattern)
                .filter(pl.col("match_id").is_in(games))
                .select(pl.col(column).alias(rule.key))
            )
            keys = pl.concat([needed.collect(), new.select(rule.key)])[rule.key].unique()
            old = pl.read_parquet(stored).filter(pl.col(rule.key).is_in(keys.implode()))
            if rule.numbering is not None:
                new, old = new.drop(rule.numbering), old.drop(rule.numbering)
            return _frames_differ(new.sort(pl.all()), old.sort(pl.all()))
        case _:
            raise ValueError(f"{built}: no file comparison of kind {rule.kind}")


def _frames_differ(new: pl.DataFrame, old: pl.DataFrame) -> str | None:
    try:
        polars.testing.assert_frame_equal(new, old, check_exact=True)
    except AssertionError as error:
        return " ".join(str(error).split())[:300]
    return None


def _verdict(step: str, output: Path, current: str) -> dict | None:
    """The verdict of a comparison of the stored output's record as it is now, with the
    code of `step` and of the steps it needs as they are now; None when there is none."""
    try:
        verdict = json.loads(verdict_path(output).read_text())
        record = fingerprint([output / MARKER], contents=True)
    except FileNotFoundError, json.JSONDecodeError:
        return None
    if not _well_formed(verdict) or verdict["record"] != record:
        return None
    if verdict["comparison"] != comparison_fingerprint():
        return None
    codes = verdict["code"]
    if codes.get(step) != current:
        return None
    if any(codes.get(name) != rebuild.code_fingerprint(name) for name in NEEDS[step]):
        return None
    return verdict


def _well_formed(verdict: object) -> bool:
    """Whether `verdict` has every field a verdict is read by; one that does not counts as
    no verdict, as one written by other code."""
    match verdict:
        case {
            "record": str(),
            "comparison": str(),
            "code": dict(),
            "games": list(games),
            "equal": bool(equal),
            "differences": list(differences),
        }:
            return bool(games) and equal == (not differences)
        case _:
            return False
