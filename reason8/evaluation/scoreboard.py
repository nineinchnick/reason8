"""Check and score one benchmark run, optionally against matching saved starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import duckdb
import polars as pl

from reason8 import paths
from reason8.analysis import player_objectives, unit_classes
from reason8.bot import events, provenance
from reason8.context import views_sql
from reason8.evaluation import benchmark, games, report, team_settings
from reason8.evaluation.unit_files import evaluation_unit_defs
from reason8.evaluation.unit_roles import (
    ADVANCED_CONVERTER_UNIT_DEFS,
    ADVANCED_FUSION_UNIT_DEFS,
    ADVANCED_GEOTHERMAL_UNIT_DEFS,
    FUSION_UNIT_DEFS,
    GANTRY_UNIT_DEFS,
    is_combat_fighter,
)
from reason8.markdown import table as markdown_table
from reason8.replays.parse import PARSER_VERSION

LIMIT_MS = 50
SQL = Path(__file__).parent / "sql"
PERIODS = ("10", "20", "30", "end")
CONTENT = ("engine_sha256", "game_package_sha256", "widget_sha256", "map_sha256", "bots")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("directory", type=Path, help="one run or an archived arm's raw directory")
    parser.add_argument("--baseline", type=Path, help="select the same starts from this run")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=paths.data_dir() / "bar",
        help="installed game (default: <data dir>/bar)",
    )
    parser.add_argument("--jobs", type=int, default=2, help="replay checks at a time")
    parser.add_argument(
        "--cache",
        type=Path,
        default=paths.data_dir() / "scoreboard-checks",
        help="keeps each replay's check (default: <data dir>/scoreboard-checks)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        nargs="?",
        const=Path("-"),
        help="also save JSON to FILE, or print only JSON without FILE",
    )


def run(args: argparse.Namespace) -> int:
    try:
        candidate = load_arm(args.directory)
        arms = {"candidate": candidate}
        if args.baseline:
            baseline = load_arm(args.baseline)
            for key, (_, result) in candidate.items():
                if (
                    key not in baseline
                    or match_inputs(result) != match_inputs(baseline[key][1])
                    or result["identity"]["map_sha256"]
                    != baseline[key][1]["identity"]["map_sha256"]
                ):
                    raise ValueError(f"{args.baseline}: no matching baseline for {key}")
            arms["baseline"] = {key: baseline[key] for key in candidate}
        types = unit_table(args.data_dir, next(iter(candidate.values()))[1]["identity"])
        directories = {"candidate": args.directory, "baseline": args.baseline}
        scores = {
            name: score_arm(arm, types, args, general=planned_general(directories[name]))
            for name, arm in arms.items()
        }
        if args.json != Path("-"):
            print(markdown(scores))
        if args.json:
            # for `bot promote --benchmark`
            made_by = {
                "command": provenance.sanitize_command(args.argv),
                "code": provenance.code_version(),
            }
            payload = json.dumps(made_by | scores, indent=2, allow_nan=False)
            if args.json == Path("-"):
                print(payload)
            else:
                args.json.write_text(payload + "\n")
        return int(any(s["checks"]["passed"] != s["checks"]["games"] for s in scores.values()))
    except (OSError, KeyError, ValueError, duckdb.Error) as error:
        print(error, file=sys.stderr)
        return 1


def load_arm(directory: Path) -> dict:
    plan_path = directory / benchmark.PLAN
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    raw = directory / "raw" if (directory / "raw").is_dir() else directory
    exported = []  # (folder, result) of the games whose exports have to back them
    try:
        arm = _read_games(raw, exported)
    except Exception:
        check_exports(exported)  # an earlier game's export is reported first
        raise
    check_exports(exported)
    if not arm:
        raise ValueError(f"{directory}: no games")
    if plan is not None:
        expected = {tuple(start["key"]): start["content"] for start in plan["starts"]}
        if arm.keys() != expected.keys():
            raise ValueError(
                f"{directory}: collected starts differ from plan ({len(arm)} of {len(expected)})"
            )
        for key, (folder, result) in arm.items():
            ident = result["identity"]
            if (
                benchmark.fingerprint({k: ident[k] for k in CONTENT}) != expected[key]
                or ident["options"][ident["ais"].index("Reason8")] != plan["options"]
                or ident["game"] != plan["game"]
                or ident["full_game"] != plan["full_game"]
                or ident["frames"] != round(plan["minutes"] * games.FRAMES_PER_MINUTE)
            ):
                raise ValueError(f"{folder}: inputs differ from plan")
    return arm


def _read_games(raw: Path, exported: list[tuple[Path, dict]]) -> dict:
    """The games under `raw` by their start. Each goes to `exported`, for its export to
    be checked, before anything that only its teams or the other games can refuse."""
    arm = {}
    reference = None
    maps = {}
    for path in sorted(raw.rglob(games.RESULT_NAME)):
        try:
            result = json.loads(path.read_text())
            identity = result["identity"]
            ais = identity["ais"]
            if (
                len(ais) != 2
                or ais.count("Reason8") != 1
                or tuple(identity["sides"]) not in benchmark.FACTIONS
            ):
                raise ValueError("expected Reason8 against one opponent with opposite factions")
            side = ais.index("Reason8")
            key = (identity["map"], identity["seed"], *ais, *identity["sides"])
            if key in arm:
                raise ValueError(f"duplicate start {key}, select a single arm")
            run = result["run"]
            if not result["ok"] or run["exit_code"] or run["timed_out"] or run["desyncs"]:
                raise ValueError("failed game")
            exported.append((path.parent, result))
            validate_teams(result["teams"], ais, identity["sides"])
            options = identity["options"][side]
            build = (match_inputs(result), identity["bots"], options)
            if reference is None:
                reference = build
            if (
                build != reference
                or maps.setdefault(key[0], identity["map_sha256"]) != identity["map_sha256"]
            ):
                raise ValueError("mixed builds, maps, options or game settings")
            arm[key] = (path.parent, result)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
    return arm


def validate_teams(
    teams: Any,
    ais: Sequence[str],
    sides: Sequence[str],
) -> frozenset[int]:
    """Validate two complete 8-player teams matching `ais` and `sides`; return Reason8 IDs."""
    if (
        not isinstance(teams, list)
        or len(teams) != 16
        or len(ais) != 2
        or len(sides) != 2
        or ais.count("Reason8") != 1
    ):
        raise ValueError("expected two complete teams of eight")
    seen_ids: set[int] = set()
    our_teams: set[int] = set()
    ally_counts: Counter[int] = Counter()
    for entry in teams:
        if not isinstance(entry, Mapping):
            raise ValueError("expected two complete teams of eight")
        team_id = entry.get("team")
        ally = entry.get("ally_team")
        if type(ally) is not int or ally < 0:
            raise ValueError(f"invalid ally_team {ally!r}")
        if (
            type(team_id) is not int
            or team_id < 0
            or entry.get("ai") != ais[ally]
            or entry.get("faction") != sides[ally]
        ):
            raise ValueError("expected two complete teams of eight")
        seen_ids.add(team_id)
        ally_counts[ally] += 1
        if entry["ai"] == "Reason8":
            our_teams.add(team_id)
    if len(seen_ids) != 16 or ally_counts[0] != 8 or ally_counts[1] != 8 or len(our_teams) != 8:
        raise ValueError("expected two complete teams of eight")
    return frozenset(our_teams)


def check_exports(saved: list[tuple[Path, dict]]) -> None:
    """Raise ValueError for the first game of `saved` (folder, result) whose export does not
    back its result."""
    with closing(games.export_problems(saved)) as problems:
        for folder, _ in saved:
            try:
                if problem := next(problems):
                    raise ValueError(problem)
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise ValueError(f"{folder / games.RESULT_NAME}: {error}") from error


def planned_general(directory: Path) -> dict:
    """What the general's manifest sets for its teams, as the benchmark's plan recorded
    it; empty without a plan."""
    plan = directory / benchmark.PLAN
    return json.loads(plan.read_text()).get("general", {}) if plan.exists() else {}


def match_inputs(result: dict) -> tuple:
    identity = result["identity"]
    opponent = identity["ais"][1 - identity["ais"].index("Reason8")]
    return (
        identity["game"],
        identity["game_package_sha256"],
        identity["engine_sha256"],
        identity["widget_sha256"],
        identity["settings"],
        identity["frames"],
        identity["full_game"],
        identity["deathmode"],
        opponent,
        identity["bots"][opponent],
        identity["options"][identity["ais"].index(opponent)],
    )


def score_arm(arm: dict, types: pl.DataFrame, args: argparse.Namespace, *, general: dict) -> dict:
    rows = []
    timings = defaultdict(list)
    pings = Counter()
    gantries = Counter(gantry_chosen=0, gantry_placed=0)
    failed = []
    governors = 0
    played = None
    settings = None
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        checks = [pool.submit(check_game, folder, args.cache) for folder, _ in arm.values()]
        for (folder, result), future in zip(arm.values(), checks, strict=True):
            identity = result["identity"]
            side = identity["ais"].index("Reason8")
            teams = {t["team"] for t in result["teams"] if t["ai"] == "Reason8"}
            hashes = benchmark.build_hashes(identity, general=general)
            options = identity["options"][side]
            expected = team_settings.expected_options(identity)
            builders, orders, loaded, game_settings = read_events(
                folder, teams, hashes, expected=expected, general=general
            )
            if settings is None:
                settings = game_settings
            elif keys := team_settings.differing(settings, game_settings):
                raise ValueError(f"{folder}: games of one arm played with different {keys}")
            # only what every game loaded was played by the arm
            played = loaded if played is None else played & loaded
            gantries.update(orders)
            check = future.result()
            log = check["log"]
            pings.update((log["pings"] or {}).get("pings_by_kind", {}))
            failures = 0
            for team in sorted(teams):
                governor = log["governor_by_team"].get(str(team), {})
                mode = expected["command_budget"]
                # the same mode that `read_events` saw, or the two read different logs
                if governor and governor.get("mode") != mode:
                    raise ValueError(
                        f"{folder}: bot check reads team {team} governed by "
                        f"{governor.get('mode')!r}, not {mode!r}"
                    )
                windows_held = mode != "defer" or governor.get("windows", {}).get("ok")
                failures += not (governor.get("ok") and windows_held)
            governors += failures
            timings["builder"].extend(builders)
            for role, name in (("general", "general_times"), ("retreat", "general_retreats")):
                # The general emits no timing summary without a decision.
                samples = log[f"{name}_by_team"]
                timings[role].extend(samples[str(t)] for t in sorted(teams) if str(t) in samples)
            if not check["ok"] or failures or any(t["max_ms"] > LIMIT_MS for t in builders):
                failed.append(str(folder))
            rows.append(
                {
                    "map": identity["map"],
                    "faction": identity["sides"][side],
                    "winner": result["outcome"]["winner_ai"],
                    "scores": game_scores(folder, result, types),
                }
            )
    return {
        "sha256": hashes,
        "played": {role: hashes[role] for role in sorted(played)},
        "opponent": identity["ais"][1 - side],
        "options": options,
        "settings": settings,
        "seeds": sorted({key[1] for key in arm}),
        "checks": {
            "games": len(rows),
            "passed": len(rows) - len(failed),
            "governor_failures": governors,
            "failed": failed,
        },
        "results": results(rows),
        "periods": {period: period_scores(rows, period) for period in PERIODS},
        "production": production(rows) | dict(gantries),
        "pings": {"total": pings.total(), **dict(sorted(pings.items()))},
        "latency_ms": {role: latency(samples) for role, samples in timings.items()},
    }


def read_events(
    folder: Path, teams: set[int], hashes: dict, *, expected: dict, general: dict
) -> tuple[list, Counter, set[str], dict]:
    """The builders' decision times, the gantry orders, the roles of `hashes` whose file
    every team loaded, and the settings every team played with, which have to be the
    `expected` ones (`team_settings.check_teams`)."""
    logged = {team: [] for team in teams}
    found = {"policy": set(), "general": set(), "general_manifest": set()}
    builders = {}
    orders = Counter()
    for path in event_files(folder):
        first_file = None
        # opened as `events.read_file` opens it, so that both split it into the same lines
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if not line.strip():
                    continue
                event = read_record(path, line)
                # the first names the AI, as `events.EventFile.short_name` reads it
                if first_file is None and event["kind"] == "file":
                    first_file = event
                team = event["team"]
                if team not in teams:
                    continue
                if event["kind"] in team_settings.KINDS:
                    logged[team].append(event)
                match event:
                    case {"kind": "model", "role": "policy"}:
                        loaded = {"policy": event.get("sha256")}
                    case {"kind": "general_models"}:
                        loaded = {
                            "general": event.get("general_sha256"),
                            "general_manifest": event.get("manifest_sha256"),
                        }
                    case {"kind": "decision_times", "final": True}:
                        builders[team] = event
                        continue
                    case {"kind": kind, "answer": answer} if answer in GANTRY_UNIT_DEFS:
                        if kind == "decision" and event["outcome"] == "model_chose":
                            orders["gantry_chosen"] += 1
                        if kind == "order":
                            orders["gantry_placed"] += 1
                        continue
                    case _:
                        continue
                for role, digest in loaded.items():
                    if role not in hashes or digest != hashes[role]:
                        raise ValueError(f"{path}: team {team} {role} SHA-256 mismatch")
                    found[role].add(team)
        named = None if first_file is None else first_file.get("short_name")
        if named != "Reason8":
            raise ValueError(
                f"{path}: names {named!r} as its AI, so `bot check` would not read it as ours"
            )
    for role, seen in {**found, "builder": set(builders)}.items():
        if role in ("policy", "builder") and "policy" not in hashes and not seen:
            continue
        # Under another army control the general stays unloaded and logs nothing.
        if role.startswith("general") and expected["army_control"] != "general":
            continue
        if seen != teams:
            raise ValueError(f"{folder}: missing {role} events for teams {sorted(teams - seen)}")
    try:
        settings = team_settings.check_teams(logged, expected, general=general)
    except ValueError as error:
        raise ValueError(f"{folder}: {error}") from error
    # Builder events carry quantiles only. The engine log has the mean.
    log = (folder / "run/infolog.txt").read_text(errors="replace")
    for team, mean in re.findall(
        r"Reason8 next order: team (\d+): mean decision ms ([^,\s]+)", log
    ):
        if int(team) in builders:
            builders[int(team)]["mean_ms"] = float(mean)
    attested = {role for role, seen in found.items() if seen == teams}
    return list(builders.values()), orders, attested, settings


def read_record(path: Path, line: str) -> dict:
    """One line of an event file, refused where `bot check` would leave it out: a game
    could then pass both on records that only this reader saw."""
    try:
        return events.parse_record(line)
    except ValueError as error:
        raise ValueError(f"{path}: cannot take the line {line[:80]!r}: {error}") from error


def latency(samples: list[dict]) -> dict:
    if not samples:
        return {"max": None, "worst_team_p99": None, "mean": None}
    counts = [s.get("decisions", s.get("checks")) for s in samples]
    return {
        "max": max(s["max_ms"] for s in samples),
        "worst_team_p99": max(s["p99_ms"] for s in samples)
        if all("p99_ms" in s for s in samples)
        else None,
        "mean": statistics.fmean([s["mean_ms"] for s in samples], weights=counts)
        if sum(counts) and all("mean_ms" in s for s in samples)
        else None,
    }


def results(rows: list[dict]) -> dict:
    groups = {"Overall": rows}
    for field in ("map", "faction"):
        for value in sorted({r[field] for r in rows}):
            groups[value] = [r for r in rows if r[field] == value]
    scores = {}
    for label, group in groups.items():
        counts = Counter(r["winner"] for r in group)
        wins, draws = counts["Reason8"], counts["draw"]
        scores[label] = {
            "wins": wins,
            "losses": len(group) - wins - draws,
            "draws": draws,
            "wilson95": report.wilson_interval(wins, len(group)),
        }
    return scores


def period_scores(rows: list[dict], period: str) -> dict:
    scores = [r["scores"][period] for r in rows if period in r["scores"]]
    if not scores:
        return {"games": 0}
    us, them = Counter(), Counter()
    for score in scores:
        us.update(score["us"])
        them.update(score["them"])
    commanders = {}
    for row in rows:
        if period not in row["scores"]:
            continue
        lost = commanders.setdefault(row["map"], [0, 0])
        for i, side in enumerate(("us", "them")):
            lost[i] += row["scores"][period][side]["commanders"]
    values = {
        "games": len(scores),
        "standing": us["assets"] / max(them["assets"], 1),
        "trade": them["lost"] / max(us["lost"], 1),
        "army_dmg": them["taken"] / max(us["taken"], 1),
        "army_kill": them["army_lost"] / max(us["army_lost"], 1),
        "own_bars": us["taken"] / max(us["fighters_lost"], 1),
        "own_healed": us["regained"] / max(us["dropped"], 1),
        "commanders": {"Overall": [us["commanders"], them["commanders"]], **commanders},
    }
    if period == "20":
        ratios = [s["us"]["mex"] / max(s["them"]["mex"], 1) for s in scores]
        values["mex20"] = statistics.geometric_mean(ratios) if all(ratios) else 0
        values["mex"] = [us["mex"], them["mex"]]
    return values


def production(rows: list[dict]) -> dict:
    total = Counter()
    late = Counter()
    for row in rows:
        scores = row["scores"]
        total.update(scores["end"]["us"])
        if "20" in scores:
            late.update(scores["end"]["us"])
            late.subtract(scores["20"]["us"])
    return {
        **{
            key: total[key]
            for key in (
                "t2_mex",
                "fus",
                "afus",
                "ageo",
                "t2_eco",
                "gantry_started",
                "gantry_finished",
                "t3_army",
            )
        },
        "t2_mex_after20": late["t2_mex"],
        "t2_eco_after20_per_game": late["t2_eco"] / len(rows),
        "t3_army_after20_per_game": late["t3_army"] / len(rows),
    }


def markdown(scores: dict) -> str:
    lines = []

    def table(title, rows):
        lines.extend([f"### {title}", ""])
        lines.extend(markdown_table(["Metric", *scores], ([k, *v] for k, v in rows.items())))
        lines.append("")

    def section(name, label):
        rows = {}
        for key in dict.fromkeys(k for score in scores.values() for k in score[name]):
            rows[key] = [cell(score[name].get(key)) for score in scores.values()]
        table(label, rows)

    def cell(value):
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.4f}"
        if isinstance(value, list):
            return " / ".join(map(str, value)) or "-"
        return str(value)

    def record(row):
        low, high = row["wilson95"]
        return f"{row['wins']}-{row['losses']}-{row['draws']} ({low:.1%} to {high:.1%})"

    first = scores["candidate"]
    seeds = ", ".join(map(str, first["seeds"]))
    lines.extend([f"## Benchmark against {first['opponent']} (seeds {seeds})", ""])
    table(
        "W-L-D (95% Wilson interval for wins)",
        {
            group: [record(s["results"][group]) for s in scores.values()]
            for group in first["results"]
        },
    )
    section("checks", "Replay checks")
    for period in PERIODS:
        periods = [s["periods"][period] for s in scores.values()]
        rows = {}
        for key in dict.fromkeys(k for p in periods for k in p):
            if key == "commanders":
                for name in sorted({m for p in periods for m in p.get(key, {})}):
                    rows[f"Commanders lost / killed, {name}"] = [
                        cell(p.get(key, {}).get(name)) for p in periods
                    ]
                continue
            rows[key] = [
                f"{p[key]:.2%}"
                if key in ("standing", "own_healed") and key in p
                else cell(p.get(key))
                for p in periods
            ]
        table("End" if period == "end" else f"{period}:00", rows)
    section("production", "Production (counts and metal)")
    section("pings", "Live pings")
    table(
        "Decision latency (ms)",
        {
            f"{role} {stat}": [cell(s["latency_ms"][role][stat]) for s in scores.values()]
            for role, values in first["latency_ms"].items()
            for stat in values
        },
    )
    section("options", "Reason8 options")
    section("settings", "Settings every team played")
    section("sha256", "Installed SHA-256")
    section("played", "Played SHA-256")
    return "\n".join(lines)


def check_game(folder: Path, cache: Path) -> dict:
    run = folder / "run"
    demos = list((run / "demos").glob("*.sdfz"))
    events = event_files(folder)
    if len(demos) != 1 or not events:
        raise ValueError(f"{run}: expected one replay and Reason8 events")
    infolog = run / "infolog.txt"
    digest = hashlib.sha256(f"{PARSER_VERSION}:{LIMIT_MS}".encode())
    for path in [*demos, infolog, *events, *sorted((paths.REPO_ROOT / "reason8/bot").glob("*.py"))]:
        digest.update(games.file_sha256(path).encode())
    saved = cache / f"{digest.hexdigest()}.json"
    if saved.is_file():
        return json.loads(saved.read_text())
    checked = subprocess.run(
        [
            sys.executable,
            "-m",
            "reason8.cli",
            "bot",
            "check",
            str(demos[0]),
            "--infolog",
            str(infolog),
            "--max-decision-ms",
            str(LIMIT_MS),
            "--events",
            *map(str, events),
        ],
        capture_output=True,
        text=True,
    )
    if checked.returncode not in (0, 1) or not checked.stdout:
        raise ValueError(f"{folder}: bot check failed: {checked.stderr.strip()}")
    result = json.loads(checked.stdout)
    if result["ok"] != (checked.returncode == 0):
        raise ValueError(f"{folder}: inconsistent bot check exit status")
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as temporary:
        temporary.write(checked.stdout.encode())
    Path(temporary.name).replace(saved)
    return result


def event_files(folder: Path) -> list[Path]:
    return sorted((folder / "run/reason8/events").glob("*Reason8.jsonl"))


def unit_table(data: Path, identity: dict) -> pl.DataFrame:
    game = identity["game"]
    if games.file_sha256(games.find_game_package(data, game)) != identity["game_package_sha256"]:
        raise ValueError(f"{data}: installed game package differs from the benchmark")
    unit_defs = evaluation_unit_defs(data, game)
    classes = pl.DataFrame(unit_classes.class_rows(unit_defs), schema=unit_classes.SCHEMA)
    types = pl.DataFrame([player_objectives.unit_facts(unit) for unit in unit_defs.values()])
    fighters = pl.DataFrame(
        {
            "unit_def": list(unit_defs),
            "combat_fighter": [is_combat_fighter(unit) for unit in unit_defs.values()],
        }
    )
    return classes.join(types.select("unit_def", "bucket", "static", "tech"), on="unit_def").join(
        fighters, on="unit_def"
    )


def game_scores(folder: Path, result: dict, types: pl.DataFrame) -> dict:
    from reason8.army.own_games.outcomes import SQL as ownership_sql

    players = pl.DataFrame(
        [{"team": t["team"], "ours": t["ai"] == "Reason8"} for t in result["teams"]]
    )
    variables = {
        "minute": games.FRAMES_PER_MINUTE,
        "last_frame": result["outcome"]["end_frame"],
        "gantries": sorted(GANTRY_UNIT_DEFS),
        "fusions": sorted(FUSION_UNIT_DEFS),
        "advanced_fusions": sorted(ADVANCED_FUSION_UNIT_DEFS),
        "advanced_geothermals": sorted(ADVANCED_GEOTHERMAL_UNIT_DEFS),
        "advanced_converters": sorted(ADVANCED_CONVERTER_UNIT_DEFS),
        **{
            f"{name}_file": str(folder / f"state.{name}.parquet")
            for name in ("events", "units", "positions", "unit_damage")
        },
    }
    with views_sql.temporary_database(memory_limit="2GB") as connection:
        for key, value in variables.items():
            connection.execute(f"set variable {key} = ?", [value])
        views_sql.table_of(connection, "players", players)
        views_sql.table_of(connection, "types", types)
        for query in (
            SQL / "scoreboard_events.sql",
            ownership_sql / "00_ownership.sql",
            SQL / "scoreboard_scores.sql",
        ):
            connection.execute(query.read_text())
        fields = [field[0] for field in connection.description]
        rows = [dict(zip(fields, row, strict=True)) for row in connection.fetchall()]
    scores = {}
    for row in rows:
        period = row.pop("period")
        side = "us" if row.pop("ours") else "them"
        scores.setdefault(period, {})[side] = {key: value or 0 for key, value in row.items()}
    return scores
