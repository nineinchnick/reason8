"""Shared synthetic game builders for `reason8 eval diagnose` tests."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from reason8.bot import budget
from reason8.bot import events as bot_events
from reason8.evaluation import diagnose
from reason8.game.unitdefs import UnitDef

FPM = diagnose.FRAMES_PER_MINUTE

POLICY_SHA = "a" * 64
GENERAL_SHA = "b" * 64
MANIFEST_SHA = "c" * 64
SYNTHETIC_PKG_BYTES = b"synthetic-bar-game-package"
GAME_PKG_SHA = hashlib.sha256(SYNTHETIC_PKG_BYTES).hexdigest()
ENGINE_SHA = "e" * 64
WIDGET_SHA = "f" * 64
MAP_SHA = "1" * 64
LIBRARY_SHA = "2" * 64


def _real_unit_defs() -> dict[str, UnitDef]:
    """Realistic BAR UnitDef objects passed through production `diagnose.build_unit_meta`."""
    specs: dict[str, dict[str, Any]] = {
        "armpw": {
            "metalcost": 50,
            "energycost": 600,
            "speed": 60,
            "weapons": [{"def": "laser"}],
            "customparams": {"techlevel": 1},
        },
        "armflea": {
            "metalcost": 21,
            "energycost": 300,
            "speed": 100,
            "weapons": [{"def": "flea_laser"}],
            "customparams": {"techlevel": 1},
        },
        "armatlas": {
            "metalcost": 68,
            "energycost": 1200,
            "speed": 120,
            "canfly": True,
            "customparams": {"techlevel": 1},
        },
        "armjam": {
            "metalcost": 105,
            "energycost": 1600,
            "speed": 45,
            "customparams": {"techlevel": 1},
        },
        "armfig": {
            "metalcost": 100,
            "energycost": 2400,
            "speed": 200,
            "canfly": True,
            "weapons": [{"def": "aa_missile"}],
            "customparams": {"techlevel": 1},
        },
        "armpt": {
            "metalcost": 200,
            "energycost": 3000,
            "speed": 70,
            "movementclass": "BOAT4",
            "weapons": [{"def": "boat_laser"}],
            "customparams": {"techlevel": 1},
        },
        "armmex": {
            "metalcost": 50,
            "energycost": 600,
            "extractsmetal": 0.001,
            "customparams": {"techlevel": 1},
        },
        "armmoho": {
            "metalcost": 600,
            "energycost": 7200,
            "extractsmetal": 0.004,
            "customparams": {"techlevel": 2},
        },
        "armfus": {
            "metalcost": 4000,
            "energycost": 24000,
            "energymake": 1000,
            "customparams": {"techlevel": 2},
        },
        "armafus": {
            "metalcost": 9000,
            "energycost": 60000,
            "energymake": 3000,
            "customparams": {"techlevel": 2},
        },
        "armnanotc": {
            "metalcost": 200,
            "energycost": 3000,
            "workertime": 200,
            "customparams": {"techlevel": 1},
        },
        "armck": {
            "metalcost": 100,
            "energycost": 1200,
            "speed": 40,
            "builder": True,
            "workertime": 100,
            "customparams": {"techlevel": 1},
        },
        "armlab": {
            "metalcost": 600,
            "energycost": 3000,
            "workertime": 100,
            "buildoptions": ["armpw", "armck"],
            "customparams": {"techlevel": 1},
        },
        "armalab": {
            "metalcost": 3000,
            "energycost": 18000,
            "workertime": 300,
            "buildoptions": ["armpw"],
            "customparams": {"techlevel": 2},
        },
        "armshltx": {
            "metalcost": 8000,
            "energycost": 60000,
            "workertime": 600,
            "buildoptions": ["armpw"],
            "customparams": {"techlevel": 3},
        },
        "armllt": {
            "metalcost": 100,
            "energycost": 600,
            "weapons": [{"def": "llt"}],
            "customparams": {"techlevel": 1},
        },
        "armcom": {
            "metalcost": 2700,
            "energycost": 18000,
            "speed": 37,
            "builder": True,
            "workertime": 300,
            "weapons": [{"def": "comlaser"}],
            "customparams": {"techlevel": 1, "iscommander": True},
        },
        "armrad": {
            "metalcost": 60,
            "energycost": 600,
            "radardistance": 2100,
            "customparams": {"techlevel": 1},
        },
    }
    return {name: UnitDef(name, fields) for name, fields in specs.items()}


UNIT_DEFS = _real_unit_defs()
UNIT_META = diagnose.build_unit_meta(UNIT_DEFS)

ROLE_LOOKUP = {
    ("All That Glitters v2.2.3", "P1"): "front",
    ("All That Glitters v2.2.3", "P2"): "front",
    ("All That Glitters v2.2.3", "P3"): "front",
    ("All That Glitters v2.2.3", "P4"): "front",
    ("All That Glitters v2.2.3", "P5"): "front",
    ("All That Glitters v2.2.3", "P6"): "front",
    ("All That Glitters v2.2.3", "P7"): "tech",
    ("All That Glitters v2.2.3", "P8"): "air",
    ("All That Glitters v2.2.3", "P9"): "front",
    ("All That Glitters v2.2.3", "P10"): "front",
    ("All That Glitters v2.2.3", "P11"): "front",
    ("All That Glitters v2.2.3", "P12"): "front",
    ("All That Glitters v2.2.3", "P13"): "front",
    ("All That Glitters v2.2.3", "P14"): "front",
    ("All That Glitters v2.2.3", "P15"): "tech",
    ("All That Glitters v2.2.3", "P16"): "air",
}


def _default_teams(
    *,
    our_ally: int = 0,
    our_faction: str = "Armada",
    opp_faction: str = "Cortex",
    positions: list[str] | None = None,
) -> list[dict[str, Any]]:
    pos = positions or [f"P{i + 1}" for i in range(16)]
    teams = []
    for idx in range(16):
        ally = 0 if idx < 8 else 1
        is_ours = ally == our_ally
        teams.append(
            {
                "team": idx,
                "ally_team": ally,
                "ai": "Reason8" if is_ours else "BARb",
                "faction": our_faction if is_ours else opp_faction,
                "position": pos[idx],
            }
        )
    return teams


def _write_game_table(
    path: Path,
    *,
    end_frame: int,
    end_reason: str,
    winners: list[int],
    complete: bool = True,
    sampled: str = "frame_end",
    damage_frames: int = 30,
) -> None:
    pl.DataFrame(
        [
            {
                "replay": "synthetic",
                "last_frame": end_frame,
                "complete": complete,
                "end_reason": end_reason,
                "winners": winners,
                "sampled": sampled,
                "damage_frames": damage_frames,
            }
        ],
        schema={
            "replay": pl.String,
            "last_frame": pl.Int32,
            "complete": pl.Boolean,
            "end_reason": pl.String,
            "winners": pl.List(pl.Int16),
            "sampled": pl.String,
            "damage_frames": pl.Int32,
        },
    ).write_parquet(path / "state.game.parquet")


def _write_events(path: Path, rows: list[tuple[Any, ...]]) -> None:
    normalized = [row if len(row) == 11 else (*row, 0) for row in rows]
    schema = {
        "frame": pl.Int32,
        "kind": pl.String,
        "unit_id": pl.Int32,
        "unit_def": pl.String,
        "team": pl.Int16,
        "x": pl.Int32,
        "z": pl.Int32,
        "builder": pl.Int32,
        "by_team": pl.Int16,
        "reclaimed": pl.Boolean,
        "weapon_def": pl.Int32,
    }
    pl.DataFrame(normalized, schema=schema, orient="row").write_parquet(
        path / "state.events.parquet"
    )


def _write_team_stats(path: Path, rows: list[tuple[Any, ...]]) -> None:
    schema = {
        "frame": pl.Int32,
        "team": pl.Int16,
        "metal_produced": pl.Float32,
        "metal_used": pl.Float32,
        "metal_excess": pl.Float32,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path / "state.team_stats.parquet")


def _write_resources(path: Path, rows: list[tuple[Any, ...]]) -> None:
    schema = {
        "frame": pl.Int32,
        "team": pl.Int16,
        "metal": pl.Float32,
        "metal_storage": pl.Float32,
        "metal_income": pl.Float32,
        "metal_pull": pl.Float32,
        "energy": pl.Float32,
        "energy_storage": pl.Float32,
        "energy_income": pl.Float32,
        "energy_pull": pl.Float32,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path / "state.resources.parquet")


def _write_hits(path: Path, rows: list[tuple[Any, ...]]) -> None:
    schema = {
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "unit_def": pl.String,
        "team": pl.Int16,
        "x": pl.Int32,
        "z": pl.Int32,
        "by_team": pl.Int16,
        "by_def": pl.String,
        "damage": pl.Float32,
        "paralyzer": pl.Boolean,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path / "state.hits.parquet")


def _write_units(path: Path, rows: list[tuple[Any, ...]]) -> None:
    schema = {
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "unit_def": pl.String,
        "team": pl.Int16,
        "x": pl.Int32,
        "z": pl.Int32,
        "build_pct": pl.Int16,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path / "state.units.parquet")


def _write_positions(path: Path, rows: list[tuple[Any, ...]]) -> None:
    schema = {
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "x": pl.Int32,
        "z": pl.Int32,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path / "state.positions.parquet")


def _write_unit_damage(path: Path, rows: list[tuple[Any, ...]]) -> None:
    schema = {
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "unit_def": pl.String,
        "team": pl.Int16,
        "attacker": pl.Int32,
        "attacker_def": pl.String,
        "attacker_team": pl.Int16,
        "hits": pl.Int32,
        "damage": pl.Float32,
        "paralysis": pl.Float32,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(
        path / "state.unit_damage.parquet"
    )


def _write_bot_event_file(
    game_dir: Path,
    *,
    our_teams: list[int],
    policy_sha: str = POLICY_SHA,
    general_sha: str = GENERAL_SHA,
    manifest_sha: str = MANIFEST_SHA,
    push_cut: float | None = 0.8,
    extra_events: list[bot_events.Event] | None = None,
    compress: bool = False,
) -> Path:
    ev_dir = game_dir / "run" / bot_events.DIRECTORY
    ev_dir.mkdir(parents=True, exist_ok=True)
    options = {
        "command_budget": "defer",
        "reaction_delays": "on",
        "skill": "",
        "batch_cap": "16",
        "army_control": "general",
        "general_retreat": "learned",
        "general_retreat_cut": "0.50",
        "general_explore": "off",
        "team_pings": "on",
        "share_builders": "on",
        "log_inputs": "off",
        "event_file": "on",
    }
    records: list[bot_events.Event] = [
        bot_events.make("file", frame=-1, team=-1, ai=-1, schema=1, short_name="Reason8")
    ]
    for team in our_teams:
        records.extend(
            [
                bot_events.make("start", frame=0, team=team, ai=team, options=options),
                bot_events.make(
                    "governor_mode",
                    frame=0,
                    team=team,
                    ai=team,
                    mode="defer",
                    band=budget.DEFAULT_BAND,
                    revision=budget.REVISION,
                ),
                bot_events.make("army_control", frame=0, team=team, ai=team, mode="general"),
                bot_events.make("notice", frame=0, team=team, ai=team, code="inputs_off"),
                bot_events.make(
                    "model",
                    frame=0,
                    team=team,
                    ai=team,
                    role="policy",
                    sha256=policy_sha,
                    batch_cap=16,
                    skill=35.0,
                    skill_source="default",
                ),
                bot_events.make(
                    "general_models",
                    frame=0,
                    team=team,
                    ai=team,
                    general_sha256=general_sha,
                    manifest_sha256=manifest_sha,
                    log_inputs=False,
                    retreat_cut=0.5,
                    retreat_cut_source="option",
                    push_cut=push_cut,
                ),
                bot_events.make(
                    "decision_times",
                    frame=100,
                    team=team,
                    ai=team,
                    final=True,
                    decisions=10,
                    max_ms=5.0,
                ),
            ]
        )
    if extra_events:
        records.extend(extra_events)

    plain = ev_dir / "synthetic_Reason8.jsonl"
    bot_events.write_file(plain, records)
    if compress:
        gz = ev_dir / "synthetic_Reason8.jsonl.gz"
        gz.write_bytes(gzip.compress(plain.read_bytes()))
        plain.unlink()
        return gz
    return plain


def _make_game(
    game_dir: Path,
    *,
    map_name: str = "All That Glitters v2.2.3",
    seed: int = 1,
    end_frame: int = 35 * FPM,
    cap_frames: int = 45 * FPM,
    winner_ai: str = "Reason8",
    faction: str = "Armada",
    policy_sha: str = POLICY_SHA,
    game_pkg_sha: str = GAME_PKG_SHA,
    map_sha: str = MAP_SHA,
    teams: list[dict[str, Any]] | None = None,
    events: list[tuple[Any, ...]] | None = None,
    extra_bot_events: list[bot_events.Event] | None = None,
    push_cut: float | None = 0.8,
    compress_events: bool = False,
    ok: bool = True,
    end_reason: str | None = None,
    run_frames: int | None = None,
    sampled: str = "frame_end",
    damage_frames: int = 30,
) -> Path:
    game_dir.mkdir(parents=True, exist_ok=True)
    opp_faction = "Cortex" if faction == "Armada" else "Armada"
    if teams is None:
        teams = _default_teams(our_ally=0, our_faction=faction, opp_faction=opp_faction)
    if end_reason is None:
        end_reason = "gameover" if winner_ai != "draw" else "maxframe"
        if winner_ai == "draw":
            cap_frames = end_frame
    winners = [0] if winner_ai == "Reason8" else ([] if winner_ai == "draw" else [1])
    result = {
        "ok": ok,
        "run": {
            "exit_code": 0,
            "timed_out": False,
            "desyncs": 0,
            "frames": run_frames if run_frames is not None else end_frame,
        },
        "identity": {
            "game": "Synthetic BAR",
            "game_package_sha256": game_pkg_sha,
            "engine_sha256": ENGINE_SHA,
            "widget_sha256": WIDGET_SHA,
            "map": map_name,
            "map_sha256": map_sha,
            "seed": seed,
            "side": "a",
            "ais": ["Reason8", "BARb"],
            "sides": [faction, opp_faction],
            "frames": cap_frames,
            "full_game": True,
            "deathmode": "com",
            "settings": {"startmetal": 1000},
            "options": [
                {
                    "army_control": "general",
                    "command_budget": "defer",
                    "general_retreat": "learned",
                    "general_retreat_cut": "0.50",
                    "log_inputs": "off",
                    "reaction_delays": "on",
                    "team_pings": "on",
                },
                {},
            ],
            "bots": {
                "Reason8": {
                    "version": "0.1",
                    "files_sha256": {
                        "libSkirmishAI.so": LIBRARY_SHA,
                        "reason8/policy.r8onnx": policy_sha,
                        "reason8/army_general/general.onnx": GENERAL_SHA,
                        "reason8/army_general/manifest.json": MANIFEST_SHA,
                    },
                },
                "BARb": {"version": "stable", "files_sha256": {"libSkirmishAI.so": "3" * 64}},
            },
        },
        "outcome": {
            "end_frame": end_frame,
            "end_reason": end_reason,
            "winning_ally_teams": winners,
            "winner_ai": winner_ai,
        },
        "teams": teams,
    }
    (game_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    _write_game_table(
        game_dir,
        end_frame=end_frame,
        end_reason=end_reason,
        winners=winners,
        sampled=sampled,
        damage_frames=damage_frames,
    )
    _write_events(
        game_dir,
        events
        if events is not None
        else [
            (0, "created", 1, "armcom", 0, 100, 100, None, -1, False),
            (0, "finished", 1, "armcom", 0, 100, 100, None, -1, False),
        ],
    )
    our_teams = [int(t["team"]) for t in teams if t["ai"] == "Reason8"]
    _write_bot_event_file(
        game_dir,
        our_teams=our_teams,
        policy_sha=policy_sha,
        push_cut=push_cut,
        extra_events=extra_bot_events,
        compress=compress_events,
    )
    return game_dir
