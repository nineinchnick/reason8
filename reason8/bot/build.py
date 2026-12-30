"""Build the Reason8 in-game AI: BARb under its own short name, with our library and model.

    # a copy of the engine with Reason8 installed, for headless runs (--engine-dir)
    uv run reason8 bot build --data-dir data/bar \\
        --game "Beyond All Reason test-32018-ad135b9" \\
        --engine-copy data/bar/engine-variants/reason8
    # only the AI folder, to install into an existing AI/Skirmish folder
    uv run reason8 bot build --data-dir data/bar --game "..." \\
        --skirmish-dir "<BAR install>/data/engine/<engine>/AI/Skirmish"

The AI folder <shortName>/<version>/ is put together from six sources:

  1. the engine's own BARb (AI/Skirmish/BARb/stable): its library and the
     files that come with it;
  2. our build of BARb's library in place of the engine's (--library,
     `reason8.bot.library`): BARb with the command governor of ADR 0004 and
     the live state the scripts read. It is built for the engine's tag and
     platform (Linux, or Windows when the engine's BARb has SkirmishAI.dll)
     with ai/native/build.sh, which runs on Linux x86-64; `--library stock`
     keeps the engine's library;
  3. the game's BARb scripts and configs (luarules/configs/BARb/stable in the
     game archive), for the profile `hard`;
  4. this repo's ai/Reason8: AIInfo.lua (short name and version),
     AIOptions.lua and the scripts we changed or added.
     reactions.json (`reason8 bot export-reactions`) is turned into the table
     script/<profile>/reason8/reaction_table.as of the reaction delays and
     batches (ADR 0004).
     factory_counts.json (`reason8 bot export-factory-counts`) into
     reason8/factory_counts.txt, how many units our library's factory order
     makes.
     next_order.json (`reason8 bot export-next-order`) is turned into the
     table script/<profile>/reason8/next_order_table.as.
  5. with --army-model, the army model (a file of `reason8 army export`), copied
     to reason8/army.r8army: our library answers threats with it (ADR 0006),
     its reaction delays from army_reactions.json (`reason8 army reactions`).
     With --army-general, the army's general (a folder
     of `tools.export_army_general`) to reason8/army_general/: the network that
     says how much of the army each area of the map holds, its unit classes
     and the maps' metal spots.
  6. the neural policy (--policy: a file of `reason8 policy export`, or its
     name in the data directory's models/), copied to reason8/policy.r8onnx: our
     library plays it via ONNX Runtime. It is required; it is made from private
     data and never committed, so `reason8 policy train` and
     `reason8 policy export` make it first. `--limits-only` installs none, so
     BARb decides every order.
     With --unified-player, the unified player's manifest instead, to
     reason8/unified_player.json, and its ONNX graph beside it: one network
     plays the whole team (ADR 0006). The other models are then installed
     only when named, for games with the AI option unified_player=off.
     script/<profile>/reason8/live_state.as is generated for the library: it
     reads the live state from ours, and says "unknown" (-1) with the stock one.

reason8/bot/shipped_models.toml selects the models unless you override them
with --policy, --army-model or --army-general (docs/reference/shipped-models.md).
The model files go only into the AI folder, not into reason8_build.json, which
records their names, sizes and SHA-256.

A script of ours that replaces a BARb script was made from one version of that
script; ai/Reason8/base.json records its SHA-256. When the game's file differs
the build stops (--allow-base-drift builds anyway), because our copy would
silently drop the game's changes.

Nothing in the shared engine folder is changed. Prints one JSON object that
says what was built from what; the same is written next to the library as
reason8_build.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath

from reason8.bot import library as native
from reason8.bot.factory_counts import counts_text
from reason8.bot.installed_ais import parse_ai_info
from reason8.bot.shipped_models import (
    ARMY_MODEL_SUFFIX,
    NO_MODEL,
    POLICY_SUFFIX,
    load_shipped_models,
)
from reason8.game.maps import MapMetadata, load_map_list
from reason8.game.package import find_game_package, read_package
from reason8.headless.run import find_engine
from reason8.paths import REPO_ROOT, data_dir

DEFAULT_SOURCE = REPO_ROOT / "ai" / "Reason8"
BASE_AI = Path("AI") / "Skirmish" / "BARb" / "stable"
#: The BARb profile whose scripts and configs ours replace or extend.
PROFILE = "hard"
GAME_SIDE_PREFIX = "luarules/configs/barb/stable/"
NEXT_ORDER_NAME = "next_order.json"
REACTIONS_NAME = "reactions.json"
FACTORY_COUNTS_NAME = "factory_counts.json"
BASE_NAME = "base.json"
MANIFEST_NAME = "reason8_build.json"
LIVE_STATE = "reason8/live_state.as"
REACTION_TABLE = "reason8/reaction_table.as"
NEXT_ORDER_TABLE = "reason8/next_order_table.as"
FACTORY_COUNTS = "reason8/factory_counts.txt"  # read by our library (ai/native/FactoryCounts.h)
POLICY = "reason8/policy.r8onnx"  # ONNX Runtime neural policy bundle
# in the limits-only build only: lets our library take BARb's AI option `cheating`
# (CHEATING_MARKER in ai/native/Governor.h); without it the library ignores the option
CHEATING_MARKER = "reason8/honours_cheating"
# around the AI options that only BARbLimited's menu has, in ai/Reason8/AIOptions.lua
LIMITS_ONLY_OPTIONS = ("\t-- BARbLimited only: begin\n", "\t-- BARbLimited only: end\n")
# the default of the AI option army_control in ai/Reason8/AIOptions.lua
ARMY_CONTROL_DEFAULT = re.compile(r"(key = 'army_control',[^{}]*?\bdef = )'barb'")
GENERAL_RETREAT_DEFAULT = re.compile(r"(key = 'general_retreat',[^{}]*?\bdef = )'learned'")
ARMY_MODEL = "reason8/army.r8army"  # the army model, read by our library (ADR 0006)
ARMY_GENERAL_MANIFEST = "manifest.json"
# the test vectors stay out of the AI folder: only the build's checks read them
ARMY_GENERAL_VECTORS = "vectors"
UNIFIED_PLAYER = "reason8/unified_player.json"  # its graph lies beside it, as the manifest names it
UNIFIED_PLAYER_SCHEMA = 1
ARMY_GENERAL = "reason8/army_general"  # the army's general (docs/reference/army-general-file.md)
ARMY_GENERAL_FORMAT = "reason8.army-general/3"
LIMITS_ONLY_NAME = "BARbLimited"
HEADLESS_NAMES = ("spring-headless", "spring-headless.exe")  # Linux, Windows

UNIT_NAME = re.compile(r"^[a-z0-9_]+$")
MAP_TEXT = re.compile(r"^[A-Za-z0-9 ._()\-]*$")  # map and position names, quoted as they are
ROLE_TEXT = re.compile(r"^[a-z/]*$")  # a position's role: front, front/tech, ...
#: The usual metal spots come from games of two teams of this many players.
TEAM_SIZE = 8


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ai_identity(ai_info: str) -> tuple[str, str]:
    """(short name, version) from the text of an AIInfo.lua."""
    try:
        info = parse_ai_info(ai_info, source="AIInfo.lua")
    except ValueError as error:
        raise SystemExit(str(error)) from error
    return info["shortName"], info["version"]


def profile_files(game_side: dict[str, bytes], profile: str) -> dict[str, bytes]:
    """The shared files and one profile's files out of the game's BARb folder."""
    kept = {}
    for name, content in game_side.items():
        parts = name.split("/")
        if parts[0] not in ("config", "script"):
            continue
        if len(parts) == 2 or parts[1] == profile:
            kept[name] = content
    return kept


def reaction_table(reactions: dict) -> str:
    """reactions.json (`reason8 bot export-reactions`) as the AngelScript tables of
    ``reaction.as``: the reaction delays (``"<kind> <until second> <quantiles>"``) and the
    mean units started per look (``"<kind> <mean>"``) of ADR 0004."""
    reaction_rows = [
        f'"{kind} {row["until_seconds"]} '
        + " ".join(str(value) for value in row["quantiles"])
        + '"'
        for kind, rows in sorted((reactions.get("reactions") or {}).items())
        for row in rows
        if kind.isalpha()
    ]
    reactions_text = (
        "const array<string> REACTIONS = {"
        + ",".join(f"\n\t{row}" for row in reaction_rows)
        + "\n};\n"
        if reaction_rows
        else "const array<string> REACTIONS;\n"
    )
    batch_rows = [
        f'"{kind} {float(size)}"'
        for kind, size in sorted((reactions.get("batches") or {}).items())
        if kind.isalpha()
    ]
    batches = (
        "const array<string> BATCHES = {" + ",".join(f"\n\t{row}" for row in batch_rows) + "\n};\n"
        if batch_rows
        else "const array<string> BATCHES;\n"
    )
    return (
        f"// Generated by `reason8 bot build` from ai/Reason8/{REACTIONS_NAME}. Do not edit.\n"
        "\n"
        "namespace Reason8 {\n"
        "\n"
        '// Reaction delays: "<kind> <until second> <quantiles of seconds>".\n'
        + reactions_text
        + '// Units started between two looks: "<kind> <mean>".\n'
        + batches
        + "\n}  // namespace Reason8\n"
    )


def position_roles(
    map_list: Mapping[str, MapMetadata], team_size: int = TEAM_SIZE
) -> dict[tuple[str, str], str]:
    """The role of each start position (front, tech, air, sea, or two of them) in a game of
    two teams of `team_size` on each map of the map list, as the decision table gives a
    player's position its role (`reason8.context.table`)."""
    roles = {}
    for map_name, metadata in map_list.items():
        layout = (
            metadata.start_positions.layout_for(2, team_size)
            if metadata.start_positions is not None
            else None
        )
        for side in layout.sides if layout is not None else ():
            for point in side:
                if point.role:
                    roles[map_name, point.id] = point.role
    return roles


def next_order_table(next_order: dict, roles: Mapping[tuple[str, str], str] | None = None) -> str:
    """next_order.json as the AngelScript table of ``next_order.as``: the usual metal spots
    with the role of their position for the model's inputs
    (``"<map>|<position>|<start x> <start z>|<x> <z> ...|<role>"``, the role empty when
    `roles` has none)."""
    spot_rows = []
    for row in next_order.get("metal_spots", []):
        for text in (row["map"], row["position"]):
            if not isinstance(text, str) or not MAP_TEXT.match(text):
                raise SystemExit(f"{NEXT_ORDER_NAME}: bad map or position {text!r}")
        role = (roles or {}).get((row["map"], row["position"]), "")
        if not ROLE_TEXT.match(role):
            raise SystemExit(f"bad role {role!r} of {row['map']} {row['position']}")
        start = " ".join(str(round(value)) for value in row["start"])
        spots = " ".join(f"{round(spot['x'])} {round(spot['z'])}" for spot in row["spots"])
        spot_rows.append(f'"{row["map"]}|{row["position"]}|{start}|{spots}|{role}"')

    def table(name: str, rows: list[str]) -> str:
        if not rows:
            return f"const array<string> {name};\n"
        return (
            f"const array<string> {name} = {{" + ",".join(f"\n\t{row}" for row in rows) + "\n};\n"
        )

    return (
        f"// Generated by `reason8 bot build` from ai/Reason8/{NEXT_ORDER_NAME}. Do not edit.\n"
        "\n"
        "namespace Reason8 {\n"
        "\n"
        "// Usual metal spots, in the order players take them, and the position's role:\n"
        '// "<map>|<position>|<start>|<x> <z> ...|<role>".\n'
        + table("USUAL_SPOTS", spot_rows)
        + "\n}  // namespace Reason8\n"
    )


def live_state_script(available: bool) -> str:
    """script/<profile>/reason8/live_state.as: the live state as the scripts read it.

    With our library the functions read the engine through the library's bindings
    (``ai/native/LiveState.h``); with the stock library, which has none, they say "unknown",
    so that the same scripts compile with either.
    """
    header = "// Generated by `reason8 bot build` for the library it installed. Do not edit.\n\n"
    if available:
        body = (
            "const bool LIVE_STATE = true;\n"
            "int FirstContactFrame() { return Reason8FirstContactFrame(); }\n"
            "bool ReactionDelays() { return Reason8ReactionDelays(); }\n"
            "bool ModelOrders() { return Reason8ModelOrders(); }\n"
            "IUnitTask@ GiveOrder(CCircuitUnit@ unit) { return Reason8GiveOrder(unit); }\n"
            "int OrderUnits(IUnitTask@ task) { return Reason8OrderUnits(task); }\n"
            "void UsualSpot(float x, float z) { Reason8UsualSpot(x, z); }\n"
            "void BarbOrdered(CCircuitUnit@ unit, IUnitTask@ task)\n"
            "{ Reason8BarbOrdered(unit, task); }\n"
            "void SetStart(const string& in position, const string& in role)\n"
            "{ Reason8SetStart(position, role); }\n"
            "void Seat(const string& in position, float x, float z, const string& in role)\n"
            "{ Reason8Seat(position, x, z, role); }\n"
            "bool ShouldRetreat(CCircuitUnit@ unit) { return Reason8ShouldRetreat(unit); }\n"
            "void LogStateEvent() { Reason8LogState(); }\n"
            "void LogWaitEvent(int unitId, int frames) { Reason8LogWait(unitId, frames); }\n"
            "void LogContactEvent() { Reason8LogContact(); }\n"
            "void LogStartEvent(float x, float z, int spots, int distance, int reach)\n"
            "{ Reason8LogStart(x, z, spots, distance, reach); }\n"
        )
    else:
        body = (
            "const bool LIVE_STATE = false;  // the engine's own library has no live state\n"
            "int FirstContactFrame() { return -1; }  // never: no contact without our library\n"
            "bool ReactionDelays() { return true; }  // the option is read by our library\n"
            "bool ModelOrders() { return false; }  // the model decides only with our library\n"
            "IUnitTask@ GiveOrder(CCircuitUnit@) { return null; }\n"
            "int OrderUnits(IUnitTask@) { return 1; }\n"
            "void UsualSpot(float, float) {}\n"
            "void BarbOrdered(CCircuitUnit@, IUnitTask@) {}\n"
            "void SetStart(const string& in, const string& in) {}\n"
            "void Seat(const string& in, float, float, const string& in) {}\n"
            "bool ShouldRetreat(CCircuitUnit@) { return false; }\n"
            "void LogStateEvent() {}  // the event file is our library's\n"
            "void LogWaitEvent(int, int) {}\n"
            "void LogContactEvent() {}\n"
            "void LogStartEvent(float, float, int, int, int) {}\n"
        )
    return header + "namespace Reason8 {\n\n" + body + "\n}  // namespace Reason8\n"


def read_optional(path: Path) -> dict:
    """A JSON file of ours, or an empty one when it is not there."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def file_sha256(path: Path) -> str | None:
    return sha256(path.read_bytes()) if path.is_file() else None


def ai_options(
    text: str, *, limits_only: bool, holds_general: bool, holds_retreat: bool = False
) -> str:
    """The AI's options: BARbLimited keeps the lines that only its menu has, Reason8 drops
    them. The general has the army by default in a build that holds one, and no other build
    asks for a general it does not hold. A general without the learned retreat's trees plays
    without them by default: asking for them would fail `reason8 bot check`."""
    if holds_general:
        text, changed = ARMY_CONTROL_DEFAULT.subn(r"\g<1>'general'", text)
        if changed != 1:
            raise SystemExit("AIOptions.lua has no army_control option with the default barb")
        if not holds_retreat:
            text, changed = GENERAL_RETREAT_DEFAULT.subn(r"\g<1>'off'", text)
            if changed != 1:
                raise SystemExit(
                    "AIOptions.lua has no general_retreat option with the default learned"
                )
    begin, end = LIMITS_ONLY_OPTIONS
    start, stop = text.find(begin), text.find(end)
    if start < 0 or stop < start:
        raise SystemExit("AIOptions.lua has no lines marked as BARbLimited's only")
    if limits_only:
        return text[:start] + text[start + len(begin) : stop] + text[stop + len(end) :]
    return text[:start] + text[stop + len(end) :]


def set_short_name(ai_info: str, short_name: str) -> str:
    """AIInfo.lua with another short name, and the same human readable name: the engine
    prefixes the AI's log lines with the name, so that `reason8 bot check` tells it apart
    from Reason8 in the log of a game with both."""
    if not UNIT_NAME.match(short_name.lower()):
        raise SystemExit(f"bad short name {short_name!r}")
    for key in ("shortName", "name"):
        ai_info = re.sub(
            rf"(key\s*=\s*'{key}'\s*,\s*value\s*=\s*')[^']+'",
            rf"\g<1>{short_name}'",
            ai_info,
        )
    return ai_info


def assemble(
    *,
    base_ai_dir: Path,
    game_side: dict[str, bytes],
    source_dir: Path,
    profile: str,
    allow_base_drift: bool = False,
    limits_only: bool = False,
    library: native.Library | None = None,
    short_name: str | None = None,
    roles: Mapping[tuple[str, str], str] | None = None,
    policy: Path | None = None,
    army_model: Path | None = None,
    army_general: Path | None = None,
    unified_player: Path | None = None,
) -> tuple[dict[str, bytes], dict]:
    """(files of the AI folder by relative path, facts about the build).

    With `limits_only` the AI is stock BARb's decisions under Reason8's human-like limits
    (ADR 0004), installed under the short name `LIMITS_ONLY_NAME`: the fair opponent for
    Reason8 (ADR 0003). It has no policy, so our library leaves every order to
    BARb. `library` replaces the engine's library (None keeps
    it); `short_name` installs the AI under another name. `roles` are the start positions'
    roles (`position_roles`), for the model's inputs; `policy` the neural policy's file,
    which our library plays (None only with `limits_only`). `army_model` is
    the army model's file, with which our library answers threats when a game sets
    `army_control=threats` (None: a game cannot ask for that). `army_general` holds the
    general and its retreat model, and has the army unless a game sets `army_control` (None:
    BARb's military manager has it). `unified_player` is the manifest of the network that
    plays the whole team, which needs no other model.
    """
    files: dict[str, bytes] = {}

    # 1. the engine's BARb: everything but its own identity, configs and scripts
    for path in sorted(base_ai_dir.iterdir()):
        if path.is_file() and path.name not in ("AIInfo.lua", "AIOptions.lua"):
            files[path.name] = path.read_bytes()
    library_files = sorted(files)
    if not library_files:
        raise SystemExit(f"no AI library in {base_ai_dir}")
    if library is not None and library.path is not None:
        name = native.LIBRARY_NAMES[library.platform]
        if name not in files:
            raise SystemExit(f"{base_ai_dir} has no {name} to replace")
        files[name] = library.path.read_bytes()
        if library.runtime_path is not None:
            files[library.runtime_path.name] = library.runtime_path.read_bytes()

    # 2. the game's BARb scripts and configs for the profile
    stock = profile_files(game_side, profile)
    if f"script/{profile}/main.as" not in stock:
        raise SystemExit(f"the game has no BARb profile {profile!r}")
    files.update(stock)

    # 3. ours on top
    base = json.loads((source_dir / BASE_NAME).read_text(encoding="utf-8"))
    replaced, drifted = [], []
    for path in sorted(source_dir.rglob("*")):
        name = path.relative_to(source_dir).as_posix()
        if not path.is_file() or name in (
            BASE_NAME,
            NEXT_ORDER_NAME,
            REACTIONS_NAME,
            FACTORY_COUNTS_NAME,
            CHEATING_MARKER,  # written by the limits-only build alone, never copied
        ):
            continue
        if name in stock:
            replaced.append(name)
            expected = base.get("replaced", {}).get(name)
            if expected != sha256(stock[name]):
                drifted.append(name)
        files[name] = path.read_bytes()
    if drifted and not allow_base_drift:
        raise SystemExit(
            "the game's BARb changed these files since our copies were made: "
            + ", ".join(drifted)
            + f". Carry the changes over and update {BASE_NAME} (or pass --allow-base-drift)."
        )
    general_files, general_facts = {}, None
    if army_general is not None and not limits_only:
        general_files, general_facts = army_general_files(army_general)
        files.update(general_files)
    files["AIOptions.lua"] = ai_options(
        files["AIOptions.lua"].decode("utf-8"),
        limits_only=limits_only,
        holds_general=general_facts is not None,
        holds_retreat=general_facts is not None
        and holds_learned_retreat(general_files[f"{ARMY_GENERAL}/{ARMY_GENERAL_MANIFEST}"]),
    ).encode("utf-8")
    if limits_only:
        short_name = short_name or LIMITS_ONLY_NAME
        files[CHEATING_MARKER] = b"BARbLimited: our library takes BARb's AI option cheating\n"
    if short_name:
        files["AIInfo.lua"] = set_short_name(
            files["AIInfo.lua"].decode("utf-8"), short_name
        ).encode("utf-8")
    reactions_path = source_dir / REACTIONS_NAME
    files[f"script/{profile}/{REACTION_TABLE}"] = reaction_table(
        read_optional(reactions_path)
    ).encode("utf-8")
    next_order_path = source_dir / NEXT_ORDER_NAME
    next_order = read_optional(next_order_path)
    files[f"script/{profile}/{NEXT_ORDER_TABLE}"] = next_order_table(next_order, roles).encode(
        "utf-8"
    )
    factory_counts_path = source_dir / FACTORY_COUNTS_NAME
    if not limits_only and factory_counts_path.is_file():
        files[FACTORY_COUNTS] = counts_text(read_optional(factory_counts_path)).encode("utf-8")
    if policy is None and unified_player is None and not limits_only:
        raise SystemExit("no policy: the bot is built from a policy file (or --limits-only)")
    policy_facts = None
    if policy is not None and not limits_only:
        content = policy.read_bytes()
        files[POLICY] = content
        policy_facts = {"name": policy.stem, "bytes": len(content), "sha256": sha256(content)}
    army_facts = None
    if army_model is not None and not limits_only:
        content = army_model.read_bytes()
        files[ARMY_MODEL] = content
        army_facts = {"name": army_model.stem, "bytes": len(content), "sha256": sha256(content)}
    unified_facts = None
    if unified_player is not None and not limits_only:
        unified_files, unified_facts = unified_player_files(unified_player)
        if taken := sorted(unified_files.keys() & files.keys()):
            raise SystemExit(f"{unified_player}: {', '.join(taken)} is another file of the AI")
        files.update(unified_files)
    live_state = library is not None and library.live_state
    files[f"script/{profile}/{LIVE_STATE}"] = live_state_script(live_state).encode("utf-8")

    short_name, version = ai_identity(files["AIInfo.lua"].decode("utf-8"))
    facts = {
        "short_name": short_name,
        "version": version,
        "profile": profile,
        "library": library.facts if library is not None else {"source": native.STOCK},
        "engine_files": library_files,
        "stock_files": len(stock),
        "replaced": replaced,
        "base_drift": drifted,
        "limits_only": limits_only,
        "reactions_sha256": file_sha256(reactions_path),
        "next_order_sha256": file_sha256(next_order_path),
        "factory_counts_sha256": file_sha256(factory_counts_path),
        # the neural policy, or None with --limits-only or the unified player alone
        "policy": policy_facts,
        # the army model for army_control=threats, or None
        "army_model": army_facts,
        # the army's general, or None
        "army_general": general_facts,
        # the network that plays the whole team, or None
        "unified_player": unified_facts,
        "usual_metal_spot_positions": len(next_order.get("metal_spots", [])),
        "positions_with_role": sum(
            (row["map"], row["position"]) in (roles or {})
            for row in next_order.get("metal_spots", [])
        ),
    }
    return files, facts


def army_general_files(directory: Path) -> tuple[dict[str, bytes], dict]:
    """Check the hashes of all files the general loads, including the retreat trees, and that a
    general that decides pushes is the one its manifest describes."""
    manifest_path = directory / ARMY_GENERAL_MANIFEST
    if not manifest_path.is_file():
        raise SystemExit(f"no army general at {directory}: {ARMY_GENERAL_MANIFEST} missing")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != ARMY_GENERAL_FORMAT:
        raise SystemExit(f"{manifest_path}: not {ARMY_GENERAL_FORMAT}")
    # The library reads the same field, and turns the general off in every game.
    settings = manifest.get("settings") or {}
    if "last_frame" not in settings:
        raise SystemExit(
            f"{manifest_path}: does not say whether it was trained on whole games "
            "(settings.last_frame is missing), which the library refuses to play"
        )
    if settings["last_frame"] is not None:
        raise SystemExit(
            f"{manifest_path}: trained on part of the game only (settings.last_frame is not "
            "null), which the library refuses to play"
        )
    for required in ("general", "unit_classes", "maps"):
        entry = manifest.get(required)
        if not isinstance(entry, Mapping) or "file" not in entry or "sha256" not in entry:
            raise SystemExit(f"{manifest_path}: missing required section {required}")
    files = {f"{ARMY_GENERAL}/{ARMY_GENERAL_MANIFEST}": manifest_bytes}
    listed = {
        ARMY_GENERAL_MANIFEST: {"bytes": len(manifest_bytes), "sha256": sha256(manifest_bytes)}
    }
    for entry in model_files(manifest):
        name = entry["file"]
        if not isinstance(name, str) or not name or Path(name).name != name or name in listed:
            raise SystemExit(f"{manifest_path}: invalid or duplicate model file {name}")
        target = directory / name
        if not target.is_file():
            raise SystemExit(f"{manifest_path}: missing model file {name}")
        content = target.read_bytes()
        if sha256(content) != entry["sha256"]:
            raise SystemExit(f"{target}: SHA-256 differs from the manifest")
        files[f"{ARMY_GENERAL}/{name}"] = content
        listed[name] = {"bytes": len(content), "sha256": entry["sha256"]}
    if "push" in manifest:
        from reason8.army import general_push

        try:
            general_push.check_bundle(directory)
        except ValueError as error:
            raise SystemExit(f"{directory}: {error}") from error
    return files, {"name": directory.name, "format": ARMY_GENERAL_FORMAT, "files": listed}


def unified_player_files(manifest_path: Path) -> tuple[dict[str, bytes], dict]:
    """The unified player's manifest and the graph it names beside it, checked by its hash.
    The library reads the rest of the manifest and refuses what it cannot play."""
    if not manifest_path.is_file():
        raise SystemExit(f"no unified player at {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
    except ValueError as error:
        raise SystemExit(f"{manifest_path}: no JSON: {error}") from error
    if not isinstance(manifest, Mapping):
        raise SystemExit(f"{manifest_path}: no JSON object")
    version = manifest.get("schema_version")
    if type(version) is not int or version != UNIFIED_PLAYER_SCHEMA:
        raise SystemExit(
            f"{manifest_path}: schema_version {version!r}, not {UNIFIED_PLAYER_SCHEMA}"
        )
    texts = {key: manifest.get(key) for key in ("tag", "onnx_file", "onnx_sha256")}
    if missing := [key for key, text in texts.items() if not isinstance(text, str) or not text]:
        raise SystemExit(f"{manifest_path}: {', '.join(missing)} is no text")
    name = texts["onnx_file"]
    if PurePosixPath(name).name != name or PureWindowsPath(name).name != name:
        raise SystemExit(f"{manifest_path}: onnx_file {name!r} is not a file beside it")
    installed = f"{PurePosixPath(UNIFIED_PLAYER).parent}/{name}"
    if installed == UNIFIED_PLAYER:
        raise SystemExit(f"{manifest_path}: onnx_file {name!r} is the manifest's own name")
    graph_path = manifest_path.parent / name
    if not graph_path.is_file():
        raise SystemExit(f"{manifest_path}: missing model file {name}")
    graph = graph_path.read_bytes()
    if sha256(graph) != texts["onnx_sha256"]:
        raise SystemExit(f"{graph_path}: SHA-256 differs from the manifest")
    files = {UNIFIED_PLAYER: manifest_bytes, installed: graph}
    listed = {
        PurePosixPath(path).name: {"bytes": len(content), "sha256": sha256(content)}
        for path, content in files.items()
    }
    return files, {"name": texts["tag"], "files": listed}


def holds_learned_retreat(manifest: bytes) -> bool:
    """Whether the general's manifest names the learned retreat's trees and units."""
    return {"trees", "units"} <= json.loads(manifest).get("retreat", {}).keys()


def model_files(manifest: Mapping, key: str = "") -> list[Mapping]:
    """Every entry of the manifest that names a file with its hash, but the vectors'."""
    if key == ARMY_GENERAL_VECTORS:
        return []
    found = [manifest] if "file" in manifest and "sha256" in manifest else []
    for name, value in manifest.items():
        if isinstance(value, Mapping):
            found += model_files(value, name)
    return found


def find_policy(choice: str | None) -> Path:
    """The neural policy to install: a file, or a name in the data directory's models/
    (``my_policy`` finds ``models/my_policy.r8onnx``).
    The policy, the default one too, must exist: a bot without it does not play."""
    choice = choice or load_shipped_models().policy
    path = Path(choice)
    if path.suffix != POLICY_SUFFIX:
        path = data_dir() / "models" / f"{choice}{POLICY_SUFFIX}"
    if path.is_file():
        return path.resolve()
    raise SystemExit(f"no policy at {path}: the bot is built from a policy file")


def find_army_model(choice: str | None) -> Path | None:
    """The army model to install: a file, or a name in the data directory's models/
    (``army_v6`` finds ``models/army_v6.r8army``). None when the choice is
    `NO_MODEL`."""
    choice = choice or load_shipped_models().army_model
    if choice == NO_MODEL:
        return None
    path = Path(choice)
    if path.suffix != ARMY_MODEL_SUFFIX:
        path = data_dir() / "models" / f"{choice}{ARMY_MODEL_SUFFIX}"
    if path.is_file():
        return path.resolve()
    raise SystemExit(f"no army model at {path}")


def find_army_general(choice: str | None) -> Path | None:
    """The army's general to install: a folder, or a name in the data directory's models/
    (``army_general_v4`` finds ``models/army_general_v4/``). None when the choice is
    `NO_MODEL`."""
    if choice is None:
        choice = _shipped_general_choice(load_shipped_models().army_general)
    if choice == NO_MODEL:
        return None
    path = Path(choice)
    if not path.is_dir():
        path = data_dir() / "models" / choice
    if (path / ARMY_GENERAL_MANIFEST).is_file():
        return path.resolve()
    raise SystemExit(f"no army general at {path}")


def _shipped_general_choice(name: str) -> str:
    # Only an explicit --army-general may select a folder in the working directory.
    if name == NO_MODEL:
        return NO_MODEL
    return str((data_dir() / "models" / name).absolute())


def build(args: argparse.Namespace) -> dict:
    data_dir = Path(args.data_dir).resolve()
    engine_dir = find_engine(data_dir, args.engine)
    package = find_game_package(data_dir, args.game)
    library = native.find_library(
        args.library,
        engine_dir,
        cache_dir=Path(args.library_cache).resolve() if args.library_cache else None,
        engine_commit=args.engine_commit,
    )
    # The unified player needs no other model: with it only the ones that were named go in.
    installs_others = args.unified_player is None
    policy = army_model = army_general = None
    if not args.limits_only:
        if args.policy or installs_others:
            policy = find_policy(args.policy)
        if args.army_model or installs_others:
            army_model = find_army_model(args.army_model)
        if args.army_general or installs_others:
            army_general = find_army_general(args.army_general)
    files, facts = assemble(
        base_ai_dir=engine_dir / BASE_AI,
        game_side=read_package(data_dir, package, GAME_SIDE_PREFIX),
        source_dir=Path(args.source).resolve(),
        profile=PROFILE,
        allow_base_drift=args.allow_base_drift,
        limits_only=args.limits_only,
        library=library,
        short_name=args.short_name,
        roles=position_roles(load_map_list()),
        policy=policy,
        army_model=army_model,
        army_general=army_general,
        unified_player=Path(args.unified_player).resolve() if args.unified_player else None,
    )
    facts = {"engine": engine_dir.name, "game": args.game, **facts}

    if args.engine_copy:
        engine_copy = Path(args.engine_copy).resolve()
        if not any((engine_copy / name).is_file() for name in HEADLESS_NAMES):
            shutil.copytree(engine_dir, engine_copy, symlinks=True, dirs_exist_ok=True)
        skirmish_dir = engine_copy / "AI" / "Skirmish"
        facts["engine_dir"] = str(engine_copy)
    else:
        skirmish_dir = Path(args.skirmish_dir).resolve()
    ai_dir = skirmish_dir / facts["short_name"] / facts["version"]
    if ai_dir.exists():
        shutil.rmtree(ai_dir)
    files[MANIFEST_NAME] = (json.dumps(facts, indent=1) + "\n").encode("utf-8")
    for name, content in files.items():
        path = ai_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    facts["ai_dir"] = str(ai_dir)
    return facts


def add_arguments(parser: argparse.ArgumentParser) -> None:
    models = load_shipped_models()
    parser.add_argument(
        "--data-dir", required=True, help="content dir: engine/ pool/ packages/ rapid/"
    )
    parser.add_argument("--game", required=True, help="installed game version, by name")
    parser.add_argument("--engine", help="engine version (default: the newest)")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="our AI files")
    parser.add_argument(
        "--limits-only",
        action="store_true",
        help=f"build {LIMITS_ONLY_NAME}: BARb's decisions under Reason8's limits, no model",
    )
    parser.add_argument(
        "--library",
        default=native.BUILD,
        help="BARb's library: 'build' (ours, built or taken from the cache for the engine's "
        "tag and platform, Linux or Windows), 'stock' (the engine's own) or the folder of a "
        "build.sh build (or the library in it)",
    )
    parser.add_argument(
        "--library-cache", help="where 'build' keeps its builds (default: <data dir>/native)"
    )
    parser.add_argument(
        "--engine-commit",
        help="commit of the engine's tag, for an engine build.sh has no commit for",
    )
    parser.add_argument("--short-name", help="install the AI under this short name")
    parser.add_argument(
        "--policy",
        help="the neural policy the bot plays, required: a name in <data dir>/models/ "
        f"(default {models.policy}) or a .r8onnx file, written by `reason8 policy "
        "export` (--limits-only and --unified-player need none)",
    )
    parser.add_argument(
        "--army-model",
        help="the army model, which answers threats with the army: a name in "
        "<data dir>/models/ (army_v6 finds its .r8army file) or a .r8army file; "
        f"'{NO_MODEL}' disables it (default '{models.army_model}')",
    )
    parser.add_argument(
        "--army-general",
        help="the army's general: a name in <data dir>/models/ (army_general_v4 finds its "
        "folder) or a folder written by `python -m tools.export_army_general`; "
        f"'{NO_MODEL}' disables it (default '{models.army_general}')",
    )
    parser.add_argument(
        "--unified-player",
        metavar="MANIFEST",
        help="the network that plays the whole team: its manifest (.json), with the ONNX "
        "graph it names beside it. Installs --policy, --army-model and --army-general only "
        "when they are given",
    )
    parser.add_argument(
        "--allow-base-drift",
        action="store_true",
        help="build even when the game's BARb scripts differ from the ones ours replace",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--engine-copy", help="copy the engine here (once) and install the AI into the copy"
    )
    target.add_argument("--skirmish-dir", help="an AI/Skirmish folder to install the AI into")


def run(args: argparse.Namespace) -> int:
    print(json.dumps(build(args), indent=1))
    return 0
