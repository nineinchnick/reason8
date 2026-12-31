"""Tests for `reason8 bot build` and the files in ai/Reason8 (no engine needed)."""

import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from reason8 import cli
from reason8.bot import build, shipped_models
from reason8.bot import library as native
from reason8.game import maps
from reason8.game import package as game_package
from reason8.openings import contact
from reason8.paths import REPO_ROOT

SOURCE = REPO_ROOT / "ai" / "Reason8"
UNIFIED_PLAYER = REPO_ROOT / "tests" / "models" / "unified_player"


def test_ai_identity_of_our_ai():
    # the AI interface version in the same file must not be mistaken for the AI's
    assert build.ai_identity((SOURCE / "AIInfo.lua").read_text(encoding="utf-8")) == (
        "Reason8",
        "0.1",
    )


def test_ai_identity_needs_both_keys():
    with pytest.raises(SystemExit):
        build.ai_identity("return { { key = 'shortName', value = 'X' } }")
    with pytest.raises(SystemExit, match="duplicate"):
        build.ai_identity(
            "return { { key = 'shortName', value = 'X' }, "
            "{ key = 'version', value = '1' }, { key = 'version', value = '2' } }"
        )
    with pytest.raises(SystemExit, match="non-empty 'shortName'"):
        build.ai_identity(
            "return { { key = 'shortName', value = '' }, { key = 'version', value = '1' } }"
        )


def write_rapid_package(data_dir: Path, game: str, files: dict[str, bytes]) -> None:
    """A fake installed game: rapid index, package and pool, in the engine's layout."""
    package_hash = "0123456789abcdef0123456789abcdef"
    index = b""
    for name, content in files.items():
        digest = hashlib.md5(content).digest()
        encoded_name = name.encode()
        index += bytes([len(encoded_name)]) + encoded_name + digest
        index += struct.pack(">II", 0, len(content))
        pooled = data_dir / "pool" / digest.hex()[:2] / f"{digest.hex()[2:]}.gz"
        pooled.parent.mkdir(parents=True, exist_ok=True)
        pooled.write_bytes(gzip.compress(content))
    (data_dir / "packages").mkdir(parents=True)
    (data_dir / "packages" / f"{package_hash}.sdp").write_bytes(gzip.compress(index))
    versions = data_dir / "rapid" / "host" / "byar" / "versions.gz"
    versions.parent.mkdir(parents=True)
    lines = f"byar:test,ffff,,Other Game 1\nbyar:test,{package_hash},,{game}\n"
    versions.write_bytes(gzip.compress(lines.encode()))


GAME_FILES = {
    "luarules/configs/barb/stable/script/define.as": b"// define\n",
    "luarules/configs/barb/stable/script/hard/main.as": b"// hard main\n",
    "luarules/configs/barb/stable/script/hard/manager/factory.as": b"// stock factory\n",
    "luarules/configs/barb/stable/script/easy/main.as": b"// easy main\n",
    "luarules/configs/barb/stable/config/behaviour.json": b"{}\n",
    "luarules/configs/barb/stable/config/hard/behaviour.json": b"{}\n",
    "units/armcom.lua": b"return {}\n",
}


def test_read_installed_game(tmp_path):
    write_rapid_package(tmp_path, "Some Game test-1", GAME_FILES)
    package = game_package.find_game_package(tmp_path, "Some Game test-1")
    game_side = game_package.read_package(tmp_path, package, build.GAME_SIDE_PREFIX)
    assert game_side["script/hard/main.as"] == b"// hard main\n"
    assert "units/armcom.lua" not in game_side and len(game_side) == 6
    assert sorted(build.profile_files(game_side, "hard")) == [
        "config/behaviour.json",
        "config/hard/behaviour.json",
        "script/define.as",
        "script/hard/main.as",
        "script/hard/manager/factory.as",
    ]


def test_game_not_installed(tmp_path):
    write_rapid_package(tmp_path, "Some Game test-1", GAME_FILES)
    with pytest.raises(SystemExit):
        game_package.find_game_package(tmp_path, "Some Game test-2")


def make_inputs(tmp_path: Path, stock_factory_hash: str) -> dict:
    """Arguments for build.assemble(): a fake engine BARb, game files and our source."""
    base_ai_dir = tmp_path / "BARb" / "stable"
    base_ai_dir.mkdir(parents=True)
    (base_ai_dir / "libSkirmishAI.so").write_bytes(b"library")
    (base_ai_dir / "AIInfo.lua").write_text("stock info")
    (base_ai_dir / "config").mkdir()
    source_dir = tmp_path / "source"
    (source_dir / "script" / "hard" / "manager").mkdir(parents=True)
    (source_dir / "AIInfo.lua").write_bytes((SOURCE / "AIInfo.lua").read_bytes())
    (source_dir / "AIOptions.lua").write_bytes((SOURCE / "AIOptions.lua").read_bytes())
    (source_dir / "script" / "hard" / "manager" / "factory.as").write_text("// ours\n")
    replaced = {"script/hard/manager/factory.as": stock_factory_hash}
    (source_dir / "base.json").write_text(json.dumps({"replaced": replaced}))
    prefix = build.GAME_SIDE_PREFIX
    game_side = {
        name.removeprefix(prefix): content
        for name, content in GAME_FILES.items()
        if name.startswith(prefix)
    }
    policy = tmp_path / "neural_policy_v9.r8onnx"  # a fixture: the library reads none here
    policy.write_bytes(b"R8ONNX01")
    return {
        "base_ai_dir": base_ai_dir,
        "game_side": game_side,
        "source_dir": source_dir,
        "profile": "hard",
        "policy": policy,
    }


def test_assemble(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash))
    assert files["libSkirmishAI.so"] == b"library"
    assert files["AIInfo.lua"] == (SOURCE / "AIInfo.lua").read_bytes()  # ours, not stock
    assert files["script/hard/manager/factory.as"] == b"// ours\n"
    assert files["script/hard/main.as"] == b"// hard main\n"
    assert "script/hard/reason8/opening_table.as" not in files
    assert b"REACTIONS" in files["script/hard/reason8/reaction_table.as"]
    assert "script/easy/main.as" not in files
    assert "base.json" not in files
    assert facts["short_name"] == "Reason8" and facts["version"] == "0.1"
    assert facts["library"] == {"source": "stock"}
    assert facts["engine_files"] == ["libSkirmishAI.so"]
    live_state = files["script/hard/reason8/live_state.as"].decode()
    assert "const bool LIVE_STATE = false;" in live_state
    assert "Reason8FirstContactFrame" not in live_state  # the stock library has no such binding
    assert facts["replaced"] == ["script/hard/manager/factory.as"]
    assert facts["base_drift"] == []


def test_assemble_limits_only(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash), limits_only=True)
    assert facts["short_name"] == build.LIMITS_ONLY_NAME and facts["limits_only"]
    # without a policy in the AI's folder our library leaves every order to BARb
    assert "reason8/policy.r8onnx" not in files and facts["policy"] is None
    inputs = make_inputs(tmp_path / "without_policy", stock_hash)
    _, facts = build.assemble(**(inputs | {"policy": None}), limits_only=True)
    assert facts["policy"] is None


@pytest.mark.parametrize("short_name", [None, "Custom"])
def test_only_the_limits_only_build_offers_and_takes_cheating(tmp_path, short_name):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    reason8, _ = build.assemble(
        **make_inputs(tmp_path / "reason8", stock_hash), short_name=short_name
    )
    limited, _ = build.assemble(
        **make_inputs(tmp_path / "limited", stock_hash), short_name=short_name, limits_only=True
    )
    # Reason8 sees only what its team sees (ADR 0004); BARbLimited plays as BARb plays
    assert "key = 'cheating'" not in reason8["AIOptions.lua"].decode()
    assert "key = 'cheating'" in limited["AIOptions.lua"].decode()
    for options in (reason8["AIOptions.lua"], limited["AIOptions.lua"]):
        assert b"BARbLimited only:" not in options and b"key = 'command_budget'" in options
    assert build.CHEATING_MARKER not in reason8
    assert limited[build.CHEATING_MARKER].strip()  # the library takes an empty marker for none


def test_a_marker_in_the_source_reaches_no_reason8_build(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    marker = inputs["source_dir"] / build.CHEATING_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(b"left over\n")
    reason8, _ = build.assemble(**inputs)
    limited, _ = build.assemble(**inputs, limits_only=True)
    assert build.CHEATING_MARKER not in reason8
    assert limited[build.CHEATING_MARKER] != b"left over\n"  # written afresh


def test_the_library_and_the_build_name_one_cheating_marker():
    governor = (Path(__file__).parents[2] / "ai" / "native" / "Governor.h").read_text()
    assert f'CHEATING_MARKER = "{build.CHEATING_MARKER}";' in governor


def test_barb_takes_cheating_from_the_library_alone():
    """The patch sets BARb's flag from `CheatingOn` and nothing else: a dropped or a
    reversed call would leave the option to BARb, whose flag the native test cannot see.
    The line's exact spelling is pinned on purpose. Should BARb's source change so that
    the patch no longer applies, `ai/native/build.sh` stops: `patch` fails under
    `set -e`, and every build applies it again until `reason8::CheatingOn` is in."""
    native_dir = Path(__file__).parents[2] / "ai" / "native"
    patch = (native_dir / "Cheating.patch").read_text()
    added = [line[1:].strip() for line in patch.splitlines() if line.startswith("+\t")]
    assert added == [
        "isCheating = reason8::CheatingOn(skirmishAIId, StringToBool(value));  // Reason8"
    ]
    assert (
        'patch -s -d "$barb" -p1 <"$here/Cheating.patch"' in (native_dir / "build.sh").read_text()
    )


def test_barb_lists_the_sides_new_frames_but_gives_them_no_influence():
    """BARb keeps the ground around allied structures free from its list of friendly units, and
    its influence map counts each unit of the list at full power. The native test covers which
    frames the library gives and names, not that BARb asks for them."""
    native_dir = Path(__file__).parents[2] / "ai" / "native"
    patch = (native_dir / "FriendlyFrames.patch").read_text()
    influence = patch.index("+++ b/src/circuit/map/InfluenceMap.cpp")
    allies = patch.index("+++ b/src/circuit/unit/ally/AllyTeam.cpp")
    assert influence < allies
    skip = (
        "+\t\tif (reason8::NextOrderAddedFrame(circuit->GetSkirmishAIId(), u->GetId())) {"
        "  // Reason8\n+\t\t\tcontinue;\n+\t\t}\n \t\tif (u->GetCircuitDef()->IsAttacker()) {\n"
    )
    assert skip in patch[influence:allies]
    added = "+\tfor (const int unitId : reason8::NextOrderFriendlyFrames(skirmishAIId)) {"
    assert added in patch[allies:]
    build_script = (native_dir / "build.sh").read_text()
    command = '"$here/patch_barb.sh" "$barb" "$barb_commit" "$here/FriendlyFrames.patch"'
    assert command in build_script
    assert 'barb_commit=$(git -C recoil rev-parse "$commit:AI/Skirmish/BARb")' in build_script


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("git", "patch", "rsync")),
    reason="needs git, patch and rsync",
)
def test_a_patch_goes_on_the_pinned_source_whatever_the_checkout_holds(tmp_path):
    barb = tmp_path / "barb"
    source = barb / "src" / "Unit.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("one\ntwo\nthree\n")

    def git(*arguments: str) -> str:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.org"]
        command = ["git", "-C", str(barb), *identity, *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("add", "src/Unit.cpp")
    git("commit", "-q", "-m", "pinned")
    pinned = git("rev-parse", "HEAD")
    patch = tmp_path / "Ours.patch"
    script = Path(__file__).parents[2] / "ai" / "native" / "patch_barb.sh"

    def build_with(lines: str, count: int) -> str:
        patch.write_text(
            "--- a/src/Unit.cpp\n+++ b/src/Unit.cpp\n"
            f"@@ -1,3 +1,{3 + count} @@\n one\n{lines} two\n three\n"
        )
        subprocess.run([str(script), str(barb), pinned, str(patch)], check=True)
        return source.read_text()

    both = "one\nours();\nold();\ntwo\nthree\n"
    assert build_with("+ours();\n+old();\n", 2) == both
    os.utime(source, (1000, 1000))
    assert build_with("+ours();\n+old();\n", 2) == both
    assert source.stat().st_mtime == 1000  # Ninja has nothing to compile
    # what stays of the old patch would pass for the new one
    ours = "one\nours();\ntwo\nthree\n"
    assert build_with("+ours();\n", 1) == ours
    assert source.stat().st_mtime > 1000

    source.write_text("one\ntwo\nthree\nstaged();\n")
    git("add", "src/Unit.cpp")
    assert build_with("+ours();\n", 1) == ours
    git("commit", "-q", "-m", "another version of BARb")
    assert build_with("+ours();\n", 1) == ours


def test_ai_options_need_the_limits_only_markers():
    with pytest.raises(SystemExit, match="BARbLimited's only"):
        build.ai_options("local options = {}\n", limits_only=False, holds_general=False)


def option_default(files: dict[str, bytes], key: str) -> str:
    options = files["AIOptions.lua"].decode()
    return re.search(rf"key = '{key}',[^{{}}]*?\bdef = '([^']+)'", options)[1]


def test_only_a_build_with_a_general_gives_it_the_army_by_default(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    general = REPO_ROOT / "tests" / "models" / "army_general"
    with_general, _ = build.assemble(**inputs, army_general=general)
    assert option_default(with_general, "army_control") == "general"
    without, _ = build.assemble(**inputs)
    assert option_default(without, "army_control") == "barb"
    # BARbLimited is BARb's own play, also when a general is named
    limited, _ = build.assemble(**inputs, army_general=general, limits_only=True)
    assert option_default(limited, "army_control") == "barb"


def test_a_general_without_retreat_trees_does_not_ask_for_them(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    general = tmp_path / "general"
    shutil.copytree(REPO_ROOT / "tests" / "models" / "army_general", general)
    without_trees, _ = build.assemble(**inputs, army_general=general)
    assert option_default(without_trees, "general_retreat") == "off"

    manifest = json.loads((general / "manifest.json").read_text())
    manifest["retreat"] = {"cut": 0.8}
    for part in ("trees", "units"):
        (general / f"retreat_{part}.json").write_bytes(b"{}")
        manifest["retreat"][part] = {
            "file": f"retreat_{part}.json",
            "sha256": hashlib.sha256(b"{}").hexdigest(),
        }
    (general / "manifest.json").write_text(json.dumps(manifest))
    with_trees, _ = build.assemble(**inputs, army_general=general)
    assert option_default(with_trees, "general_retreat") == "learned"


@pytest.mark.parametrize(
    ("option", "default"), [("army_control", "barb"), ("general_retreat", "learned")]
)
def test_a_general_needs_the_options_that_let_it_play(option, default):
    text = (SOURCE / "AIOptions.lua").read_text()
    options = re.sub(rf"(key = '{option}',[^{{}}]*?\bdef = )'{default}'", r"\1'other'", text)
    assert options != text
    with pytest.raises(SystemExit, match=option):
        build.ai_options(options, limits_only=False, holds_general=True)


def test_assemble_stops_when_the_stock_script_changed(tmp_path):
    inputs = make_inputs(tmp_path, "0" * 64)
    with pytest.raises(SystemExit, match="factory.as"):
        build.assemble(**inputs)
    _, facts = build.assemble(**inputs, allow_base_drift=True)
    assert facts["base_drift"] == ["script/hard/manager/factory.as"]


def test_assemble_unknown_profile(tmp_path):
    inputs = make_inputs(tmp_path, "0" * 64) | {"profile": "medium"}
    with pytest.raises(SystemExit, match="medium"):
        build.assemble(**inputs)


def test_replaced_scripts_are_listed_with_their_base():
    base = json.loads((SOURCE / "base.json").read_text(encoding="utf-8"))
    for name, digest in base["replaced"].items():
        assert (SOURCE / name).is_file()
        assert len(digest) == 64
        assert "Reason8:" in (SOURCE / name).read_text(encoding="utf-8")


def test_reaction_table():
    reactions = {"builder": [{"until_seconds": 180, "answered": 0.9, "quantiles": [1.0, 2.5]}]}
    table = build.reaction_table({"reactions": reactions, "batches": {"factory": 2.5}})
    assert '\t"builder 180 1.0 2.5"\n};' in table
    assert '\t"factory 2.5"\n};' in table
    empty = build.reaction_table({})
    assert "const array<string> REACTIONS;" in empty and "const array<string> BATCHES;" in empty


def test_exported_reactions_build():
    reactions = json.loads((SOURCE / "reactions.json").read_text(encoding="utf-8"))
    table = build.reaction_table(reactions)
    for kind in ("factory", "commander", "builder", "turret"):
        # a row per phase, and the batch
        assert table.count(f'"{kind} ') == len(reactions["reactions"][kind]) + 1 > 1


def test_assemble_with_our_library(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    ours = tmp_path / "ours.so"
    ours.write_bytes(b"our library")
    library = native.Library(ours, {"source": "build", "engine_tag": "2026.09.03"})
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash), library=library)
    assert files["libSkirmishAI.so"] == b"our library"
    assert facts["library"]["source"] == "build"
    live_state = files["script/hard/reason8/live_state.as"].decode()
    assert "const bool LIVE_STATE = true;" in live_state
    for binding in ("Reason8FirstContactFrame", "Reason8ReactionDelays", "Reason8LogState"):
        assert binding + "(" in live_state


def test_assemble_with_our_library_for_windows(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    (inputs["base_ai_dir"] / "libSkirmishAI.so").rename(inputs["base_ai_dir"] / "SkirmishAI.dll")
    ours = tmp_path / "SkirmishAI.dll"
    ours.write_bytes(b"our dll")
    library = native.Library(ours, {"source": "build", "platform": "windows"}, native.WINDOWS)
    files, facts = build.assemble(**inputs, library=library)
    assert files["SkirmishAI.dll"] == b"our dll" and "libSkirmishAI.so" not in files
    assert facts["engine_files"] == ["SkirmishAI.dll"]


def test_a_linux_library_does_not_go_into_a_windows_engine(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    (inputs["base_ai_dir"] / "libSkirmishAI.so").rename(inputs["base_ai_dir"] / "SkirmishAI.dll")
    ours = tmp_path / "libSkirmishAI.so"
    ours.write_bytes(b"our library")
    with pytest.raises(SystemExit, match="no libSkirmishAI.so to replace"):
        build.assemble(**inputs, library=native.Library(ours, {"source": "build"}))


def test_live_state_scripts_declare_the_same_functions():
    def declarations(script: str) -> list[str]:
        return re.findall(r"^((?:float|int|string|bool|void|IUnitTask@) \w+)\(", script, re.M)

    ours = build.live_state_script(True)
    stock = build.live_state_script(False)
    assert ours.count("{") == ours.count("}") and stock.count("{") == stock.count("}")
    assert declarations(ours) == declarations(stock) and len(declarations(ours)) == 14


def test_library_bindings_are_those_the_scripts_call():
    registered = set()
    for name in ("LiveState.cpp", "NextOrder.cpp"):
        source = (REPO_ROOT / "ai" / "native" / name).read_text(encoding="utf-8")
        registered |= set(re.findall(r'"[\w@+]+ (Reason8\w+)\([^"]*\)"\s*,\s*asMETHOD\(', source))
    called = set(re.findall(r"(Reason8\w+)\(", build.live_state_script(True)))
    assert called == registered and "Reason8GiveOrder" in called


NEXT_ORDER = {
    "metal_spots": [
        {
            "map": "Some Map v1",
            "position": "P1",
            "start": [100.4, 200],
            "openings": 50,
            "spots": [{"x": 1, "z": 2, "share": 0.9, "median_rank": 1.0}],
        }
    ],
    "tasks": {"armmex": "mex", "armwin": "energy"},
}


def test_next_order_table():
    table = build.next_order_table(NEXT_ORDER)
    assert '\t"Some Map v1|P1|100 200|1 2|"\n};' in table
    with_role = build.next_order_table(NEXT_ORDER, {("Some Map v1", "P1"): "front/tech"})
    assert '\t"Some Map v1|P1|100 200|1 2|front/tech"\n};' in with_role
    assert "BUILD_TASKS" not in table  # the library tells structures apart itself
    assert "const array<string> USUAL_SPOTS;" in build.next_order_table({})


def test_next_order_table_rejects_bad_input():
    bad_map = {"metal_spots": [{**NEXT_ORDER["metal_spots"][0], "map": 'a"b'}]}
    with pytest.raises(SystemExit, match="bad map"):
        build.next_order_table(bad_map)
    with pytest.raises(SystemExit, match="bad role"):
        build.next_order_table(NEXT_ORDER, {("Some Map v1", "P1"): "front|x"})


def test_position_roles():
    front = maps.SpawnPoint(id="1", x=0, z=0, role="front")
    opponent = maps.SpawnPoint(id="2", x=9, z=9, role="front")
    tech = maps.SpawnPoint(id="1", x=0, z=0, role="tech")
    unassigned = maps.SpawnPoint(id="3", x=1, z=1, role=None)
    layouts = (
        maps.Layout(2, 1, ((front,), (opponent,))),
        maps.Layout(2, 8, ((tech, unassigned),)),
    )
    map_list = {
        "Some Map v1": maps.MapMetadata(maps.StartPositions(layouts), None, {}),
        "No Positions v1": maps.MapMetadata(None, None, {}),
    }
    assert build.position_roles(map_list) == {("Some Map v1", "1"): "tech"}


def test_exported_next_order_files_build():
    next_order = json.loads((SOURCE / "next_order.json").read_text(encoding="utf-8"))
    assert "USUAL_SPOTS = {" in build.next_order_table(next_order)


def test_assemble_with_next_order_files(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    (inputs["source_dir"] / "next_order.json").write_text(json.dumps(NEXT_ORDER))
    files, facts = build.assemble(**inputs)
    assert "next_order.json" not in files
    assert "reactions.json" not in files
    assert b"Some Map v1|P1" in files["script/hard/reason8/next_order_table.as"]
    assert facts["usual_metal_spot_positions"] == 1
    _, without = build.assemble(**make_inputs(tmp_path / "other", stock_hash))
    assert without["next_order_sha256"] is None


def test_assemble_with_factory_counts(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    counts = {"phases_until_seconds": [300, 600], "units_per_order": {"armpw": [2.0, 6.04]}}
    (inputs["source_dir"] / "factory_counts.json").write_text(json.dumps(counts))
    files, facts = build.assemble(**inputs)
    assert "factory_counts.json" not in files
    assert files["reason8/factory_counts.txt"].endswith(b"phases 300 600\narmpw 2.0 6.04\n")
    assert facts["factory_counts_sha256"] is not None
    limited, _ = build.assemble(**inputs, limits_only=True)
    assert "reason8/factory_counts.txt" not in limited  # BARb decides: no factory orders of ours


def test_assemble_with_a_policy(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path / "ai", stock_hash)
    files, facts = build.assemble(**inputs)
    assert files["reason8/policy.r8onnx"] == b"R8ONNX01"
    assert facts["policy"] == {
        "name": "neural_policy_v9",
        "bytes": len(b"R8ONNX01"),
        "sha256": hashlib.sha256(b"R8ONNX01").hexdigest(),
    }
    files, facts = build.assemble(**make_inputs(tmp_path / "limits", stock_hash), limits_only=True)
    assert "reason8/policy.r8onnx" not in files and facts["policy"] is None
    with pytest.raises(SystemExit, match="no policy"):  # a bot without it does not play
        build.assemble(**(make_inputs(tmp_path / "none", stock_hash) | {"policy": None}))


def test_build_uses_shipped_models_outside_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    models = shipped_models.load_shipped_models()
    policy = tmp_path / "models" / f"{models.policy}.r8onnx"
    policy.parent.mkdir()
    policy.touch()
    general = None
    if models.army_general != shipped_models.NO_MODEL:
        general = tmp_path / "models" / models.army_general
        general.mkdir()
        (general / "manifest.json").touch()
    args = cli.make_parser().parse_args(
        ["bot", "build", "--data-dir", "bar", "--game", "test", "--skirmish-dir", "ai"]
    )
    assert build.find_policy(args.policy) == policy
    assert build.find_army_model(args.army_model) is None
    assert build.find_army_general(args.army_general) == general


def test_a_limits_only_build_needs_no_model_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data" / "models").mkdir(parents=True)
    manifest = tmp_path / "shipped_models.toml"
    manifest.write_text(
        'format = "reason8.shipped-models/1"\n'
        'policy = "policy"\narmy_model = "responder"\narmy_general = "general"\n'
    )
    monkeypatch.setattr(shipped_models, "MANIFEST", manifest)
    inputs = make_inputs(tmp_path, hashlib.sha256(b"// stock factory\n").hexdigest())
    engine_dir = tmp_path / "recoil_test"
    shutil.copytree(inputs["base_ai_dir"], engine_dir / build.BASE_AI)
    monkeypatch.setattr(build, "find_engine", lambda data_dir, engine: engine_dir)
    monkeypatch.setattr(build, "find_game_package", lambda data_dir, game: tmp_path / "game")
    monkeypatch.setattr(build, "read_package", lambda *_: inputs["game_side"])
    command = ["bot", "build", "--data-dir", "bar", "--game", "test", "--library", "stock"]
    command += ["--source", str(inputs["source_dir"]), "--skirmish-dir", str(tmp_path / "ai")]

    assert cli.main([*command, "--limits-only"]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["short_name"] == build.LIMITS_ONLY_NAME
    assert facts["policy"] is facts["army_model"] is facts["army_general"] is None
    # any other build still stops without them
    with pytest.raises(SystemExit, match="no policy"):
        cli.main(command)


def test_a_build_with_the_unified_player_needs_no_other_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    inputs = make_inputs(tmp_path, hashlib.sha256(b"// stock factory\n").hexdigest())
    engine_dir = tmp_path / "recoil_test"
    shutil.copytree(inputs["base_ai_dir"], engine_dir / build.BASE_AI)
    monkeypatch.setattr(build, "find_engine", lambda data_dir, engine: engine_dir)
    monkeypatch.setattr(build, "find_game_package", lambda data_dir, game: tmp_path / "game")
    monkeypatch.setattr(build, "read_package", lambda *_: inputs["game_side"])
    command = ["bot", "build", "--data-dir", "bar", "--game", "test", "--library", "stock"]
    command += ["--source", str(inputs["source_dir"]), "--skirmish-dir", str(tmp_path / "ai")]
    command += ["--unified-player", str(UNIFIED_PLAYER / "scripted.json")]

    assert cli.main(command) == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["policy"] is facts["army_model"] is facts["army_general"] is None
    installed = Path(facts["ai_dir"]) / "reason8"
    manifest = (installed / "unified_player.json").read_bytes()
    graph = (installed / "scripted.onnx").read_bytes()
    assert manifest == (UNIFIED_PLAYER / "scripted.json").read_bytes()
    assert graph == (UNIFIED_PLAYER / "scripted.onnx").read_bytes()
    assert facts["unified_player"] == {
        "name": "scripted",
        "files": {
            "unified_player.json": {"bytes": len(manifest), "sha256": build.sha256(manifest)},
            "scripted.onnx": {"bytes": len(graph), "sha256": build.sha256(graph)},
        },
    }
    # a model that is named goes in too, for games that turn the unified player off
    assert cli.main([*command, "--policy", str(inputs["policy"])]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["policy"]["name"] == "neural_policy_v9" and facts["unified_player"] is not None
    assert facts["army_general"] is None


def test_the_library_finds_the_unified_player_where_the_build_puts_it():
    header = (REPO_ROOT / "ai" / "native" / "UnifiedController.h").read_text(encoding="utf-8")
    assert f'UNIFIED_PLAYER_MANIFEST = "{build.UNIFIED_PLAYER}"' in header


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"schema_version": 4}, "schema_version 4, not 3"),
        ({"schema_version": True}, "schema_version True, not 3"),
        ({"tag": ""}, "tag is no text"),
        ({"onnx_file": 3}, "onnx_file is no text"),
        ({"onnx_file": "../scripted.onnx"}, "is not a file beside it"),
        ({"onnx_file": "sub\\scripted.onnx"}, "is not a file beside it"),
        ({"onnx_file": "unified_player.json"}, "is the manifest's own name"),
        ({"onnx_file": "other.onnx"}, "missing model file other.onnx"),
        ({"onnx_sha256": "00" * 32}, "SHA-256 differs from the manifest"),
    ],
)
def test_a_unified_player_that_is_not_what_its_manifest_says_stops_the_build(
    tmp_path, changed, message
):
    manifest = json.loads((UNIFIED_PLAYER / "scripted.json").read_text())
    shutil.copy(UNIFIED_PLAYER / "scripted.onnx", tmp_path)
    path = tmp_path / "player.json"
    path.write_text(json.dumps(manifest | changed))
    with pytest.raises(SystemExit, match=re.escape(message)):
        build.unified_player_files(path)


def test_a_unified_player_that_cannot_be_read_stops_the_build(tmp_path):
    path = tmp_path / "player.json"
    with pytest.raises(SystemExit, match="no unified player at"):
        build.unified_player_files(path)
    for text, message in (("{", "no JSON"), ("[]", "no JSON object")):
        path.write_text(text)
        with pytest.raises(SystemExit, match=message):
            build.unified_player_files(path)


def test_the_unified_player_replaces_no_other_file(tmp_path):
    inputs = make_inputs(tmp_path, hashlib.sha256(b"// stock factory\n").hexdigest())
    manifest = json.loads((UNIFIED_PLAYER / "scripted.json").read_text())
    shutil.copy(UNIFIED_PLAYER / "scripted.onnx", tmp_path / "policy.r8onnx")
    path = tmp_path / "player.json"
    path.write_text(json.dumps(manifest | {"onnx_file": "policy.r8onnx"}))
    with pytest.raises(SystemExit, match=r"reason8/policy.r8onnx is another file of the AI"):
        build.assemble(**inputs, unified_player=path)
    files, facts = build.assemble(**inputs, unified_player=path, limits_only=True)
    assert facts["unified_player"] is None and build.UNIFIED_PLAYER not in files


def test_candidate_overrides_leave_shipped_models_unchanged(tmp_path, monkeypatch):
    manifest = tmp_path / "shipped_models.toml"
    manifest.write_text(
        'format = "reason8.shipped-models/1"\n'
        'policy = "release"\n'
        'army_model = "responder"\n'
        'army_general = "general"\n'
    )
    monkeypatch.setattr(shipped_models, "MANIFEST", manifest)
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    local_general = tmp_path / "general"
    local_general.mkdir()
    (local_general / "manifest.json").touch()
    models = tmp_path / "models"
    general = models / "general"
    general.mkdir(parents=True)
    (general / "manifest.json").touch()
    responder = models / "responder.r8army"
    responder.touch()
    candidate = models / "candidate.r8onnx"
    candidate.touch()

    command = ["bot", "build", "--data-dir", "bar", "--game", "test", "--skirmish-dir", "ai"]
    args = cli.make_parser().parse_args(
        [*command, "--policy", str(candidate), "--army-model", "none", "--army-general", "none"]
    )
    assert build.find_policy(args.policy) == candidate
    assert build.find_army_model(args.army_model) is None
    assert build.find_army_general(args.army_general) is None

    explicit = cli.make_parser().parse_args(
        [*command, "--army-model", str(responder), "--army-general", "general"]
    )
    assert build.find_army_model(explicit.army_model) == responder
    assert build.find_army_general(explicit.army_general) == local_general

    defaults = cli.make_parser().parse_args(command)
    release = models / "release.r8onnx"
    release.touch()
    assert build.find_policy(defaults.policy) == release
    assert build.find_army_model(defaults.army_model) == responder
    assert build.find_army_general(defaults.army_general) == general
    assert build.find_army_model(None) == responder
    assert build.find_army_general(None) == general


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("format", "reason8.shipped-models/2", "expected format"),
        ("policy", "none", "policy is required"),
        ("policy", "../candidate", "model name for policy"),
        ("policy", "candidate.r8onnx", "without the suffix"),
        ("army_model", False, "model name for army_model"),
        ("army_general", None, "model name for army_general"),
        ("typo", "none", "unknown keys"),
    ],
)
def test_invalid_shipped_models_stop_the_build(tmp_path, monkeypatch, key, value, message):
    manifest = tmp_path / "shipped_models.toml"
    settings = {
        "format": "reason8.shipped-models/1",
        "policy": "release",
        "army_model": "none",
        "army_general": "none",
    }
    settings[key] = value
    manifest.write_text(
        "".join(
            f"{name} = {json.dumps(choice)}\n"
            for name, choice in settings.items()
            if choice is not None
        )
    )
    monkeypatch.setattr(shipped_models, "MANIFEST", manifest)
    with pytest.raises(SystemExit, match=message):
        shipped_models.load_shipped_models()


def test_find_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="no policy"):
        build.find_policy(None)  # the default, not trained here: the build stops
    with pytest.raises(SystemExit, match="no policy"):
        build.find_policy("none")  # no longer a choice: a name like any other
    with pytest.raises(SystemExit, match="no policy"):
        build.find_policy("neural_policy_v9")
    (tmp_path / "models").mkdir()
    policy = tmp_path / "models" / "neural_policy_v9.r8onnx"
    policy.write_bytes(b"R8ONNX01")
    assert build.find_policy("neural_policy_v9") == policy.resolve()
    default = tmp_path / "models" / f"{shipped_models.load_shipped_models().policy}.r8onnx"
    default.write_bytes(b"R8ONNX01")
    assert build.find_policy(None) == default.resolve()
    assert build.find_policy(str(policy)) == policy.resolve()


def test_assemble_with_army_general(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    exported = REPO_ROOT / "tests" / "models" / "army_general"
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash), army_general=exported)
    installed = {
        name.removeprefix("reason8/army_general/")
        for name in files
        if name.startswith("reason8/army_general/")
    }
    # the test vectors stay out of the AI folder
    assert installed == {"manifest.json", "general.onnx", "unit_classes.json", "maps.json"}
    assert facts["army_general"]["format"] == build.ARMY_GENERAL_FORMAT
    for name in installed:
        assert files[f"reason8/army_general/{name}"] == (exported / name).read_bytes()
    files, facts = build.assemble(**make_inputs(tmp_path / "none", stock_hash))
    assert facts["army_general"] is None
    assert not any(name.startswith("reason8/army_general/") for name in files)


def test_general_files_must_match_their_manifest(tmp_path):
    exported = tmp_path / "army_general_v2"
    exported.mkdir()
    source = REPO_ROOT / "tests" / "models" / "army_general"
    for path in source.iterdir():
        (exported / path.name).write_bytes(path.read_bytes())
    (exported / "general.onnx").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="SHA-256"):
        build.army_general_files(exported)
    (exported / "manifest.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(SystemExit, match=f"not {build.ARMY_GENERAL_FORMAT}"):
        build.army_general_files(exported)

    # Missing required sections, empty filenames, and missing files must fail with SystemExit.
    bare = {"format": build.ARMY_GENERAL_FORMAT, "settings": {"last_frame": None}}
    (exported / "manifest.json").write_text(json.dumps(bare))
    with pytest.raises(SystemExit, match="missing required section"):
        build.army_general_files(exported)

    for path in source.iterdir():
        (exported / path.name).write_bytes(path.read_bytes())
    manifest = json.loads((exported / "manifest.json").read_text())
    trees_bytes = b'{"format": "reason8.army-trees/1"}\n'
    units_bytes = b'{"classes": [], "units": {}}\n'
    (exported / "retreat_trees.json").write_bytes(trees_bytes)
    (exported / "retreat_units.json").write_bytes(units_bytes)
    manifest["retreat"] = {
        "cut": 0.8,
        "trees": {
            "file": "retreat_trees.json",
            "sha256": hashlib.sha256(trees_bytes).hexdigest(),
        },
        "units": {
            "file": "retreat_units.json",
            "sha256": hashlib.sha256(units_bytes).hexdigest(),
        },
    }
    (exported / "manifest.json").write_text(json.dumps(manifest))
    files, _ = build.army_general_files(exported)
    assert "reason8/army_general/retreat_trees.json" in files
    assert "reason8/army_general/retreat_units.json" in files

    (exported / "retreat_trees.json").unlink()
    with pytest.raises(SystemExit, match="missing model file"):
        build.army_general_files(exported)

    manifest["retreat"]["trees"]["file"] = ""
    (exported / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="invalid or duplicate"):
        build.army_general_files(exported)


def test_a_general_the_library_would_refuse_is_not_installed(tmp_path):
    exported = tmp_path / "army_general_v3"
    shutil.copytree(REPO_ROOT / "tests" / "models" / "army_general", exported)
    build.army_general_files(exported)
    manifest = json.loads((exported / "manifest.json").read_text())
    manifest["settings"]["last_frame"] = 18 * 60 * 30
    (exported / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="part of the game only"):
        build.army_general_files(exported)
    del manifest["settings"]["last_frame"]
    (exported / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="last_frame is missing"):
        build.army_general_files(exported)


def test_find_army_general(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    assert build.find_army_general("none") is None
    with pytest.raises(SystemExit, match="no army general"):
        build.find_army_general("army_general_v2")
    folder = tmp_path / "models" / "army_general_v2"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text("{}")
    assert build.find_army_general("army_general_v2") == folder.resolve()
    assert build.find_army_general(str(folder)) == folder.resolve()


def test_library_scouts_are_those_of_first_contact():
    source = (REPO_ROOT / "ai" / "native" / "LiveState.cpp").read_text(encoding="utf-8")
    listed = re.search(r"SCOUTS = \{(.*?)\};", source, re.S).group(1)
    assert set(re.findall(r'"(\w+)"', listed)) == contact.SCOUTS


def test_assemble_under_another_short_name(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash), short_name="Reason8Stock")
    assert facts["short_name"] == "Reason8Stock"
    # the engine logs the AI under its name: the same, for `reason8 bot check`
    ai_info = files["AIInfo.lua"].decode("utf-8")
    assert ai_info.count("value = 'Reason8Stock'") == 2 and "'Reason8'" not in ai_info
    with pytest.raises(SystemExit):
        build.set_short_name("x", "Not a name")


def test_assemble_with_onnx_runtime_library(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path / "ai", stock_hash)
    lib_path = tmp_path / "libSkirmishAI.so"
    lib_path.write_bytes(b"skirmish")
    rt_path = tmp_path / "libonnxruntime.so.1"
    rt_path.write_bytes(b"ort")
    lib = build.native.Library(
        lib_path, {"source": "build"}, build.native.LINUX, runtime_path=rt_path
    )
    files, facts = build.assemble(**(inputs | {"library": lib}))
    assert files["reason8/policy.r8onnx"] == b"R8ONNX01"
    assert files["libonnxruntime.so.1"] == b"ort"
    assert facts["policy"]["name"] == "neural_policy_v9"
