"""Tests for `reason8 bot build` and the files in ai/Reason8 (no engine needed)."""

import gzip
import hashlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import pytest

from reason8.bot import build
from reason8.bot import library as native
from reason8.game import maps
from reason8.game import package as game_package
from reason8.openings import contact
from reason8.paths import REPO_ROOT

SOURCE = REPO_ROOT / "ai" / "Reason8"


def test_ai_identity_of_our_ai():
    # the AI interface version in the same file must not be mistaken for the AI's
    assert build.ai_identity((SOURCE / "AIInfo.lua").read_text(encoding="utf-8")) == (
        "Reason8",
        "0.1",
    )


def test_ai_identity_needs_both_keys():
    with pytest.raises(SystemExit):
        build.ai_identity("return { { key = 'shortName', value = 'X' } }")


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
    assert "Reason8CurrentWind" not in live_state  # the stock library has no such binding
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
    `set -e`."""
    native_dir = Path(__file__).parents[2] / "ai" / "native"
    patch = (native_dir / "Cheating.patch").read_text()
    added = [line[1:].strip() for line in patch.splitlines() if line.startswith("+\t")]
    assert added == [
        "isCheating = reason8::CheatingOn(skirmishAIId, StringToBool(value));  // Reason8"
    ]
    assert '"$here/Cheating.patch"' in (native_dir / "build.sh").read_text()


def test_ai_options_need_the_limits_only_markers():
    with pytest.raises(SystemExit, match="BARbLimited's only"):
        build.ai_options("local options = {}\n", limits_only=False)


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
    # a row per phase, and the batch
    assert table.count('"builder ') == len(reactions["reactions"]["builder"]) + 1 > 1
    assert '"turret ' in table and '"factory ' in table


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
    bindings = ("Reason8CurrentWind", "Reason8Resource", "Reason8UnitCount", "Reason8Standing")
    for binding in bindings + (
        "Reason8FirstContactFrame",
        "Reason8FirstContact",
        "Reason8ReactionDelays",
    ):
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
    assert declarations(ours) == declarations(stock) and len(declarations(ours)) == 19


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
    default = tmp_path / "models" / f"{build.DEFAULT_POLICY}.r8onnx"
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
    (exported / "manifest.json").write_text(json.dumps({"format": build.ARMY_GENERAL_FORMAT}))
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


def test_find_army_general(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    assert build.find_army_general(None) is None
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


STAGE_PATCHES = Path(__file__).parents[2] / "ai" / "native" / "stage_patches.sh"
UPSTREAM = {"src/AIExport.cpp": "init();\nrelease();\n", "src/CircuitAI.cpp": "start();\n"}
#: Two branches' patches: this one patches both files, the other only the first, and
#: differently, so that each would compile against the other's headers only by mistake.
THIS_BRANCH = {
    "export.patch": """--- a/src/AIExport.cpp
+++ b/src/AIExport.cpp
@@ -1,2 +1,3 @@
 init();
+reason8::NextOrderUnitGiven();
 release();
""",
    "circuit.patch": """--- a/src/CircuitAI.cpp
+++ b/src/CircuitAI.cpp
@@ -1 +1,2 @@
 start();
+reason8::CheatingOn();
""",
}
OTHER_BRANCH = {
    "export.patch": """--- a/src/AIExport.cpp
+++ b/src/AIExport.cpp
@@ -1,2 +1,3 @@
 init();
+reason8::ArmyControlEnemySight();
 release();
""",
}


def stage(barb: Path, patches: dict[str, str], directory: Path) -> None:
    directory.mkdir(exist_ok=True)
    paths = []
    for name, text in patches.items():
        (directory / name).write_text(text)
        paths.append(str(directory / name))
    subprocess.run(["bash", str(STAGE_PATCHES), str(barb), *paths], check=True)


@pytest.fixture
def barb(tmp_path):
    root = tmp_path / "BARb"
    for name, text in UPSTREAM.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for command in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "upstream"]):
        subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *command],
            check=True,
        )
    return root


def test_one_work_directory_takes_each_branchs_patches_in_both_directions(barb, tmp_path):
    this = tmp_path / "this"
    other = tmp_path / "other"
    stage(barb, THIS_BRANCH, this)
    assert (barb / "src/AIExport.cpp").read_text() == (
        "init();\nreason8::NextOrderUnitGiven();\nrelease();\n"
    )
    assert (barb / "src/CircuitAI.cpp").read_text() == "start();\nreason8::CheatingOn();\n"
    # back to the other branch: no call of this one stays, and its untouched file is BARb's
    stage(barb, OTHER_BRANCH, other)
    assert (barb / "src/AIExport.cpp").read_text() == (
        "init();\nreason8::ArmyControlEnemySight();\nrelease();\n"
    )
    assert (barb / "src/CircuitAI.cpp").read_text() == UPSTREAM["src/CircuitAI.cpp"]
    # and forward again
    stage(barb, THIS_BRANCH, this)
    assert (barb / "src/AIExport.cpp").read_text() == (
        "init();\nreason8::NextOrderUnitGiven();\nrelease();\n"
    )
    assert (barb / "src/CircuitAI.cpp").read_text() == "start();\nreason8::CheatingOn();\n"
    assert not list(tmp_path.glob("reason8-patches.*"))


def test_staging_the_same_patches_again_leaves_the_files_as_they_are(barb, tmp_path):
    stage(barb, THIS_BRANCH, tmp_path / "this")
    patched = barb / "src/AIExport.cpp"
    os.utime(patched, ns=(1, 1))
    stage(barb, THIS_BRANCH, tmp_path / "this")
    assert patched.stat().st_mtime_ns == 1  # Ninja rebuilds nothing


def test_a_file_edited_after_patching_is_put_back(barb, tmp_path):
    stage(barb, THIS_BRANCH, tmp_path / "this")
    (barb / "src/AIExport.cpp").write_text("init();\nleftover();\nrelease();\n")
    stage(barb, THIS_BRANCH, tmp_path / "this")
    assert (barb / "src/AIExport.cpp").read_text() == (
        "init();\nreason8::NextOrderUnitGiven();\nrelease();\n"
    )


def test_a_build_stopped_halfway_puts_back_what_it_patched(barb, tmp_path):
    unwritable = barb / "src/CircuitAI.cpp"
    unwritable.chmod(0o444)
    # AIExport.cpp is patched first, then copying CircuitAI.cpp fails
    with pytest.raises(subprocess.CalledProcessError):
        stage(barb, THIS_BRANCH, tmp_path / "this")
    assert "NextOrderUnitGiven" in (barb / "src/AIExport.cpp").read_text()
    unwritable.chmod(0o644)
    stage(barb, {"circuit.patch": THIS_BRANCH["circuit.patch"]}, tmp_path / "circuit")
    assert (barb / "src/AIExport.cpp").read_text() == UPSTREAM["src/AIExport.cpp"]


@pytest.mark.parametrize(
    "patch",
    [
        "--- /dev/null\n+++ b/src/New.cpp\n@@ -0,0 +1 @@\n+new();\n",
        "--- a/src/CircuitAI.cpp\n+++ /dev/null\n@@ -1 +0,0 @@\n-start();\n",
    ],
    ids=["creates", "deletes"],
)
def test_a_patch_that_creates_or_deletes_a_file_is_refused(barb, tmp_path, patch):
    with pytest.raises(subprocess.CalledProcessError):
        stage(barb, {"file.patch": patch}, tmp_path / "patches")
    assert (barb / "src/CircuitAI.cpp").read_text() == UPSTREAM["src/CircuitAI.cpp"]
    assert not (barb / "src/New.cpp").exists()


def test_staging_no_patches_is_refused(barb, tmp_path):
    stage(barb, THIS_BRANCH, tmp_path / "this")
    with pytest.raises(subprocess.CalledProcessError):
        stage(barb, {}, tmp_path / "none")
    assert (barb / ".reason8-patched").read_text() == "src/AIExport.cpp\nsrc/CircuitAI.cpp\n"
