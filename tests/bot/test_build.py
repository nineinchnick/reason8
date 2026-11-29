"""Tests for `reason8 bot build` and the files in ai/Reason8 (no engine needed)."""

import gzip
import hashlib
import json
import re
import struct
from pathlib import Path

import pytest

from reason8.bot import build
from reason8.bot import library as native
from reason8.game import maps
from reason8.game import package as game_package
from reason8.openings import contact
from reason8.paths import REPO_ROOT

SOURCE = REPO_ROOT / "ai" / "Reason8"
# Openings no human or stock BARb would play, so a game shows whether they were played.
OPENINGS = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "bot" / "unusual_openings.json").read_text(encoding="utf-8")
)
EXPORTED = json.loads((SOURCE / "openings.json").read_text(encoding="utf-8"))
TASKS = OPENINGS["tasks"]
ARMADA = next(opening for opening in OPENINGS["openings"] if opening["side"] == "armada")


def test_ai_identity_of_our_ai():
    # the AI interface version in the same file must not be mistaken for the AI's
    assert build.ai_identity((SOURCE / "AIInfo.lua").read_text(encoding="utf-8")) == (
        "Reason8",
        "0.1",
    )


def test_ai_identity_needs_both_keys():
    with pytest.raises(SystemExit):
        build.ai_identity("return { { key = 'shortName', value = 'X' } }")


def test_opening_table_of_our_openings():
    table = build.opening_table(OPENINGS)
    assert "array<SOpening> MakeOpenings()" in table
    assert (
        'SOpening("armada", "", "", 0.0f, 0.0f, "armwin ENERGY -1 -1;armwin ENERGY -1 -1;' in table
    )
    assert "armmex MEX -1 -1;" in table
    assert '"armlab:armrectr,armjeth,armjeth,armck,armham")' in table
    assert table.count("{") == table.count("}")


def test_opening_table_without_openings():
    table = build.opening_table({"openings": []})
    assert "return array<SOpening>();" in table


def test_opening_table_empty_lists():
    table = build.opening_table({"openings": [{"side": "armada"}]})
    assert 'SOpening("armada", "", "", 0.0f, 0.0f, "", "")' in table


def test_opening_table_with_map_and_position():
    opening = {"side": "cortex", "map": "Supreme Isthmus v2.1", "position": "P4", "start": [1, 2]}
    table = build.opening_table({"openings": [opening]})
    assert 'SOpening("cortex", "Supreme Isthmus v2.1", "P4", 1.0f, 2.0f, "", "")' in table


@pytest.mark.parametrize(
    "opening",
    [
        {"side": "armada", "commander": ["armfus"]},  # no task for the unit
        {"side": "armada", "commander": ["armgeo"]},  # a task type the script cannot make
        {"side": "armada", "commander": ['armwin"); Evil(']},
        {"side": "armada", "factories": {"armlab": ["Arm Peewee"]}},
        {"side": "Not A Side"},
        {"side": "armada", "map": 'Map"); Evil('},
    ],
)
def test_opening_table_rejects_bad_input(opening):
    tasks = {"armwin": "energy", "armgeo": "geo", 'armwin"); Evil(': "energy"}
    with pytest.raises(SystemExit):
        build.opening_table({"tasks": tasks, "openings": [opening]})


def test_every_commander_structure_has_a_task():
    for openings in (OPENINGS, EXPORTED):
        for opening in openings["openings"]:
            for unit in opening["commander"]:
                assert openings["tasks"][unit] in build.TASK_TYPES


def test_exported_openings_build():
    table = build.opening_table(EXPORTED)
    assert table.count("SOpening(") == len(EXPORTED["openings"]) > 0
    for opening in EXPORTED["openings"]:
        assert opening["side"] in ("armada", "cortex") and opening["map"] and opening["position"]
        # the first factory is the commander's and its units are listed for it
        assert set(opening["factories"]) <= set(opening["commander"])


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
    (source_dir / "script" / "hard" / "manager" / "factory.as").write_text("// ours\n")
    (source_dir / "openings.json").write_text(json.dumps(OPENINGS))
    replaced = {"script/hard/manager/factory.as": stock_factory_hash}
    (source_dir / "base.json").write_text(json.dumps({"replaced": replaced}))
    prefix = build.GAME_SIDE_PREFIX
    game_side = {
        name.removeprefix(prefix): content
        for name, content in GAME_FILES.items()
        if name.startswith(prefix)
    }
    return {
        "base_ai_dir": base_ai_dir,
        "game_side": game_side,
        "source_dir": source_dir,
        "profile": "hard",
    }


def test_assemble(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash))
    assert files["libSkirmishAI.so"] == b"library"
    assert files["AIInfo.lua"] == (SOURCE / "AIInfo.lua").read_bytes()  # ours, not stock
    assert files["script/hard/manager/factory.as"] == b"// ours\n"
    assert files["script/hard/main.as"] == b"// hard main\n"
    assert b"MakeOpenings" in files["script/hard/reason8/opening_table.as"]
    assert b"REACTIONS" in files["script/hard/reason8/reaction_table.as"]
    assert "script/easy/main.as" not in files
    assert "base.json" not in files and "openings.json" not in files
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
    assert facts["short_name"] == build.LIMITS_ONLY_NAME and facts["openings"] == 0
    assert facts["limits_only"]
    assert b"array<SOpening>()" in files["script/hard/reason8/opening_table.as"]
    # without a model in the AI's folder our library leaves every order to BARb
    model = tmp_path / "builder_v9.json"
    model.write_bytes(b"{}")
    inputs = make_inputs(tmp_path / "with_model", stock_hash)
    files, facts = build.assemble(**inputs, limits_only=True, model=model)
    assert "reason8/stand_in.txt" not in files and "reason8/builder_model.json" not in files
    assert facts["builder_model"] is None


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
    assert declarations(ours) == declarations(stock) and len(declarations(ours)) == 20


def test_library_bindings_are_those_the_scripts_call():
    registered = set()
    for name in ("LiveState.cpp", "NextOrder.cpp"):
        source = (REPO_ROOT / "ai" / "native" / name).read_text(encoding="utf-8")
        registered |= set(re.findall(r'RegisterGlobalFunction\("[\w@+]+ (Reason8\w+)\(', source))
    called = set(re.findall(r"(Reason8\w+)\(", build.live_state_script(True)))
    assert called == registered and "Reason8NextOrder" in called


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
STAND_IN = {
    "rows": [
        {"builder": "armcom", "minute": 0, "answers": {"armmex": 0.6, "assist": 0.4}},
        {"builder": "armlab", "minute": 0, "answers": {}},
    ]
}


def test_next_order_table():
    table = build.next_order_table(NEXT_ORDER)
    assert '\t"Some Map v1|P1|100 200|1 2|"\n};' in table
    with_role = build.next_order_table(NEXT_ORDER, {("Some Map v1", "P1"): "front/tech"})
    assert '\t"Some Map v1|P1|100 200|1 2|front/tech"\n};' in with_role
    assert '\t"armmex MEX",\n\t"armwin ENERGY"\n};' in table
    empty = build.next_order_table({})
    assert (
        "const array<string> USUAL_SPOTS;" in empty and "const array<string> BUILD_TASKS;" in empty
    )


def test_next_order_table_rejects_bad_input():
    with pytest.raises(SystemExit, match="bad task"):
        build.next_order_table({"tasks": {"armmex": "nothing"}})
    bad_map = {"metal_spots": [{**NEXT_ORDER["metal_spots"][0], "map": 'a"b'}]}
    with pytest.raises(SystemExit, match="bad map"):
        build.next_order_table(bad_map)
    with pytest.raises(SystemExit, match="bad role"):
        build.next_order_table(NEXT_ORDER, {("Some Map v1", "P1"): "front|x"})


def test_position_roles():
    point = maps.SpawnPoint
    layouts = (
        maps.Layout(2, 1, ((point("1", 0, 0, "front"),), (point("2", 9, 9, "front"),))),
        maps.Layout(2, 8, ((point("1", 0, 0, "tech"), point("3", 1, 1, None)),)),
    )
    map_list = {
        "Some Map v1": maps.MapMetadata(maps.StartPositions(layouts), None, {}),
        "No Positions v1": maps.MapMetadata(None, None, {}),
    }
    assert build.position_roles(map_list) == {("Some Map v1", "1"): "tech"}


def test_stand_in_text():
    lines = build.stand_in_text(STAND_IN).splitlines()
    assert lines[-1] == "armcom 0 armmex 0.6 assist 0.4"  # a row without answers is left out
    assert all(line.startswith("#") for line in lines[:-1])
    with pytest.raises(SystemExit, match="bad answer"):
        build.stand_in_text({"rows": [{"builder": "a", "minute": 0, "answers": {"x y": 1}}]})


def test_exported_next_order_files_build():
    next_order = json.loads((SOURCE / "next_order.json").read_text(encoding="utf-8"))
    stand_in = json.loads((SOURCE / "stand_in.json").read_text(encoding="utf-8"))
    assert "USUAL_SPOTS = {" in build.next_order_table(next_order)
    rows = [line for line in build.stand_in_text(stand_in).splitlines() if not line.startswith("#")]
    assert len(rows) == len(stand_in["rows"])


def test_assemble_with_next_order_files(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    inputs = make_inputs(tmp_path, stock_hash)
    (inputs["source_dir"] / "next_order.json").write_text(json.dumps(NEXT_ORDER))
    (inputs["source_dir"] / "stand_in.json").write_text(json.dumps(STAND_IN))
    files, facts = build.assemble(**inputs)
    assert "next_order.json" not in files and "stand_in.json" not in files
    assert "reactions.json" not in files
    assert b"armmex MEX" in files["script/hard/reason8/next_order_table.as"]
    assert files["reason8/stand_in.txt"].endswith(b"armcom 0 armmex 0.6 assist 0.4\n")
    assert facts["stand_in_rows"] == 2 and facts["usual_metal_spot_positions"] == 1
    _, without = build.assemble(**make_inputs(tmp_path / "other", stock_hash))
    assert without["next_order_sha256"] is None and without["stand_in_sha256"] is None
    assert without["stand_in_rows"] == 0
    assert facts["builder_model"] is None and "reason8/builder_model.json" not in files


def test_assemble_with_a_builder_model(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    model = tmp_path / "builder_v9.json"
    model.write_bytes(b'{"format": "reason8.builder-trees/1"}')
    files, facts = build.assemble(**make_inputs(tmp_path / "ai", stock_hash), model=model)
    assert files["reason8/builder_model.json"] == model.read_bytes()
    assert facts["builder_model"] == {
        "name": "builder_v9",
        "bytes": len(model.read_bytes()),
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    assert "reason8/stand_in.txt" in files  # the stand-in stays, for a library without it


def test_find_model(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    assert build.find_model(None) is None  # the default, not trained here: the stand-in
    assert build.find_model("none") is None
    with pytest.raises(SystemExit, match="no builder model"):
        build.find_model("builder_v1_no_skill")
    (tmp_path / "models" / "whole_game").mkdir(parents=True)
    (tmp_path / "models" / "builder_v1.json").write_text("{}")
    (tmp_path / "models" / "builder_v1_no_skill.json").write_text("{}")
    (tmp_path / "models" / "whole_game" / "builder_v2.json").write_text("{}")
    default = tmp_path / "models" / "whole_game" / "builder_v2.json"
    assert build.find_model(None) == default.resolve()  # the whole game's model
    assert build.find_model("builder_v1_no_skill").name == "builder_v1_no_skill.json"
    assert build.find_model("builder_v1") == (tmp_path / "models" / "builder_v1.json").resolve()
    assert build.find_model(str(tmp_path / "models" / "builder_v1.json")).is_file()


def test_library_scouts_are_those_of_first_contact():
    source = (REPO_ROOT / "ai" / "native" / "LiveState.cpp").read_text(encoding="utf-8")
    listed = re.search(r"SCOUTS = \{(.*?)\};", source, re.S).group(1)
    assert set(re.findall(r'"(\w+)"', listed)) == contact.SCOUTS


def test_assemble_under_another_short_name(tmp_path):
    stock_hash = hashlib.sha256(b"// stock factory\n").hexdigest()
    files, facts = build.assemble(**make_inputs(tmp_path, stock_hash), short_name="Reason8Stock")
    assert facts["short_name"] == "Reason8Stock" and facts["openings"] > 0
    # the engine logs the AI under its name: the same, for `reason8 bot check`
    ai_info = files["AIInfo.lua"].decode("utf-8")
    assert ai_info.count("value = 'Reason8Stock'") == 2 and "'Reason8'" not in ai_info
    with pytest.raises(SystemExit):
        build.set_short_name("x", "Not a name")
