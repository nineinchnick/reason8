"""The candidate uses its own exports, models and engine copy."""

import json
from pathlib import Path

import pytest

from reason8 import cli
from reason8.bot import build, library
from reason8.workflow import install_bot
from tests.bot.test_build import GAME_FILES, make_inputs, write_rapid_package
from tests.bot.test_library import make_engine


@pytest.fixture
def installed_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    tag, _ = library.script_defaults()
    engine = tmp_path / "bar/engine" / f"recoil_{tag}"
    engine.mkdir(parents=True)
    (engine / "spring-headless").write_bytes(b"engine")
    (engine / "spring-headless").chmod(0o755)
    game = json.loads((build.DEFAULT_SOURCE / build.BASE_NAME).read_text())["game"]
    write_rapid_package(tmp_path / "bar", game, GAME_FILES)
    return engine


def test_plan_rejects_an_engine_without_execute_permission(tmp_path, installed_engine):
    (installed_engine / "spring-headless").chmod(0o644)
    with pytest.raises(SystemExit, match="cannot execute candidate engine"):
        install_bot.declared(root=tmp_path / "candidate", tables={"decisions": tmp_path / "table"})


def test_plan_requires_the_pinned_game_package(tmp_path, installed_engine):
    next((tmp_path / "bar/packages").glob("*.sdp")).unlink()
    with pytest.raises(SystemExit, match="game .* is not installed"):
        install_bot.declared(root=tmp_path, tables={"decisions": tmp_path / "table"})


def test_plan_requires_the_pinned_headless_engine(tmp_path, installed_engine):
    (installed_engine / "spring-headless").unlink()
    with pytest.raises(SystemExit, match="engine .* is not installed"):
        install_bot.declared(root=tmp_path, tables={"decisions": tmp_path / "table"})


def test_exports_read_the_selected_tables_and_write_only_to_staging(
    tmp_path, monkeypatch, installed_engine
):
    monkeypatch.chdir(tmp_path)
    tables = {"decisions": Path("decisions-new"), "state": Path("state-new")}
    exports, bot = install_bot.declared(root=Path("candidate"), tables=tables)
    assert exports.depends == ("decisions",)
    assert bot.depends == ("builder-export", "army-model", "health", exports.name)
    for product in (exports, bot):
        assert all(path.is_absolute() and path != tmp_path / "bar" for path in product.inputs)
    reactions, counts, orders = [
        cli.make_parser().parse_args(command[1:]) for command in exports.commands
    ]
    staging = tmp_path / "candidate/bot-exports.building"
    assert reactions.reactions == tmp_path / "reactions/idle.parquet"
    assert reactions.out == staging / "reactions.json"
    assert counts.context == tmp_path / "decisions-new"
    assert counts.state == tmp_path / "state-new"
    assert counts.out == staging / "factory_counts.json"
    assert orders.dataset == tmp_path / "datasets/openings_v2"
    assert orders.out_dir == staging
    assert counts.game_data == Path(orders.data_dir) == tmp_path / "bar"
    assert counts.game == orders.game


def test_bot_budgets_cover_the_exports_and_cold_native_build(tmp_path, installed_engine):
    exports, bot = install_bot.declared(root=tmp_path, tables={"decisions": tmp_path / "table"})
    for product in (exports, bot):
        budget = product.measured
        assert budget.processes == 4
        assert budget.size_gb.scaled(1) == budget.size_gb.scaled(5520)
        assert budget.peak_disk_gb.scaled(1) == budget.peak_disk_gb.scaled(5520)
        assert budget.peak_disk_gb.scaled(1) >= budget.size_gb.scaled(1)

    tables_bytes = sum((build.DEFAULT_SOURCE / name).stat().st_size for name in exports.required)
    assert exports.measured.size_gb.scaled(1) * 1024**3 >= tables_bytes
    assert exports.measured.minutes.scaled(2986) * 60 == pytest.approx(35.31)
    assert exports.measured.minutes.scaled(5972) * 60 == pytest.approx(35.31 + 23.50)
    factory_peak_kib = 10_497_852
    factory_decision_ratio = 6_535_618 / 3_230_535
    assert exports.measured.main_process_gb >= factory_peak_kib / 1024**2 * factory_decision_ratio

    engine_kib, cache_kib = 182_672, 2_313_740
    assert engine_kib <= bot.measured.size_gb.scaled(1) * 1024**2 < engine_kib + cache_kib
    assert bot.measured.peak_disk_gb.scaled(1) * 1024**2 >= engine_kib + cache_kib
    assert bot.measured.main_process_gb >= 9
    assert bot.measured.minutes.scaled(1) == bot.measured.minutes.scaled(5520) == 7


def test_candidate_installs_both_models_and_fresh_exports_in_its_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    root = tmp_path / "candidate"
    work = root / "bot.building"
    work.mkdir(parents=True)
    shared = tmp_path / "shared"
    shared.mkdir()
    (root / "native").symlink_to(shared)
    tag, _ = library.script_defaults()
    engine = make_engine(tmp_path / "bar/engine" / f"recoil_{tag}", library.LINUX)
    (engine / "spring-headless").write_bytes(b"engine")
    (engine / "spring-headless").chmod(0o755)
    write_rapid_package(tmp_path / "bar", "Example", GAME_FILES)
    inputs = make_inputs(tmp_path, build.sha256(b"// stock factory\n"))
    base = inputs["source_dir"] / build.BASE_NAME
    base.write_text(json.dumps({**json.loads(base.read_text()), "game": "Example"}))
    monkeypatch.setattr(build, "DEFAULT_SOURCE", inputs["source_dir"])
    monkeypatch.setattr(library, "find_library", _candidate_library)
    exports, bot = install_bot.declared(root=root, tables={"decisions": tmp_path / "table"})
    assert engine in bot.inputs
    assert next((tmp_path / "bar/packages").glob("*.sdp")) in bot.inputs
    (root / exports.name).mkdir()
    for name in exports.required:
        (root / exports.name / name).write_text("{}")
    (root / "builder-export").mkdir()
    (root / "builder-export/model.r8onnx").write_bytes(b"candidate")
    _write_general(root / "army-model/model")

    (command,) = bot.commands
    assert command[0] == "reason8.workflow.install_bot"
    assert install_bot.main(list(command[1:])) == 0
    assert not list(shared.iterdir())
    assert {path.name for path in work.iterdir()} == {"AI", "spring-headless"}
    assert not (engine / "AI/Skirmish/Reason8").exists()
    assert not (inputs["source_dir"] / "reactions.json").exists()
    assert not (root / "bot").exists()
    work.rename(root / "bot")
    for name in bot.required:
        assert (root / "bot" / name).stat().st_size
    ai = root / "bot/AI/Skirmish/Reason8/0.1"
    assert (ai / "reason8/policy.r8onnx").read_bytes() == b"candidate"
    assert (ai / "reason8/army_general/retreat_trees.json").read_bytes() == b"trees"
    facts = json.loads((ai / "reason8_build.json").read_text())
    assert facts["engine_dir"] == str(root / "bot")
    assert facts["army_model"] is None
    for name in ("reactions", "next_order", "factory_counts"):
        assert facts[f"{name}_sha256"] == build.sha256(b"{}")


def test_candidate_refuses_a_link_to_shared_skirmish_files(tmp_path, installed_engine, capsys):
    (installed_engine / "AI").symlink_to(tmp_path / "shared")
    (tmp_path / "bot.building").mkdir()
    _, bot = install_bot.declared(root=tmp_path, tables={"decisions": tmp_path / "table"})
    (command,) = bot.commands
    with pytest.raises(SystemExit) as error:
        install_bot.main(list(command[1:]))
    assert error.value.code == 2
    assert "cannot install through an engine link" in capsys.readouterr().err


def test_failed_native_build_leaves_no_checkout_for_a_retry(
    tmp_path, installed_engine, monkeypatch
):
    def interrupt_build(choice, engine, *, cache_dir, engine_commit):
        assert cache_dir.is_relative_to(work)
        (cache_dir / "recoil.download").mkdir(parents=True)
        raise SystemExit("interrupted checkout")

    monkeypatch.setattr(library, "find_library", interrupt_build)
    work = tmp_path / "bot.building"
    work.mkdir()
    exports, bot = install_bot.declared(root=tmp_path, tables={"decisions": tmp_path / "table"})
    (tmp_path / exports.name).mkdir()
    for name in exports.required:
        (tmp_path / exports.name / name).write_text("{}")
    (command,) = bot.commands
    with pytest.raises(SystemExit, match="interrupted checkout"):
        install_bot.main(list(command[1:]))
    assert not list(work.iterdir())


def _candidate_library(choice, engine, *, cache_dir, engine_commit):
    assert choice == "build"
    assert cache_dir.is_relative_to(engine.parents[2] / "candidate/bot.building")
    cache_dir.mkdir()
    compiled = cache_dir / "libSkirmishAI.so"
    compiled.write_bytes(b"compiled")
    runtime = cache_dir / "libonnxruntime.so.1"
    runtime.write_bytes(b"runtime")
    return library.Library(compiled, runtime_path=runtime)


def _write_general(folder):
    folder.mkdir(parents=True)
    manifest = {
        "format": build.ARMY_GENERAL_FORMAT,
        "settings": {"last_frame": None},
        "retreat": {},
    }
    for key, name in (
        ("general", "general.onnx"),
        ("unit_classes", "unit_classes.json"),
        ("maps", "maps.json"),
        ("trees", "retreat_trees.json"),
        ("units", "retreat_units.json"),
    ):
        (folder / name).write_bytes(key.encode())
        section = manifest["retreat"] if key in ("trees", "units") else manifest
        section[key] = {"file": name, "sha256": build.sha256(key.encode())}
    (folder / "manifest.json").write_text(json.dumps(manifest))
