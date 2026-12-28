"""Tests for `tools.release`, the archives of a GitHub release (no network, no engine)."""

import hashlib
import json
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from reason8 import cli
from reason8.bot import build, provenance
from reason8.bot import library as native
from reason8.bot.provenance import Artifact, Provenance, Stage
from reason8.bot.shipped_models import ShippedModels, load_shipped_models
from tests.policy import test_pipeline
from tools import release

AI_FOLDER = "Reason8/0.1"
PACK_COMMAND = "python -m tools.release pack --version v1.2.3"
MODELS = ShippedModels(policy="policy_v9", army_model="none", army_general="none")
ALL_MODELS = ShippedModels(policy="policy_v9", army_model="army_v9", army_general="general_v9")


class FakeBucket:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def read(self, relative_path: str) -> bytes | None:
        return self.files.get(relative_path)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


POLICY = (release.TEST_MODELS / "policy_attention_vectors.r8onnx").read_bytes()
ARMY_MODEL = (release.TEST_MODELS / "army_vectors.r8army").read_bytes()


@pytest.fixture
def models_dir(tmp_path):
    """The models of `ALL_MODELS`; the general's test vectors are not to be shipped."""
    directory = tmp_path / "models"
    write(directory / "policy_v9.r8onnx", POLICY)
    write(directory / "army_v9.r8army", ARMY_MODEL)
    manifest = {"format": build.ARMY_GENERAL_FORMAT, "settings": {"last_frame": None}}
    for section in ("general", "unit_classes", "maps", "vectors"):
        content = f"{section} contents".encode()
        write(directory / "general_v9" / f"{section}.bin", content)
        manifest[section] = {"file": f"{section}.bin", "sha256": sha256(content)}
    write(directory / "general_v9" / "manifest.json", json.dumps(manifest).encode())
    return directory


def write_library(directory: Path, platform: str) -> Path:
    """A build folder as ai/native/build.sh leaves it for the current ai/native."""
    tag, commit = native.script_defaults()
    library, runtime = f"{platform} library".encode(), f"{platform} runtime".encode()
    write(directory / native.LIBRARY_NAMES[platform], library)
    write(directory / native.RUNTIME_LIBRARY_NAMES[platform], runtime)
    manifest = {
        "platform": platform,
        "library": native.LIBRARY_NAMES[platform],
        "runtime_library": native.RUNTIME_LIBRARY_NAMES[platform],
        "engine_tag": tag,
        "engine_commit": commit,
        "library_sha256": sha256(library),
        "runtime_library_sha256": sha256(runtime),
        "sources_sha256": native.sources_sha256(),
    }
    write(directory / native.MANIFEST_NAME, json.dumps(manifest).encode())
    return directory


@pytest.fixture
def pack_release(tmp_path, models_dir, monkeypatch):
    """Packs both platforms from ai/Reason8 and a tiny game whose scripts it replaces."""
    source = tmp_path / "source"
    shutil.copytree(build.DEFAULT_SOURCE, source)
    base = json.loads((source / "base.json").read_text())
    base["replaced"] = dict.fromkeys(base["replaced"], sha256(b"// stock\n"))
    (source / "base.json").write_text(json.dumps(base))
    monkeypatch.setattr(build, "DEFAULT_SOURCE", source)

    game_side = tmp_path / "game" / release.GAME_SIDE
    for name in (*base["replaced"], "script/easy/main.as", "config/hard/behaviour.json"):
        write(game_side / name, b"// stock\n")
    write(tmp_path / "notices" / "LICENSE", b"MIT")
    next_order = json.loads((source / "next_order.json").read_text())
    roles = {(row["map"], row["position"]): "front" for row in next_order["metal_spots"]}

    def pack(models: ShippedModels, /, *, test_models: bool = False, **changes) -> Path:
        out = tmp_path / "dist"
        archives = [
            release.pack(
                **{
                    "version": "v1.2.3",
                    "commit": "f" * 40,
                    "command": PACK_COMMAND,
                    "game": "Some Game test-1-abc1234",
                    "game_source": tmp_path / "game",
                    "library_dir": write_library(tmp_path / platform, platform),
                    "models": release.random_model_paths(models)
                    if test_models
                    else release.shipped_model_paths(models, models_dir),
                    "test_models": test_models,
                    "notices": tmp_path / "notices",
                    "roles": roles,
                    "out": out,
                    **changes,
                }
            )
            for platform in ("linux", "windows")
        ]
        (out / release.CHECKSUMS_NAME).write_text(release.archive_checksums(archives))
        return out

    return pack


def write_records(models_dir: Path) -> None:
    """How the policy and the general were made, as `bot promote` leaves it."""
    for model, described in (
        ("policy_v9.r8onnx", "policy_v9.r8onnx"),
        ("general_v9", "general_v9/manifest.json"),
    ):
        exported = Artifact(name=described, sha256=sha256((models_dir / described).read_bytes()))
        export = Stage(stage="export", command=f"reason8 export {model}", outputs=(exported,))
        content = Provenance(stages=(export,)).to_bytes()
        provenance.companion(models_dir / model).write_bytes(content)


def read_provenance(archive: Path) -> Provenance:
    return Provenance.from_bytes(read_archive(archive)["provenance.json"])


def read_archive(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def rewrite(path: Path, changes: dict[str, bytes | None], *, fix_checksums: bool = True) -> None:
    """Change files of an archive, or drop them (None), as a faulty packing would."""
    files = read_archive(path) | changes
    files = {name: content for name, content in files.items() if content is not None}
    if fix_checksums:
        del files[release.CHECKSUMS_NAME]
        files[release.CHECKSUMS_NAME] = release.checksums(files).encode()
    release.write_archive(path, files)


def rewrite_manifest(path: Path, change) -> None:
    name = f"{AI_FOLDER}/{build.MANIFEST_NAME}"
    facts = json.loads(read_archive(path)[name])
    change(facts)
    rewrite(path, {name: release.json_bytes(facts)})


def test_fetch_models_copies_only_what_the_release_ships(tmp_path, models_dir):
    bucket = FakeBucket(
        {
            f"models/{path.relative_to(models_dir).as_posix()}": path.read_bytes()
            for path in models_dir.rglob("*")
            if path.is_file()
        }
        | {"models/policy_v10.r8onnx": b"a candidate"}
    )
    out = tmp_path / "fetched"
    release.fetch_models(bucket, ALL_MODELS, out)
    fetched = {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()}
    assert fetched == {
        "policy_v9.r8onnx",
        "army_v9.r8army",
        "general_v9/manifest.json",
        "general_v9/general.bin",
        "general_v9/unit_classes.bin",
        "general_v9/maps.bin",
    }
    assert release.shipped_model_paths(ALL_MODELS, out).army_general == out / "general_v9"

    release.fetch_models(bucket, MODELS, tmp_path / "policy_only")
    assert [path.name for path in (tmp_path / "policy_only").iterdir()] == ["policy_v9.r8onnx"]


def test_fetch_models_names_a_missing_model(tmp_path):
    with pytest.raises(SystemExit, match=r"no models/policy_v9\.r8onnx"):
        release.fetch_models(FakeBucket({}), MODELS, tmp_path)


def test_archive_holds_the_ai_folder_and_what_a_player_needs(pack_release):
    out = pack_release(ALL_MODELS)
    assert sorted(path.name for path in out.iterdir()) == [
        "Reason8-v1.2.3-linux.zip",
        "Reason8-v1.2.3-windows.zip",
        "SHA256SUMS.txt",
    ]
    files = read_archive(out / "Reason8-v1.2.3-windows.zip")
    assert files[f"{AI_FOLDER}/SkirmishAI.dll"] == b"windows library"
    assert files[f"{AI_FOLDER}/onnxruntime.dll"] == b"windows runtime"
    assert f"{AI_FOLDER}/libSkirmishAI.so" not in files
    assert files[f"{AI_FOLDER}/reason8/policy.r8onnx"] == POLICY
    assert files[f"{AI_FOLDER}/reason8/army.r8army"] == ARMY_MODEL
    assert files[f"{AI_FOLDER}/reason8/army_general/general.bin"] == b"general contents"
    assert not any("vectors" in name for name in files)
    assert files["LuaUI/Widgets/reason8_markers.lua"] == release.MARKERS_WIDGET.read_bytes()
    # ours over the game's, and only the profile the bot is built on
    assert files[f"{AI_FOLDER}/script/hard/main.as"] != b"// stock\n"
    assert files[f"{AI_FOLDER}/config/hard/behaviour.json"] == b"// stock\n"
    assert not any("/easy/" in name for name in files)

    facts = json.loads(files[f"{AI_FOLDER}/reason8_build.json"])
    assert facts["release"] == {"version": "v1.2.3", "commit": "f" * 40, "test_models": False}
    assert facts["engine"] == f"recoil_{native.script_defaults()[0]}"
    assert "work_dir" not in facts["library"]


def test_same_inputs_give_the_same_archives(pack_release):
    first = (pack_release(MODELS) / release.CHECKSUMS_NAME).read_text()
    assert (pack_release(MODELS) / release.CHECKSUMS_NAME).read_text() == first


@pytest.mark.parametrize("models", [MODELS, ALL_MODELS])
def test_check_accepts_what_pack_writes(pack_release, models):
    manifests = release.check_release(pack_release(models), models, test_models=False)
    assert [facts["library"]["platform"] for facts in manifests.values()] == ["linux", "windows"]


@pytest.mark.parametrize("name", ["policy_v9.r8onnx", "army_v9.r8army"])
def test_a_model_cut_short_is_not_packed(pack_release, models_dir, tmp_path, name):
    path = models_dir / name
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(SystemExit, match=rf"cannot release .*{name}: payload length"):
        pack_release(ALL_MODELS)
    assert not (tmp_path / "dist").exists()


@pytest.mark.parametrize("name", ["policy_v9.r8onnx", "army_v9.r8army"])
def test_a_model_with_local_paths_is_not_packed_or_quoted(pack_release, models_dir, name):
    path = models_dir / name
    path.write_bytes(path.read_bytes() + b"/home/someone/export.py")
    with pytest.raises(SystemExit, match="paths of the machine that exported it") as refusal:
        pack_release(ALL_MODELS)
    assert "someone" not in str(refusal.value)


def test_pack_stops_when_the_game_changed_a_script_we_replace(pack_release, tmp_path):
    write(tmp_path / "game" / release.GAME_SIDE / "script/hard/main.as", b"// newer\n")
    with pytest.raises(SystemExit, match="script/hard/main.as"):
        pack_release(MODELS)


def test_check_finds_a_changed_file(pack_release):
    archive = pack_release(MODELS) / "Reason8-v1.2.3-linux.zip"
    rewrite(archive, {f"{AI_FOLDER}/AIInfo.lua": b"changed"}, fix_checksums=False)
    with pytest.raises(SystemExit, match="does not list the files"):
        release.check_archive(archive, MODELS, test_models=False)


@pytest.mark.parametrize(
    ("name", "content", "problem"),
    [
        ("AIInfo.lua", None, "AIInfo.lua is missing"),
        ("libSkirmishAI.so", b"another library", "libSkirmishAI.so is not the manifest's"),
        ("libonnxruntime.so.1", None, "libonnxruntime.so.1 is missing"),
        ("reason8/policy.r8onnx", b"", "policy.r8onnx is missing or empty"),
        ("reason8/policy.r8onnx", b"other weights", "policy.r8onnx is not the manifest's"),
        ("reason8/army.r8army", None, "army.r8army is missing"),
        ("reason8/army_general/maps.bin", None, "maps.bin is missing"),
        ("script/hard/reason8/next_order_table.as", None, "next_order_table.as is missing"),
    ],
)
def test_check_finds_a_wrong_ai_file(pack_release, name, content, problem):
    archive = pack_release(ALL_MODELS) / "Reason8-v1.2.3-linux.zip"
    rewrite(archive, {f"{AI_FOLDER}/{name}": content})
    with pytest.raises(SystemExit, match=problem):
        release.check_archive(archive, ALL_MODELS, test_models=False)


@pytest.mark.parametrize(
    ("section", "value", "problem"),
    [
        ("engine", "recoil_2020.01.01", "is for recoil_2020.01.01"),
        ("positions_with_role", 0, "positions without a role"),
        ("base_drift", ["script/hard/main.as"], "BARb changed"),
    ],
)
def test_check_finds_a_wrong_build(pack_release, section, value, problem):
    archive = pack_release(MODELS) / "Reason8-v1.2.3-linux.zip"
    rewrite_manifest(archive, lambda facts: facts.update({section: value}))
    with pytest.raises(SystemExit, match=problem):
        release.check_archive(archive, MODELS, test_models=False)


def test_check_refuses_a_library_of_other_sources(pack_release):
    archive = pack_release(MODELS) / "Reason8-v1.2.3-linux.zip"
    rewrite_manifest(archive, lambda facts: facts["library"].update(sources_current=False))
    with pytest.raises(SystemExit, match="another ai/native"):
        release.check_archive(archive, MODELS, test_models=False)


@pytest.mark.parametrize(
    ("shipped", "problem"),
    [
        (replace(MODELS, policy="policy_v10"), "policy is not policy_v10"),
        (replace(MODELS, army_model="army_v9"), "army_model is not army_v9"),
        (replace(MODELS, army_general="general_v9"), "army_general is not general_v9"),
    ],
)
def test_check_refuses_models_other_than_the_shipped(pack_release, shipped, problem):
    out = pack_release(MODELS)
    with pytest.raises(SystemExit, match=problem):
        release.check_release(out, shipped, test_models=False)


@pytest.mark.parametrize("models", [load_shipped_models(), ALL_MODELS])
def test_test_models_are_never_taken_for_a_release(pack_release, models):
    out = pack_release(models, test_models=True)
    assert (out / "Reason8-v1.2.3-test-models-linux.zip").is_file()
    release.check_release(out, models, test_models=True)
    with pytest.raises(SystemExit, match="holds test models"):
        release.check_release(out, models, test_models=False)


def test_check_needs_both_platforms(pack_release):
    out = pack_release(MODELS)
    linux = out / "Reason8-v1.2.3-linux.zip"
    (out / "Reason8-v1.2.3-windows.zip").unlink()
    with pytest.raises(SystemExit, match="does not list the archives"):
        release.check_release(out, MODELS, test_models=False)
    (out / release.CHECKSUMS_NAME).write_text(release.archive_checksums([linux]))
    with pytest.raises(SystemExit, match="linux"):
        release.check_release(out, MODELS, test_models=False)


def test_check_refuses_archives_of_different_builds(pack_release):
    out = pack_release(MODELS)
    linux, windows = sorted(out.glob("*.zip"))
    rewrite_manifest(windows, lambda facts: facts.update(game="Some Game test-2-def5678"))
    (out / release.CHECKSUMS_NAME).write_text(release.archive_checksums([linux, windows]))
    with pytest.raises(SystemExit, match="differ by more than the library"):
        release.check_release(out, MODELS, test_models=False)


def test_fetch_models_takes_the_records_that_the_bucket_has(tmp_path, models_dir):
    write_records(models_dir)
    files = {
        f"models/{path.relative_to(models_dir).as_posix()}": path.read_bytes()
        for path in models_dir.rglob("*")
        if path.is_file()
    }
    fetched = release.fetch_models(FakeBucket(files), ALL_MODELS, tmp_path / "fetched")
    records = [path for path in fetched if path.name.endswith("provenance.json")]
    assert [path.relative_to(tmp_path / "fetched").as_posix() for path in records] == [
        "policy_v9.provenance.json",
        "general_v9/provenance.json",
    ]
    assert all(path.is_file() for path in records)


def test_an_archive_says_how_everything_in_it_was_made(pack_release, models_dir):
    write_records(models_dir)
    out = pack_release(ALL_MODELS)
    record = read_provenance(out / "Reason8-v1.2.3-windows.zip")
    assert [(stage.part, stage.stage) for stage in record.stages] == [
        ("policy", "export"),
        ("army_general", "export"),
        ("library", "library"),
        ("release", "release"),
    ]
    assert record.not_recorded == ("army_model",)
    library, packing = record.stages[2:]
    tag, engine_commit = native.script_defaults()
    assert library.command == (
        f"ai/native/build.sh --platform windows <build-folder> {tag} {engine_commit}"
    )
    assert library.commit == packing.commit == "f" * 40
    assert library.outputs[0] == Artifact(name="SkirmishAI.dll", sha256=sha256(b"windows library"))
    assert packing.command == PACK_COMMAND

    notes = release.release_notes(release.check_release(out, ALL_MODELS, test_models=False))
    _, made = notes.split("<details><summary>Build and training commands</summary>")
    assert made.count("reason8 export policy_v9.r8onnx") == 1
    assert made.count(PACK_COMMAND) == 1
    assert "--platform linux" in made
    assert "--platform windows" in made
    assert "#### Army model\n\nnot recorded (legacy model)" in made
    assert made.rstrip().endswith("</details>")


def test_models_without_a_record_are_released(pack_release):
    out = pack_release(MODELS)
    notes = release.release_notes(release.check_release(out, MODELS, test_models=False))
    assert "#### Policy\n\nnot recorded (legacy model)" in notes
    assert "Army general\n" not in notes


@pytest.mark.parametrize(
    ("record", "problem"),
    [
        (b"{}", "not a reason8.provenance/1 record"),
        (Provenance(stages=(Stage(stage="export"),)).to_bytes(), "it is not of this policy"),
        (
            b'{"format": "reason8.provenance/1", "stages": '
            b'[{"stage": "export", "command": "reason8 policy export /home/alice/v9.pt"}]}',
            r"stages\[0\].command holds a local filesystem path",
        ),
    ],
)
def test_a_wrong_record_is_not_packed_or_quoted(pack_release, models_dir, record, problem):
    (models_dir / "policy_v9.provenance.json").write_bytes(record)
    with pytest.raises(SystemExit, match=problem) as refusal:
        pack_release(MODELS)
    assert "alice" not in str(refusal.value)


def without_stages(record: Provenance, part: str) -> Provenance:
    return replace(record, stages=tuple(stage for stage in record.stages if stage.part != part))


def with_policy_of(record: Provenance, sha256: str) -> Provenance:
    policy, *others = record.stages
    policy = replace(policy, outputs=(Artifact(name="policy", sha256=sha256),))
    return replace(record, stages=(policy, *others))


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda record: None, "is missing or empty"),
        (lambda record: b"{}", "is not valid"),
        (
            lambda record: record.to_bytes().replace(b"reason8 export", b"/home/alice/export"),
            "holds a local filesystem path",
        ),
        (lambda record: without_stages(record, "policy"), "does not say how the policy was made"),
        (lambda record: with_policy_of(record, "0" * 64), "is of another policy"),
        (lambda record: without_stages(record, "library"), "is of another library"),
        (lambda record: without_stages(record, "release"), "is of another release"),
    ],
)
def test_check_finds_a_wrong_provenance(pack_release, models_dir, change, problem):
    write_records(models_dir)
    archive = pack_release(MODELS) / "Reason8-v1.2.3-linux.zip"
    changed = change(read_provenance(archive))
    content = changed.to_bytes() if isinstance(changed, Provenance) else changed
    rewrite(archive, {"provenance.json": content})
    with pytest.raises(SystemExit, match=problem):
        release.check_archive(archive, MODELS, test_models=False)


def test_check_refuses_archives_whose_models_were_made_differently(pack_release, models_dir):
    write_records(models_dir)
    out = pack_release(MODELS)
    linux, windows = sorted(out.glob("*.zip"))
    content = read_provenance(windows).to_bytes()
    rewrite(windows, {"provenance.json": content.replace(b"reason8 export", b"another command")})
    (out / release.CHECKSUMS_NAME).write_text(release.archive_checksums([linux, windows]))
    with pytest.raises(SystemExit, match="made differently"):
        release.check_release(out, MODELS, test_models=False)


class ExportsThePolicy(test_pipeline.Steps):
    """A retraining whose files `bot promote` and a release accept."""

    def __call__(self, command):
        code = super().__call__(command)
        args = cli.make_parser().parse_args(command)
        header_length = int.from_bytes(POLICY[8:12], "little")
        header = json.loads(POLICY[12 : 12 + header_length])
        match args.action:
            case "train":
                training = {"trained_at": header.get("training", {}).get("trained_at")}
                torch.save(
                    {"name": header["name"], "training": training}, args.out / f"{args.name}.pt"
                )
            case "export":
                args.out.write_bytes(POLICY)
            case "vectors":
                args.out.write_text(json.dumps({"decisions": [{}]}))
        return code


def test_every_command_from_the_samples_to_the_release_is_published(
    pack_release, tmp_path, monkeypatch
):
    data = test_pipeline.write_data(tmp_path / "data", monkeypatch)
    steps = ExportsThePolicy()
    assert test_pipeline.retrain(data, "--rebuild-samples", steps=steps)[0] == 0

    report = tmp_path / "scoreboard.json"
    scoreboard = ["reason8", "eval", "scoreboard", str(data / "eval" / "v9"), f"--json={report}"]
    overall = {"wins": 30, "losses": 10, "draws": 8, "wilson95": [0.48, 0.75]}
    scores = {
        "command": provenance.sanitize_command(scoreboard),
        "code": provenance.code_version(),
        "candidate": {
            "sha256": {
                "engine": sha256(b"engine"),
                "library": sha256(b"library"),
                "policy": sha256(POLICY),
            },
            "played": {"policy": sha256(POLICY)},
            "opponent": "BARb",
            "seeds": [111],
            "checks": {"games": 48, "passed": 48},
            "results": {"Overall": overall},
        },
    }
    report.write_text(json.dumps(scores))
    candidate = data / "run" / "candidate.r8onnx"
    promotion = ["bot", "promote", f"--policy={candidate}", "--name=policy_v9"]
    assert cli.main([*promotion, f"--benchmark={report}"]) == 0

    bucket = FakeBucket(
        {
            path.relative_to(data).as_posix(): path.read_bytes()
            for path in (data / "models").rglob("policy_v9*")
        }
    )
    fetched = tmp_path / "fetched"
    release.fetch_models(bucket, MODELS, fetched)
    out = pack_release(MODELS, models=release.shipped_model_paths(MODELS, fetched))
    notes = release.release_notes(release.check_release(out, MODELS, test_models=False))

    expected = [*test_pipeline.STEPS, "benchmark", "library", "release"]
    for archive in out.glob("*.zip"):
        content = read_archive(archive)["provenance.json"]
        assert str(tmp_path).encode() not in content
        record = Provenance.from_bytes(content)
        assert [stage.stage for stage in record.stages] == expected
        assert all(stage.command and stage.command in notes for stage in record.stages)
        assert all(stage.commit for stage in record.stages)
    assert "reason8 policy train --samples=$DATA_DIR/cache/" in notes
    assert "reason8 eval scoreboard $DATA_DIR/eval/v9 --json=<scoreboard.json>" in notes
    assert "30-10-8 (W-L-D) in 48 games against BARb" in notes
    assert str(tmp_path) not in notes


def test_release_notes_name_the_engine_the_models_and_every_hash(pack_release):
    out = pack_release(ALL_MODELS)
    notes = release.release_notes(release.check_release(out, ALL_MODELS, test_models=False))
    assert f"recoil_{native.script_defaults()[0]}" in notes
    assert "Some Game test-1-abc1234" in notes
    assert f"`policy_v9`: `{sha256(POLICY)}`" in notes
    assert f"`general_v9/general.bin`: `{sha256(b'general contents')}`" in notes
    for archive in out.glob("*.zip"):
        assert f"`{archive.name}`: `{sha256(archive.read_bytes())}`" in notes
    assert "test networks" not in notes
