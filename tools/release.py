"""Put the Reason8 AI into one archive per platform for a GitHub release, and check them.

    uv run python -m tools.release models MODELS       # from the bucket, REASON8_S3_URI
    uv run python -m tools.release pack --version v1.0.0 --models MODELS \\
        --game "Beyond All Reason test-32018-ad135b9" --game-source BAR_CHECKOUT \\
        --library LINUX_BUILD --library WINDOWS_BUILD --notices ORT_NOTICES \\
        --out dist
    uv run python -m tools.release check dist --notes release-notes.md

`.github/workflows/release.yml` runs them (docs/reference/workflows.md, "Cutting a release").

The AI folder is the one `reason8 bot build` installs, put together by the same code
(`reason8.bot.build.assemble`) without an installed engine or game: of the engine the build
takes only BARb's library, which ours replaces, and of the game only BARb's scripts and
configs, which GAME_SOURCE, a checkout of BAR at the game version's commit, holds as well.
Each LIBRARY is a build folder of ai/native/build.sh.

`pack --test-models` takes the small random networks of tests/models instead of the models
that reason8/bot/shipped_models.toml names, to try all of this without the bucket. `check`
refuses such an archive unless it is given `--test-models` too.

Each archive holds `provenance.json` (`reason8.bot.provenance`): the commands, commits and
hashes behind its models, its library and the archive itself. The models' part is what
`reason8 bot promote` put next to them in the bucket. A model without it is still released.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from reason8.bot import build, promote, provenance
from reason8.bot import library as native
from reason8.bot.local_paths import LOCAL_PATH_PATTERN
from reason8.bot.provenance import (
    LIBRARY_PART,
    MODEL_PARTS,
    RELEASE_PART,
    Artifact,
    Provenance,
    Stage,
)
from reason8.bot.shipped_models import (
    ARMY_MODEL_SUFFIX,
    NO_MODEL,
    POLICY_SUFFIX,
    ShippedModels,
    load_shipped_models,
)
from reason8.data import storage
from reason8.game.maps import fetch_map_list, load_map_list
from reason8.paths import REPO_ROOT

PROFILE = build.PROFILE
GAME_SIDE = Path("luarules/configs/BARb/stable")
MARKERS_WIDGET = REPO_ROOT / "ai" / "lua" / "reason8_markers.lua"
MARKERS_WIDGET_NAME = "LuaUI/Widgets/reason8_markers.lua"
INSTALL_NAME = "INSTALL.md"
CHECKSUMS_NAME = "SHA256SUMS.txt"
TEST_MODELS = REPO_ROOT / "tests" / "models"
REPOSITORY = "https://github.com/nineinchnick/reason8"
#: What the scripts and the library read besides the models, in the AI folder.
REQUIRED_AI_FILES = (
    "AIInfo.lua",
    "AIOptions.lua",
    f"script/{PROFILE}/main.as",
    f"script/{PROFILE}/{build.LIVE_STATE}",
    f"script/{PROFILE}/{build.NEXT_ORDER_TABLE}",
    f"script/{PROFILE}/{build.REACTION_TABLE}",
    build.FACTORY_COUNTS,
)
#: The oldest date a zip can hold: with one date for every file, the same files give the
#: same archive.
ZIP_DATE = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True, kw_only=True)
class ModelPaths:
    policy: Path
    army_model: Path | None
    army_general: Path | None


def fetch_models(bucket: storage.Bucket, models: ShippedModels, directory: Path) -> list[Path]:
    """Copy the release's models from the bucket's models/ into `directory`, each with the
    record of how it was made when the bucket has one."""

    def fetch_if_there(name: str) -> list[Path]:
        content = bucket.read(f"models/{name}")
        if content is None:
            return []
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return [path]

    def fetch(name: str) -> Path:
        if found := fetch_if_there(name):
            return found[0]
        raise SystemExit(f"the bucket has no models/{name}: `reason8 sync push models`")

    def fetch_record(model: str) -> list[Path]:
        return fetch_if_there(provenance.companion(Path(model)).as_posix())

    names = [f"{models.policy}{POLICY_SUFFIX}"]
    if models.army_model != NO_MODEL:
        names.append(f"{models.army_model}{ARMY_MODEL_SUFFIX}")
    fetched = [path for name in names for path in (fetch(name), *fetch_record(name))]
    if models.army_general != NO_MODEL:
        manifest = fetch(f"{models.army_general}/{build.ARMY_GENERAL_MANIFEST}")
        entries = build.model_files(json.loads(manifest.read_bytes()))
        fetched += [manifest, *(fetch(f"{models.army_general}/{row['file']}") for row in entries)]
        fetched += fetch_record(models.army_general)
    return fetched


def shipped_model_paths(models: ShippedModels, directory: Path) -> ModelPaths:
    def named(name: str, suffix: str = "") -> str:
        return NO_MODEL if name == NO_MODEL else str(directory.resolve() / f"{name}{suffix}")

    paths = ModelPaths(
        policy=build.find_policy(named(models.policy, POLICY_SUFFIX)),
        army_model=build.find_army_model(named(models.army_model, ARMY_MODEL_SUFFIX)),
        army_general=build.find_army_general(named(models.army_general)),
    )
    # The general's manifest has its files' hashes, which the build checks. Nothing else
    # opens these two before a player's game does.
    for kind, path in (
        (promote.POLICY_KIND, paths.policy),
        (promote.ARMY_MODEL_KIND, paths.army_model),
    ):
        if path is None:
            continue
        if LOCAL_PATH_PATTERN.search(path.read_bytes()):
            # without the path: the log of a release's run is public
            raise SystemExit(
                f"cannot release {path.name}: it holds paths of the machine that exported it. "
                "Export the model again and push it to the bucket"
            )
        try:
            promote.validate_candidate(kind=kind, source=path, allow_no_vectors=True)
        except ValueError as error:
            raise SystemExit(f"cannot release {error}") from error
    return paths


def random_model_paths(models: ShippedModels) -> ModelPaths:
    """The test vectors' small random networks, one for each kind of model the release ships."""
    return ModelPaths(
        policy=TEST_MODELS / "policy_attention_vectors.r8onnx",
        army_model=None if models.army_model == NO_MODEL else TEST_MODELS / "army_vectors.r8army",
        army_general=None if models.army_general == NO_MODEL else TEST_MODELS / "army_general",
    )


def pack(
    *,
    version: str,
    commit: str,
    command: str,
    game: str,
    game_source: Path,
    library_dir: Path,
    models: ModelPaths,
    test_models: bool,
    notices: Path,
    roles: Mapping[tuple[str, str], str],
    out: Path,
) -> Path:
    """Write one platform's archive, the platform of the library in `library_dir`."""
    tag, _ = native.script_defaults()
    library_manifest = native.read_manifest(library_dir)
    if library_manifest is None:
        raise SystemExit(f"{library_dir} has no {native.MANIFEST_NAME} of build.sh")
    platform = native.manifest_platform(library_manifest)
    with tempfile.TemporaryDirectory() as scratch:
        # as much of an engine as the build reads: BARb's folder with the library to replace
        engine_dir = Path(scratch) / f"recoil_{tag}"
        base_ai_dir = engine_dir / build.BASE_AI
        base_ai_dir.mkdir(parents=True)
        (base_ai_dir / native.LIBRARY_NAMES[platform]).touch()
        ai_files, facts = build.assemble(
            base_ai_dir=base_ai_dir,
            game_side=read_game_side(game_source),
            source_dir=build.DEFAULT_SOURCE,
            profile=PROFILE,
            library=native.find_library(str(library_dir), engine_dir),
            roles=roles,
            policy=models.policy,
            army_model=models.army_model,
            army_general=models.army_general,
        )
    del facts["library"]["work_dir"]  # a path of the machine that packs
    facts = {
        "release": {"version": version, "commit": commit, "test_models": test_models},
        "engine": engine_dir.name,
        "game": game,
        **facts,
    }
    ai_files[build.MANIFEST_NAME] = json_bytes(facts)

    ai_folder = f"{facts['short_name']}/{facts['version']}"
    files = {f"{ai_folder}/{name}": content for name, content in ai_files.items()}
    files[provenance.FILE_NAME] = release_provenance(facts, models, command=command).to_bytes()
    files[MARKERS_WIDGET_NAME] = MARKERS_WIDGET.read_bytes()
    files[INSTALL_NAME] = install_text(facts).encode()
    files["LICENSE"] = (REPO_ROOT / "LICENSE").read_bytes()
    for notice in sorted(notices.iterdir()):
        files[f"licenses/onnxruntime/{notice.name}"] = notice.read_bytes()
    files[CHECKSUMS_NAME] = checksums(files).encode()

    out.mkdir(parents=True, exist_ok=True)
    models_note = "-test-models" if test_models else ""
    archive = out / f"Reason8-{version}{models_note}-{platform}.zip"
    write_archive(archive, files)
    return archive


def release_provenance(facts: dict, models: ModelPaths, *, command: str) -> Provenance:
    """How everything in one platform's archive was made, from the build's `facts`, the
    records next to the models and the packing's own `command`."""
    stages: list[Stage] = []
    not_recorded = []
    shipped = shipped_hashes(facts)
    for part, sha256 in shipped.items():
        path = provenance.companion(getattr(models, part))
        if not path.is_file():
            not_recorded.append(part)
            continue
        try:
            record = Provenance.from_bytes(path.read_bytes())
        except ValueError as error:
            raise SystemExit(f"cannot release {path.name} of the {part}: {error}") from error
        if not record.names(sha256):
            raise SystemExit(f"cannot release {path.name}: it is not of this {part}")
        stages += [replace(stage, part=part) for stage in record.stages]

    library = facts["library"]
    platform, commit = library["platform"], facts["release"]["commit"]
    stages.append(
        Stage(
            part=LIBRARY_PART,
            stage="library",
            command=f"ai/native/build.sh --platform {platform} <build-folder> "
            f"{library['engine_tag']} {library['engine_commit']}",
            commit=commit if library["sources_current"] else None,
            inputs=(Artifact(name="ai/native", sha256=library["sources_sha256"]),),
            outputs=(
                Artifact(name=native.LIBRARY_NAMES[platform], sha256=library["library_sha256"]),
                Artifact(
                    name=native.RUNTIME_LIBRARY_NAMES[platform],
                    sha256=library["runtime_library_sha256"],
                ),
            ),
            summary=f"for {platform}, engine {library['engine_tag']}",
        )
    )
    stages.append(
        Stage(
            part=RELEASE_PART,
            stage="release",
            command=command,
            commit=commit,
            inputs=tuple(Artifact(name=part, sha256=sha256) for part, sha256 in shipped.items()),
            summary=f"{facts['release']['version']} for {facts['engine']} and {facts['game']}",
        )
    )
    return Provenance(stages=tuple(stages), not_recorded=tuple(not_recorded))


def shipped_hashes(facts: dict) -> dict[str, str]:
    """The SHA-256 by which the provenance knows each model of a build: of the file, or of the
    manifest of an army general's files."""
    hashes = {part: facts[part]["sha256"] for part in ("policy", "army_model") if facts[part]}
    if facts["army_general"]:
        manifest = facts["army_general"]["files"][build.ARMY_GENERAL_MANIFEST]
        hashes["army_general"] = manifest["sha256"]
    return hashes


def read_game_side(game_source: Path) -> dict[str, bytes]:
    """BARb's files of a checkout of the game, as `reason8.game.package.read_package` gives
    an installed game's."""
    root = game_source / GAME_SIDE
    files = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    if not files:
        raise SystemExit(f"no {GAME_SIDE} in {game_source}")
    return files


def json_bytes(facts: dict) -> bytes:
    return (json.dumps(facts, indent=1) + "\n").encode()


def checksums(files: Mapping[str, bytes]) -> str:
    """The lines `sha256sum --check` reads."""
    return "".join(f"{build.sha256(files[name])}  {name}\n" for name in sorted(files))


def write_archive(path: Path, files: Mapping[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(files):
            entry = zipfile.ZipInfo(name, ZIP_DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, files[name])


def check_archive(path: Path, models: ShippedModels, *, test_models: bool) -> dict:
    """The build manifest of a release archive, after reading the archive back and checking
    that it is whole and holds what the manifest says and a player needs."""

    def require(condition: bool, problem: str) -> None:
        if not condition:
            raise SystemExit(f"{path}: {problem}")

    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    listed = files.pop(CHECKSUMS_NAME, b"").decode()
    require(listed == checksums(files), f"{CHECKSUMS_NAME} does not list the files as they are")

    manifests = [name for name in files if PurePosixPath(name).name == build.MANIFEST_NAME]
    require(len(manifests) == 1, f"expected one {build.MANIFEST_NAME}, found {manifests}")
    facts = json.loads(files[manifests[0]])
    ai_folder = f"{facts['short_name']}/{facts['version']}"
    require(manifests[0] == f"{ai_folder}/{build.MANIFEST_NAME}", f"no {ai_folder} folder")
    ai_files = {
        name.removeprefix(f"{ai_folder}/"): content
        for name, content in files.items()
        if name.startswith(f"{ai_folder}/")
    }
    for name in REQUIRED_AI_FILES:
        require(bool(ai_files.get(name)), f"{ai_folder}/{name} is missing or empty")
    for name in (MARKERS_WIDGET_NAME, INSTALL_NAME, "LICENSE"):
        require(bool(files.get(name)), f"{name} is missing or empty")
    require(
        any(name.startswith("licenses/onnxruntime/") for name in files),
        "ONNX Runtime's licence is missing",
    )

    def require_content(name: str, sha256: str) -> None:
        content = ai_files.get(name)
        require(bool(content), f"{ai_folder}/{name} is missing or empty")
        require(build.sha256(content) == sha256, f"{ai_folder}/{name} is not the manifest's")

    tag, commit = native.script_defaults()
    library = facts["library"]
    platform = library["platform"]
    require(path.stem.endswith(f"-{platform}"), f"holds a {platform} library")
    require(facts["engine"] == f"recoil_{tag}", f"is for {facts['engine']}, not engine {tag}")
    require(
        (library["engine_tag"], library["engine_commit"]) == (tag, commit),
        f"the library was not built for engine {tag}",
    )
    require(library["sources_current"], "the library was built from another ai/native")
    require_content(native.LIBRARY_NAMES[platform], library["library_sha256"])
    require_content(native.RUNTIME_LIBRARY_NAMES[platform], library["runtime_library_sha256"])

    require(not facts["base_drift"], f"BARb changed {facts['base_drift']}")
    require(
        0 < facts["usual_metal_spot_positions"] == facts["positions_with_role"],
        "start positions without a role: the map list was not read",
    )

    require(
        facts["release"]["test_models"] == test_models,
        "holds test models" if not test_models else "does not hold test models",
    )
    for kind, installed in (("policy", build.POLICY), ("army_model", build.ARMY_MODEL)):
        choice, model = getattr(models, kind), facts[kind]
        require((model is None) == (choice == NO_MODEL), f"{kind} is not {choice}")
        if model is not None:
            require(test_models or model["name"] == choice, f"{kind} is not {choice}")
            require_content(installed, model["sha256"])
    general = facts["army_general"]
    choice = models.army_general
    require((general is None) == (choice == NO_MODEL), f"army_general is not {choice}")
    if general is not None:
        require(test_models or general["name"] == choice, f"army_general is not {choice}")
        for name, entry in general["files"].items():
            require_content(f"{build.ARMY_GENERAL}/{name}", entry["sha256"])
    if problem := provenance_problem(files.get(provenance.FILE_NAME), facts):
        raise SystemExit(f"{path}: {provenance.FILE_NAME} {problem}")
    return facts


def provenance_problem(content: bytes | None, facts: dict) -> str | None:
    """What is wrong with an archive's provenance, given its build manifest."""
    if not content:
        return "is missing or empty"
    try:
        record = Provenance.from_bytes(content)
    except ValueError as error:
        return f"is not valid: {error}"

    def of(part: str) -> Provenance:
        return Provenance(stages=tuple(s for s in record.stages if s.part == part))

    shipped = shipped_hashes(facts)
    for part in MODEL_PARTS:
        recorded = bool(of(part).stages)
        if (recorded or part in record.not_recorded) != (part in shipped):
            return f"does not say how the {part} was made"
        if recorded and not of(part).names(shipped[part]):
            return f"is of another {part}"
    if not of(LIBRARY_PART).names(facts["library"]["library_sha256"]):
        return "is of another library"
    if [stage.commit for stage in of(RELEASE_PART).stages] != [facts["release"]["commit"]]:
        return "is of another release"
    return None


def archive_provenance(path: Path) -> Provenance:
    with zipfile.ZipFile(path) as archive:
        return Provenance.from_bytes(archive.read(provenance.FILE_NAME))


def check_release(directory: Path, models: ShippedModels, *, test_models: bool) -> dict:
    """The build manifest of each platform's archive in `directory`, after checking them and
    the checksums beside them."""
    archives = sorted(directory.glob("*.zip"))
    checksums_file = directory / CHECKSUMS_NAME
    if not checksums_file.is_file() or checksums_file.read_text() != archive_checksums(archives):
        raise SystemExit(f"{checksums_file} does not list the archives as they are")
    manifests = {
        archive: check_archive(archive, models, test_models=test_models) for archive in archives
    }
    platforms = sorted(facts["library"]["platform"] for facts in manifests.values())
    if platforms != sorted(native.LIBRARY_NAMES):
        raise SystemExit(f"{directory} has archives for {platforms}")
    shared = [
        {name: value for name, value in facts.items() if name not in ("library", "engine_files")}
        for facts in manifests.values()
    ]
    if any(facts != shared[0] for facts in shared):
        raise SystemExit(f"the archives in {directory} differ by more than the library")
    models_made = [
        [stage for stage in archive_provenance(path).stages if stage.part in MODEL_PARTS]
        for path in manifests
    ]
    if any(stages != models_made[0] for stages in models_made):
        raise SystemExit(f"the archives in {directory} say that their models were made differently")
    return manifests


def archive_checksums(archives: list[Path]) -> str:
    return checksums({archive.name: archive.read_bytes() for archive in archives})


def model_rows(facts: dict) -> list[tuple[str, str]]:
    """(name, SHA-256) of every model file a build holds."""
    rows = [(m["name"], m["sha256"]) for m in (facts["policy"], facts["army_model"]) if m]
    general = facts["army_general"]
    if general:
        rows += [
            (f"{general['name']}/{name}", entry["sha256"])
            for name, entry in general["files"].items()
        ]
    return rows


def install_text(facts: dict) -> str:
    """How a player installs the archive this text is in, one line a paragraph: GitHub shows
    the line breaks of a release's text."""
    engine, release = facts["engine"], facts["release"]
    warning = (
        "**These archives hold small random test networks. The AI does not play sensibly.**\n\n"
        if release["test_models"]
        else ""
    )
    markers_use = (
        "The army general, which commands the army by default, can read the points your allies "
        "mark on the map."
        if facts["army_general"]
        else "This release holds no army general, the only part that reads the points your "
        "allies mark on the map, so it does not use them."
    )
    return f"""# Installing Reason8 {release["version"]}

{warning}`<BAR data>` is the folder of your BAR install that holds `engine/` and `infolog.txt`. \
This release works only with the engine `{engine}`.

1. Check that `<BAR data>/engine/{engine}/AI/Skirmish/` exists. If the game has moved to \
a newer engine, use a release built for that engine.
2. Delete an older `Reason8` folder there. Then copy the archive's `Reason8` folder into it.
3. In BAR's settings, turn off "Simple AI list". It hides AIs the lobby does not know.
4. Add the AI `Reason8` to a skirmish or a lobby you host.

When BAR updates its engine, it replaces the engine folder and the AI in it. Install a \
release for the new engine then.

## Optional: your teammates' map points

{markers_use} Reading them needs a widget on the machine that hosts the \
game. Install it only if you trust every widget you run: it also passes on what a widget \
draws for you alone.

Copy `{MARKERS_WIDGET_NAME}` to \
`<BAR data>/{MARKERS_WIDGET_NAME}`. Then enable **Reason8 markers** in the game's \
widget list.

## Checksums and source

To check the files, run `sha256sum --check {CHECKSUMS_NAME}` in the unpacked archive.

Reason8 is free software under GPL-2.0-or-later. Its source is at \
{REPOSITORY}/tree/{release["commit"]}. \
`ai/native/build.sh` there builds the library from the engine's commit \
`{facts["library"]["engine_commit"]}`.
"""


def release_notes(manifests: Mapping[Path, dict]) -> str:
    """The GitHub release's text, from the checked archives."""
    facts = next(iter(manifests.values()))
    archives = "\n".join(f"- `{path.name}`: `{build.file_sha256(path)}`" for path in manifests)
    models = "\n".join(f"- `{name}`: `{sha256}`" for name, sha256 in model_rows(facts))
    return f"""{install_text(facts)}
## What is inside

- Engine: `{facts["engine"]}`
- BARb's scripts from: `{facts["game"]}`

SHA-256 of the archives, also in `{CHECKSUMS_NAME}`:

{archives}

SHA-256 of the models:

{models}

How the models and the archives were made, also in each archive's \
`{provenance.FILE_NAME}` with the full hashes:

<details><summary>Build and training commands</summary>

{provenance.render_markdown(joint_provenance(manifests))}

</details>
"""


def joint_provenance(archives: Iterable[Path]) -> Provenance:
    """The stages of all `archives`, those that they share once."""
    joint = Provenance()
    for record in map(archive_provenance, archives):
        joint = replace(joint, not_recorded=record.not_recorded)
        for stage in record.stages:
            joint = joint.with_stage(stage)
    return joint


def head_commit() -> str:
    command = ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def run_models(args: argparse.Namespace) -> None:
    bucket = storage.configured_bucket()
    if bucket is None:
        raise SystemExit(f"no S3 location: set {storage.S3_URI_VARIABLE}")
    for path in fetch_models(bucket, load_shipped_models(), args.directory):
        print(f"{build.file_sha256(path)}  {path.relative_to(args.directory)}")


def run_pack(args: argparse.Namespace) -> None:
    models = load_shipped_models()
    paths = (
        random_model_paths(models) if args.test_models else shipped_model_paths(models, args.models)
    )
    roles = build.position_roles(load_map_list(fetch_map_list()))
    command = provenance.sanitize_command(["python", "-m", "tools.release", *sys.argv[1:]])
    archives = [
        pack(
            version=args.version,
            commit=head_commit(),
            command=command,
            game=args.game,
            game_source=args.game_source,
            library_dir=library_dir,
            models=paths,
            test_models=args.test_models,
            notices=args.notices,
            roles=roles,
            out=args.out,
        )
        for library_dir in args.library
    ]
    (args.out / CHECKSUMS_NAME).write_text(archive_checksums(sorted(archives)))


def run_check(args: argparse.Namespace) -> None:
    manifests = check_release(args.directory, load_shipped_models(), test_models=args.test_models)
    notes = release_notes(manifests)
    if args.notes:
        args.notes.write_text(notes)
    print(notes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)

    models = commands.add_parser("models", help="copy the release's models from the bucket")
    models.add_argument("directory", type=Path)
    models.set_defaults(run=run_models)

    pack_parser = commands.add_parser("pack", help="write the archives and their checksums")
    pack_parser.add_argument("--version", required=True, help="the release's tag")
    pack_parser.add_argument("--game", required=True, help="the game version's name")
    pack_parser.add_argument("--game-source", type=Path, required=True, metavar="CHECKOUT")
    pack_parser.add_argument("--library", type=Path, action="append", required=True, metavar="DIR")
    pack_parser.add_argument("--notices", type=Path, required=True, metavar="DIR")
    pack_parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    source = pack_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--models", type=Path, metavar="DIR", help="where `models` put them")
    source.add_argument("--test-models", action="store_true")
    pack_parser.set_defaults(run=run_pack)

    check = commands.add_parser("check", help="check the archives and write the release's text")
    check.add_argument("directory", type=Path)
    check.add_argument("--notes", type=Path, metavar="FILE", help="write the release's text here")
    check.add_argument("--test-models", action="store_true")
    check.set_defaults(run=run_check)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
