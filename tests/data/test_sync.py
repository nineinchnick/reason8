"""Tests for ``reason8 sync`` against moto's in-memory S3 (no network, no real AWS)."""

import json
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from reason8 import cli
from reason8.bot.build import army_general_files
from reason8.data.download import MANIFEST_NAME, manifest_bytes, merge_manifests, read_manifest
from reason8.data.storage import MULTIPART_SIZE, Bucket, configured_bucket
from reason8.data.sync import (
    PULL,
    PUSH,
    current_state_area,
    dataset_families,
    is_area_name,
    newest_complete,
    sample_families,
    sync_area,
)
from reason8.paths import LayoutError, partitioned_name
from reason8.replays.parse import index_text, merge_indexes, parse_index
from reason8.replays.tables import INDEX_NAME

NEW = "2026-11-01_10-00-00-000_new.sdfz"
SAME = "2026-11-01_11-00-00-000_same.sdfz"
GROWN = "2026-11-02_10-00-00-000_grown.sdfz"
ONLY_IN_BUCKET = "2026-11-03_10-00-00-000_only.sdfz"


def put(bucket, relative_path, data):
    bucket.client.put_object(Bucket=bucket.name, Key=bucket.key(relative_path), Body=data)


def all_keys(bucket):
    response = bucket.client.list_objects_v2(Bucket=bucket.name)
    return sorted(listed["Key"] for listed in response.get("Contents", []))


def write(directory, name, data):
    """Write a data file into its date partition under ``directory``."""
    path = directory / partitioned_name(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def manifest_row(match_id, status="ok", updated_at=datetime(2026, 11, 1, tzinfo=UTC)):
    return {
        "match_id": match_id,
        "replay_file_name": f"{match_id}.sdfz",
        "status": status,
        "attempts": 1,
        "updated_at": updated_at,
    }


def sync(bucket, data_directory, area_name, direction, **options):
    return sync_area(
        bucket,
        area_name,
        direction,
        data_directory=data_directory,
        log=lambda _: None,
        **options,
    )


def test_bucket_uri():
    assert Bucket("s3://name", client=object()).key("replays/a.sdfz") == "replays/a.sdfz"
    with_prefix = Bucket("s3://name/some/prefix/", client=object())
    assert (with_prefix.name, with_prefix.key("parsed/b")) == ("name", "some/prefix/parsed/b")


@pytest.mark.parametrize("uri", ["name", "https://name"])
def test_bucket_requires_s3_scheme(uri):
    with pytest.raises(ValueError, match="starts with s3://"):
        Bucket(uri, client=object())


def test_bucket_requires_a_name():
    with pytest.raises(ValueError, match="no bucket name"):
        Bucket("s3://", client=object())


def test_delete_keeps_the_last_partial_request():
    client = Mock()
    client.delete_objects.return_value = {}
    bucket = Bucket("s3://name/prefix", client=client)
    paths = [f"replays/{index}" for index in range(1001)]

    bucket.delete(paths)

    requests = client.delete_objects.call_args_list
    assert len(requests) == 2
    for request, batch in zip(requests, (paths[:1000], paths[1000:]), strict=True):
        assert request.kwargs["Delete"]["Objects"] == [{"Key": f"prefix/{path}"} for path in batch]


def test_s3_is_opt_in(monkeypatch):
    monkeypatch.delenv("REASON8_S3_URI", raising=False)
    assert configured_bucket() is None
    monkeypatch.setenv("REASON8_S3_URI", "s3://from-environment")
    assert configured_bucket().name == "from-environment"
    assert configured_bucket("s3://from-option").name == "from-option"


def test_sync_without_a_bucket_fails(monkeypatch, capsys):
    monkeypatch.delenv("REASON8_S3_URI", raising=False)
    assert cli.main(["sync", "push"]) == 2
    assert "REASON8_S3_URI" in capsys.readouterr().err


def test_push_copies_new_and_changed_files_and_deletes_nothing(bucket, tmp_path):
    replays = tmp_path / "replays"
    write(replays, NEW, b"new replay")
    write(replays, SAME, b"same")
    write(replays, GROWN, b"complete replay")
    write(replays, GROWN + ".part", b"half")
    write(replays, "notes.txt", b"not data")
    # in a partition that is not its own: not copied
    (replays / "date=2026-11-02" / "2026-11-05_10-00-00-000_misplaced.sdfz").write_bytes(b"x")
    put(bucket, f"replays/{partitioned_name(SAME)}", b"SAME")  # same size: not copied
    put(bucket, f"replays/{partitioned_name(GROWN)}", b"truncated")
    put(bucket, f"replays/{partitioned_name(ONLY_IN_BUCKET)}", b"kept")

    summary = sync(bucket, tmp_path, "replays", PUSH)

    assert (summary.files, summary.already_there, summary.copied) == (3, 1, 2)
    assert summary.bytes == len(b"new replay") + len(b"complete replay")
    assert bucket.read(f"replays/date=2026-11-01/{NEW}") == b"new replay"
    assert bucket.read(f"replays/date=2026-11-02/{GROWN}") == b"complete replay"
    assert bucket.read(f"replays/date=2026-11-01/{SAME}") == b"SAME"
    assert all_keys(bucket) == [
        f"shared/replays/date=2026-11-01/{NEW}",
        f"shared/replays/date=2026-11-01/{SAME}",
        f"shared/replays/date=2026-11-02/{GROWN}",
        f"shared/replays/date=2026-11-03/{ONLY_IN_BUCKET}",
    ]
    again = sync(bucket, tmp_path, "replays", PUSH)
    assert (again.already_there, again.copied, again.merged) == (3, 0, [])


def test_pull_copies_missing_files_and_deletes_nothing(bucket, tmp_path):
    first, second = "2026-11-01.games.parquet", "2026-11-02.games.parquet"
    put(bucket, f"tables/{partitioned_name(first)}", b"games a")
    put(bucket, f"tables/{partitioned_name(second)}", b"games b")
    put(bucket, "tables/date=2026-11-01/2026-11-01_old.json.zst", b"earlier format")
    put(bucket, "tables/date=2026-11-01/nested/2026-11-01.chat.parquet", b"in a subdirectory")
    put(bucket, f"replays/{partitioned_name('2026-11-01_a.sdfz')}", b"another area")
    tables_dir = tmp_path / "tables"
    local_only = write(tables_dir, "2026-11-01.players.parquet", b"kept")

    summary = sync(bucket, tmp_path, "tables", PULL, jobs=2)

    assert (summary.files, summary.copied) == (2, 2)
    assert sorted(path.relative_to(tables_dir).as_posix() for path in tables_dir.rglob("*")) == [
        "date=2026-11-01",
        f"date=2026-11-01/{first}",
        "date=2026-11-01/2026-11-01.players.parquet",
        "date=2026-11-02",
        f"date=2026-11-02/{second}",
    ]
    assert (tables_dir / partitioned_name(first)).read_bytes() == b"games a"
    assert local_only.read_bytes() == b"kept"
    assert sync(bucket, tmp_path, "tables", PULL).copied == 0


def test_match_and_dry_run(bucket, tmp_path):
    for name in ("2026-10-01_a.sdfz", "2026-11-01_b.sdfz", "2026-11-02_c.sdfz"):
        put(bucket, f"replays/{partitioned_name(name)}", name.encode())
    put(bucket, f"replays/{MANIFEST_NAME}", manifest_bytes([manifest_row(1)]))

    planned = sync(bucket, tmp_path, "replays", PULL, match="2026-11-*", dry_run=True)
    assert (planned.files, planned.copied) == (2, 2)
    assert not (tmp_path / "replays").exists()

    assert sync(bucket, tmp_path, "replays", PULL, match="2026-11-*").merged == []
    assert sorted(path.name for path in (tmp_path / "replays").rglob("*.sdfz")) == [
        "2026-11-01_b.sdfz",
        "2026-11-02_c.sdfz",
    ]


def test_since_and_until_select_partitions(bucket, tmp_path):
    for name in ("2026-10-31_a.sdfz", "2026-11-01_b.sdfz", "2026-11-02_c.sdfz", "test.sdfz"):
        put(bucket, f"replays/{partitioned_name(name)}", name.encode())
    put(bucket, f"replays/{MANIFEST_NAME}", manifest_bytes([manifest_row(1)]))
    put(bucket, "matches/matches.parquet", b"dump")

    window = {"since": date(2026, 11, 1), "until": date(2026, 11, 2)}
    summary = sync(bucket, tmp_path, "replays", PULL, **window)
    assert (summary.files, summary.copied, summary.merged) == (1, 1, [])
    assert [path.name for path in (tmp_path / "replays").rglob("*.sdfz")] == ["2026-11-01_b.sdfz"]
    # areas without partitions have nothing in a date range
    assert sync(bucket, tmp_path, "matches", PULL, **window).files == 0
    # without a range, undated files are in date=unknown
    sync(bucket, tmp_path, "replays", PULL)
    assert (tmp_path / "replays" / "date=unknown" / "test.sdfz").read_bytes() == b"test.sdfz"


def test_a_flat_layout_stops_the_sync(bucket, tmp_path):
    put(bucket, "replays/2026-11-01_flat.sdfz", b"flat")
    with pytest.raises(LayoutError, match="bucket"):
        sync(bucket, tmp_path, "replays", PULL)
    assert not (tmp_path / "replays").exists()

    put(bucket, "tables/date=2026-11-01/2026-11-01.games.parquet", b"partitioned")
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / "2026-11-01.chat.parquet").write_bytes(b"flat")
    with pytest.raises(LayoutError, match="data directory"):
        sync(bucket, tmp_path, "tables", PUSH)
    with pytest.raises(LayoutError, match="data directory"):
        sync(bucket, tmp_path, "tables", PULL)


def test_manifests_are_merged_both_ways(bucket, tmp_path):
    replays = tmp_path / "replays"
    replays.mkdir()
    earlier, later = datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 11, 2, tzinfo=UTC)
    local_rows = [manifest_row(1), manifest_row(2, "error", earlier)]
    bucket_rows = [manifest_row(2, "ok", later), manifest_row(3)]
    (replays / MANIFEST_NAME).write_bytes(manifest_bytes(local_rows))
    put(bucket, f"replays/{MANIFEST_NAME}", manifest_bytes(bucket_rows))

    assert sync(bucket, tmp_path, "replays", PUSH).merged == [MANIFEST_NAME]
    in_bucket = read_manifest(bucket.read(f"replays/{MANIFEST_NAME}"))
    assert {match_id: row["status"] for match_id, row in in_bucket.items()} == {
        1: "ok",
        2: "ok",
        3: "ok",
    }
    # push wrote only to the bucket
    assert set(read_manifest(replays / MANIFEST_NAME)) == {1, 2}

    assert sync(bucket, tmp_path, "replays", PULL).merged == [MANIFEST_NAME]
    assert set(read_manifest(replays / MANIFEST_NAME)) == {1, 2, 3}
    assert sync(bucket, tmp_path, "replays", PULL).merged == []
    assert sync(bucket, tmp_path, "replays", PUSH).merged == []


def test_manifest_is_copied_when_the_other_side_has_none(bucket, tmp_path):
    put(bucket, f"replays/{MANIFEST_NAME}", manifest_bytes([manifest_row(7)]))
    assert sync(bucket, tmp_path, "replays", PULL).merged == [MANIFEST_NAME]
    assert set(read_manifest(tmp_path / "replays" / MANIFEST_NAME)) == {7}


def test_merge_manifests_keeps_the_later_row():
    earlier, later = datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 11, 2, tzinfo=UTC)
    destination = manifest_bytes([manifest_row(1, "ok", later)])
    assert merge_manifests(destination, manifest_bytes([manifest_row(1, "error", earlier)])) is None
    merged = merge_manifests(
        manifest_bytes([manifest_row(1, "error", earlier)]),
        manifest_bytes([manifest_row(1, "ok", later), manifest_row(2)]),
    )
    rows = read_manifest(merged)
    assert (rows[1]["status"], set(rows)) == ("ok", {1, 2})


def test_merge_indexes_prefers_the_source_and_keeps_the_rest():
    destination = index_text(
        {
            "a.sdfz": {"file": "a.sdfz", "status": "error"},
            "b.sdfz": {"file": "b.sdfz", "status": "ok"},
        }
    ).encode()
    source = index_text({"a.sdfz": {"file": "a.sdfz", "status": "ok"}}).encode()
    merged = parse_index(merge_indexes(destination, source).decode())
    assert {name: entry["status"] for name, entry in merged.items()} == {
        "a.sdfz": "ok",
        "b.sdfz": "ok",
    }
    assert merge_indexes(destination, destination) is None


def test_index_is_merged_on_push(bucket, tmp_path):
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / INDEX_NAME).write_text(index_text({"a.sdfz": {"file": "a.sdfz", "status": "ok"}}))
    put(bucket, f"tables/{INDEX_NAME}", index_text({"b.sdfz": {"file": "b.sdfz"}}).encode())
    assert sync(bucket, tmp_path, "tables", PUSH).merged == [INDEX_NAME]
    assert set(parse_index(bucket.read(f"tables/{INDEX_NAME}").decode())) == {"a.sdfz", "b.sdfz"}


def test_cli_sync(bucket, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    (tmp_path / "matches").mkdir()
    (tmp_path / "matches" / "matches.parquet").write_bytes(b"dump")
    # the CLI makes its own client; moto intercepts it too
    uri = f"s3://{bucket.name}/{bucket.prefix}"
    assert cli.main(["sync", "push", "matches", "--s3-uri", uri]) == 0
    assert bucket.read("matches/matches.parquet") == b"dump"
    assert "matches: 1 files, 0 already there, 1 copied" in capsys.readouterr().err
    assert cli.main(["sync", "pull", "nonsense", "--s3-uri", uri]) == 2


def test_state_areas_copy_state_files_and_their_tables(bucket, tmp_path):
    game = "2026-11-01_10-00-00-000_Map_2026.09.03"
    state = tmp_path / "state-v7"
    write(state, game + ".jsonl.gz", b"state")
    write(state, game + ".game.parquet", b"game table")
    write(state, game + ".game.parquet.part", b"half")
    # the batch's scratch folder inside a partition: not copied
    scratch = state / "date=2026-11-01" / "state-abc123"
    scratch.mkdir()
    (scratch / "state.jsonl").write_bytes(b"x")

    summary = sync(bucket, tmp_path, "state-v7", PUSH)

    assert (summary.files, summary.copied) == (2, 2)
    assert all_keys(bucket) == [
        f"shared/state-v7/date=2026-11-01/{game}.game.parquet",
        f"shared/state-v7/date=2026-11-01/{game}.jsonl.gz",
    ]
    pulled = sync(bucket, tmp_path / "elsewhere", "state-v7", PULL)
    assert pulled.copied == 2
    assert (
        tmp_path / "elsewhere" / "state-v7" / "date=2026-11-01" / (game + ".jsonl.gz")
    ).is_file()


@pytest.mark.parametrize(
    ("area_name", "expected"),
    [
        ("state", True),
        ("state-v7", True),
        ("replays", True),
        ("state-", False),
        ("state-../x", False),
    ],
)
def test_area_names(area_name, expected):
    assert is_area_name(area_name) is expected


def write_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def build(directory, *files):
    """A complete dataset or sample cache: its files, then its manifest."""
    for name in files:
        write_file(directory / name, name.encode())
    write_file(directory / "manifest.json", directory.name.encode())


def next_version(directory):
    stem, _, version = directory.rpartition("_v")
    return f"{stem}_v{int(version) + 1}"


@pytest.mark.parametrize("network", ["general.onnx", "renamed.network"])
def test_model_sync_restores_every_file_the_installer_needs(bucket, tmp_path, network):
    fixture = Path(__file__).parents[1] / "models" / "army_general"
    export = tmp_path / "source/models/run/export"
    shutil.copytree(fixture, export)
    if network != "general.onnx":
        (export / "general.onnx").rename(export / network)
        manifest = export / "manifest.json"
        contents = json.loads(manifest.read_bytes())
        contents["general"]["file"] = network
        manifest.write_text(json.dumps(contents))
    (export / "unused.onnx").write_bytes(b"other experiment")

    sync(bucket, tmp_path / "source", "models", PUSH)
    sync(bucket, tmp_path / "restored", "models", PULL)

    restored = tmp_path / "restored/models/run/export"
    assert army_general_files(restored) == army_general_files(export)
    assert not (restored / "unused.onnx").exists()
    assert bucket.read("models/run/export/unused.onnx") is None


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_a_filtered_checkpoint_does_not_read_unrelated_manifests(
    direction, bucket, tmp_path, monkeypatch
):
    files = {"models/experiment/manifest.json": b"{", "models/finished.pt": b"trained"}
    for path, data in files.items():
        if direction == PUSH:
            write_file(tmp_path / path, data)
        else:
            put(bucket, path, data)

    with monkeypatch.context() as patch:
        patch.setattr(bucket, "read", Mock(side_effect=PermissionError))
        patch.setattr(Path, "read_bytes", Mock(side_effect=PermissionError))
        summary = sync(bucket, tmp_path, "models", direction, match="*.pt")
    assert summary.copied == 1
    assert (tmp_path / "models/finished.pt").read_bytes() == bucket.read("models/finished.pt")


def test_model_manifest_respects_match_and_file_exclusions(bucket, tmp_path):
    export = tmp_path / "models" / "run"
    names = ["expected.onnx", "other.onnx", "half.checkpoint.pt", "x.tmp"]
    for name in names:
        write_file(export / name, b"data")
    manifest = {str(i): {"file": name, "sha256": "unused"} for i, name in enumerate(names)}
    write_file(export / "manifest.json", json.dumps(manifest).encode())

    sync(bucket, tmp_path, "models", PUSH, match="expected.*")
    assert bucket.list_files("models") == {"run/expected.onnx": 4}
    sync(bucket, tmp_path, "models", PUSH)
    assert set(bucket.list_files("models")) == {
        "run/manifest.json",
        "run/expected.onnx",
        "run/other.onnx",
    }


@pytest.mark.parametrize(
    ("raw_manifest", "match"),
    [
        (b"\xff\xfe", "cannot read model manifest"),
        (b"{bad json", "cannot read model manifest"),
        (b"[]", "must be a JSON object"),
        (json.dumps({"a": {"file": ".hidden", "sha256": "x"}}).encode(), "unsafe file entry"),
        (json.dumps({"a": {"file": "../outside", "sha256": "x"}}).encode(), "unsafe file entry"),
        (json.dumps({"a": {"file": 123, "sha256": "x"}}).encode(), "unsafe file entry"),
    ],
)
def test_corrupt_or_unsafe_model_manifest_fails_sync(bucket, tmp_path, raw_manifest, match):
    export = tmp_path / "models" / "run"
    write_file(export / "general.onnx", b"weights")
    write_file(export / "manifest.json", raw_manifest)
    with pytest.raises(LayoutError, match=match):
        sync(bucket, tmp_path, "models", PUSH)
    assert bucket.list_files("models") == {}


def test_default_copies_what_is_expensive_and_named_areas_the_newest_versions(
    bucket, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    datasets, samples = dataset_families(), sample_families()
    for directory in datasets:
        build(tmp_path / directory, "train.parquet")
    # the builders' samples: a newer version than the code's, hard-linking an older one
    older, newest = samples[0], next_version(samples[0])
    build(tmp_path / older, "train/part-000000/units.npy")
    write_file(tmp_path / newest / "train" / "part-000000" / "orders.npy", b"new arrays")
    (tmp_path / newest / "train" / "part-000000" / "units.npy").hardlink_to(
        tmp_path / older / "train" / "part-000000" / "units.npy"
    )
    write_file(tmp_path / newest / "train" / "part-000000" / "complete", b"")
    write_file(tmp_path / newest / "duckdb-temporary" / "spill.tmp", b"scratch")
    write_file(tmp_path / newest / "manifest.json", b"newest")
    # a version still being built: no manifest yet
    write_file(tmp_path / next_version(newest) / "train" / "x.npy", b"half built")
    for directory in samples[1:]:
        build(tmp_path / directory, "train/part-000000/army.npy")
    write_file(tmp_path / "models" / "policy.pt", b"weights")
    write_file(tmp_path / "models" / "policy.r8onnx", b"exported")
    write_file(tmp_path / "models" / "army.r8army", b"exported")
    write_file(tmp_path / "models" / "policy.vectors.json", b"{}")
    write_file(tmp_path / "models" / "whole_game" / "inputs_and_answers.json", b"{}")
    write_file(tmp_path / "models" / "half_trained.checkpoint.pt", b"not finished")
    game = "2026-11-01_10-00-00-000_Map_2026.09.03"
    write(tmp_path / current_state_area(), game + ".jsonl.gz", b"state")
    # the earlier state format: copied only when named
    write(tmp_path / "state", game + ".jsonl.gz", b"old state")
    uri = f"s3://{bucket.name}/{bucket.prefix}"
    expensive = [
        "models/army.r8army",
        "models/policy.pt",
        "models/policy.r8onnx",
        "models/policy.vectors.json",
        "models/whole_game/inputs_and_answers.json",
        f"{current_state_area()}/date=2026-11-01/{game}.jsonl.gz",
    ]
    rebuildable = [
        *(
            f"{directory}/{name}"
            for directory in datasets
            for name in ("manifest.json", "train.parquet")
        ),
        f"{newest}/manifest.json",
        f"{newest}/train/part-000000/complete",
        f"{newest}/train/part-000000/orders.npy",
        f"{newest}/train/part-000000/units.npy",
        *(
            f"{directory}/{name}"
            for directory in samples[1:]
            for name in ("manifest.json", "train/part-000000/army.npy")
        ),
    ]

    def keys():
        return sorted(key.removeprefix("shared/") for key in all_keys(bucket))

    assert cli.main(["sync", "push", "--s3-uri", uri, "--dry-run"]) == 0
    planned = capsys.readouterr().err
    assert keys() == []
    assert "models: 5 files, 0 already there, 5 to copy" in planned
    assert f"{current_state_area()}: 1 files" in planned
    assert "total: 6 files, 6 to copy" in planned
    for left_out in ("datasets:", "samples:", "state:"):
        assert left_out not in planned

    assert cli.main(["sync", "push", "--s3-uri", uri]) == 0
    assert keys() == sorted(expensive)

    assert cli.main(["sync", "push", "datasets", "samples", "--s3-uri", uri, "--dry-run"]) == 0
    planned = capsys.readouterr().err
    assert f"datasets: {2 * len(datasets)} files" in planned
    assert f"samples: {4 + 2 * len(samples[1:])} files" in planned
    assert f"would push {newest}/train/part-000000/units.npy" in planned
    assert cli.main(["sync", "push", "datasets", "samples", "--s3-uri", uri]) == 0
    capsys.readouterr()
    records = [f".sync/{directory}.sha256" for directory in (*datasets, newest, *samples[1:])]
    assert keys() == sorted(expensive + rebuildable + records)
    # the hard-linked array is in the bucket in full
    assert bucket.read(f"{newest}/train/part-000000/units.npy") == b"train/part-000000/units.npy"

    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("REASON8_DATA_DIR", str(elsewhere))

    def pulled():
        return sorted(
            path.relative_to(elsewhere).as_posix()
            for path in elsewhere.rglob("*")
            if path.is_file()
        )

    assert cli.main(["sync", "pull", "--s3-uri", uri]) == 0
    assert f"total: {len(expensive)} files, {len(expensive)} copied" in capsys.readouterr().err
    assert pulled() == sorted(expensive)
    assert cli.main(["sync", "pull", "datasets", "samples", "--s3-uri", uri]) == 0
    capsys.readouterr()
    assert pulled() == sorted(expensive + rebuildable + records)
    pulled_units = elsewhere / newest / "train" / "part-000000" / "units.npy"
    assert (pulled_units.read_bytes(), pulled_units.stat().st_nlink) == (
        b"train/part-000000/units.npy",
        1,
    )
    assert cli.main(["sync", "pull", "--s3-uri", uri]) == 0
    assert f"total: {len(expensive)} files, 0 copied" in capsys.readouterr().err


@pytest.mark.parametrize("direction", [PUSH, PULL])
@pytest.mark.parametrize("area", ["datasets", "samples"])
def test_failed_transfer_keeps_the_previous_version_visible(
    direction, area, bucket, tmp_path, monkeypatch
):
    previous = (dataset_families() if area == "datasets" else sample_families())[0]
    newest = next_version(previous)
    build(tmp_path / previous, "train.parquet")
    sync(bucket, tmp_path, area, PUSH)
    if direction == PUSH:
        build(tmp_path / newest, "a.parquet", "train.parquet")
    else:
        for name in ("manifest.json", "a.parquet", "train.parquet"):
            put(bucket, f"{newest}/{name}", name.encode())

    method = "upload_files" if direction == PUSH else "download_files"
    transfer = getattr(bucket, method)

    def interrupted(files, jobs, done):
        for pair in files:
            if str(pair[0]).endswith("train.parquet"):
                raise OSError("interrupted payload")
            transfer([pair], jobs, done)

    with monkeypatch.context() as patch:
        patch.setattr(bucket, method, interrupted)
        with pytest.raises(OSError, match="interrupted payload"):
            sync(bucket, tmp_path, area, direction, jobs=1)

    marker = f"{newest}/manifest.json"
    if direction == PUSH:
        assert not bucket.exists(marker)
    else:
        assert not (tmp_path / marker).exists()
    reverse = PULL if direction == PUSH else PUSH
    previous_only = sync(bucket, tmp_path, area, reverse, dry_run=True)
    assert (previous_only.files, previous_only.copied) == (2, 0)
    assert sync(bucket, tmp_path, area, direction).copied == 2
    assert sync(bucket, tmp_path, area, reverse).copied == 0
    for name in ("manifest.json", "a.parquet", "train.parquet"):
        assert bucket.read(f"{newest}/{name}") == (tmp_path / newest / name).read_bytes()


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_filtered_transfers_do_not_publish_a_version(direction, bucket, tmp_path):
    directory = sample_families()[0]
    build(tmp_path / directory, "train/units.npy", "train/manifest.json")
    if direction == PULL:
        sync(bucket, tmp_path, "samples", PUSH)
        tmp_path = tmp_path / "restored"

    partial = sync(bucket, tmp_path, "samples", direction, match="manifest.json")
    assert partial.copied == 1
    marker = f"{directory}/manifest.json"
    if direction == PUSH:
        assert not bucket.exists(marker)
    else:
        assert not (tmp_path / marker).exists()
    planned = sync(bucket, tmp_path, "samples", direction, dry_run=True)
    assert planned.copied == 2
    assert sync(bucket, tmp_path, "samples", direction) == planned


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_a_published_version_cannot_be_partly_overwritten(direction, bucket, tmp_path):
    directory = dataset_families()[0]
    build(tmp_path / directory, "train.parquet")
    sync(bucket, tmp_path, "datasets", PUSH)
    train = f"{directory}/train.parquet"
    if direction == PUSH:
        (tmp_path / train).write_bytes(b"replacement table")
        (tmp_path / directory / "manifest.json").write_bytes(b"different build")
    else:
        put(bucket, train, b"replacement table")
        put(bucket, f"{directory}/manifest.json", b"different build")

    with pytest.raises(LayoutError, match=directory):
        sync(bucket, tmp_path, "datasets", direction)
    original = bucket.read(train) if direction == PUSH else (tmp_path / train).read_bytes()
    assert original == b"train.parquet"


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_an_old_manifest_first_transfer_can_resume_only_for_the_same_build(
    direction, bucket, tmp_path
):
    directory = dataset_families()[0]
    marker = f"{directory}/manifest.json"
    train = f"{directory}/train.parquet"
    write_file(tmp_path / marker, b"build A")
    put(bucket, marker, b"build B")
    if direction == PUSH:
        write_file(tmp_path / train, b"rows")
    else:
        put(bucket, train, b"rows")

    with pytest.raises(LayoutError, match=directory):
        sync(bucket, tmp_path, "datasets", direction)
    put(bucket, marker, b"build A")
    assert sync(bucket, tmp_path, "datasets", direction).copied == 1
    assert (tmp_path / train).read_bytes() == bucket.read(train) == b"rows"


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_a_partial_copy_cannot_supply_same_size_files_to_another_build(direction, bucket, tmp_path):
    directory = dataset_families()[0]
    marker, train = f"{directory}/manifest.json", f"{directory}/train.parquet"
    if direction == PUSH:

        def supply(data):
            write_file(tmp_path / marker, data)
            write_file(tmp_path / train, data)
    else:

        def supply(data):
            put(bucket, marker, data)
            put(bucket, train, data)

    supply(b"A")
    assert sync(bucket, tmp_path, "datasets", direction, match="*.parquet").copied == 1
    supply(b"B")
    with pytest.raises(LayoutError, match=directory):
        sync(bucket, tmp_path, "datasets", direction)
    supply(b"A")
    assert sync(bucket, tmp_path, "datasets", direction).copied == 1
    assert (tmp_path / train).read_bytes() == bucket.read(train) == b"A"


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_sync_repairs_a_truncated_file_for_the_same_build(direction, bucket, tmp_path):
    directory = dataset_families()[0]
    build(tmp_path / directory, "train.parquet")
    sync(bucket, tmp_path, "datasets", PUSH)
    train = f"{directory}/train.parquet"
    if direction == PUSH:
        put(bucket, train, b"short")
    else:
        (tmp_path / train).write_bytes(b"short")
    assert sync(bucket, tmp_path, "datasets", direction).copied == 1
    assert (tmp_path / train).read_bytes() == bucket.read(train) == b"train.parquet"


@pytest.mark.parametrize("direction", [PUSH, PULL])
def test_an_extra_sample_shard_blocks_publication(direction, bucket, tmp_path):
    directory = sample_families()[0]
    build(tmp_path / directory, "train/part-0000/complete")
    extra = f"{directory}/train/part-0001/complete"
    marker = f"{directory}/manifest.json"
    if direction == PUSH:
        put(bucket, extra, b"old shard")
    else:
        sync(bucket, tmp_path, "samples", PUSH)
        tmp_path = tmp_path / "restored"
        write_file(tmp_path / extra, b"old shard")

    with pytest.raises(LayoutError, match="extra file train/part-0001/complete"):
        sync(bucket, tmp_path, "samples", direction)
    if direction == PUSH:
        assert not bucket.exists(marker)
    else:
        assert not (tmp_path / marker).exists()


def test_an_unmarked_legacy_payload_is_not_reused_by_size(bucket, tmp_path):
    directory = dataset_families()[0]
    build(tmp_path / directory, "train.parquet", "test.parquet")
    put(bucket, f"{directory}/train.parquet", b"x" * len("train.parquet"))
    sync(bucket, tmp_path, "datasets", PUSH, match="test.parquet")
    sync(bucket, tmp_path, "datasets", PUSH)
    assert bucket.read(f"{directory}/train.parquet") == b"train.parquet"


def test_competing_upload_cannot_claim_a_version_after_listing_it(bucket, tmp_path, monkeypatch):
    directory = dataset_families()[0]
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        build(root / directory, "train.parquet")
        write_file(root / directory / "manifest.json", root.name.encode())
        write_file(root / directory / "train.parquet", root.name.encode())

    claim = bucket.write_once

    def finish_first_writer(path, value):
        monkeypatch.setattr(bucket, "write_once", claim)
        sync(bucket, first, "datasets", PUSH)
        return claim(path, value)

    monkeypatch.setattr(bucket, "write_once", finish_first_writer)
    with pytest.raises(LayoutError, match=directory):
        sync(bucket, second, "datasets", PUSH)
    assert bucket.read(f"{directory}/manifest.json") == b"first"
    assert bucket.read(f"{directory}/train.parquet") == b"first"


def test_newest_complete_version():
    complete = {"cache/policy_samples_v2/manifest.json", "cache/policy_samples_v10/manifest.json"}
    names = ["policy_samples_v2", "policy_samples_v10", "policy_samples_v11", "policy_samples_v3x"]
    assert (
        newest_complete("cache/policy_samples_v4", names, complete.__contains__)
        == "cache/policy_samples_v10"
    )
    assert newest_complete("cache/army_samples_v6", names, complete.__contains__) is None


def test_a_missing_family_is_reported(bucket, tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    lines = []
    summary = sync_area(bucket, "datasets", PULL, data_directory=tmp_path, log=lines.append)
    assert summary.files == 0
    assert lines == [
        f"no complete {directory.rpartition('_v')[0]}_v* in the bucket"
        for directory in dataset_families()
    ]


def test_large_files_go_in_parts_and_come_back_whole(bucket, tmp_path):
    data = bytes(range(256)) * (MULTIPART_SIZE // 256 * 2 + 3)
    write_file(tmp_path / "matches" / "large.parquet", data)
    assert sync(bucket, tmp_path, "matches", PUSH, jobs=3).bytes == len(data)
    assert sync(bucket, tmp_path / "elsewhere", "matches", PULL, jobs=3).copied == 1
    assert (tmp_path / "elsewhere" / "matches" / "large.parquet").read_bytes() == data


def test_a_failed_transfer_raises_after_the_others(bucket, tmp_path):
    put(bucket, "models/there.pt", b"weights")
    finished = []
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        bucket.download_files(
            [
                ("models/missing.pt", tmp_path / "missing.pt"),
                ("models/there.pt", tmp_path / "there.pt"),
            ],
            jobs=2,
            done=finished.append,
        )
    assert finished == ["models/there.pt"]
    assert not (tmp_path / "missing.pt").exists()
