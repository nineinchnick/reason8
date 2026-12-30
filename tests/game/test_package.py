"""Tests for reading rapid packages and version indexes."""

import gzip
import hashlib
import struct

import pytest

from reason8.game.package import game_packages, read_package


def _write_pool_file(data_dir, content: bytes) -> bytes:
    digest = hashlib.md5(content).digest()
    hex_digest = digest.hex()
    pooled = data_dir / "pool" / hex_digest[:2] / f"{hex_digest[2:]}.gz"
    pooled.parent.mkdir(parents=True, exist_ok=True)
    pooled.write_bytes(gzip.compress(content))
    return digest


def _pack_entry(name: str, digest: bytes, size: int) -> bytes:
    encoded = name.encode("utf-8")
    return bytes([len(encoded)]) + encoded + digest + struct.pack(">II", 0, size)


def test_read_package_normalizes_prefix_and_validates_index_and_size(tmp_path):
    content = b"return { a = {} }"
    digest = _write_pool_file(tmp_path, content)
    entry = _pack_entry("Units/ArmCom.lua", digest, len(content))
    package = tmp_path / "packages" / "abc.sdp"
    package.parent.mkdir(parents=True)
    package.write_bytes(gzip.compress(entry))

    assert read_package(tmp_path, package, "UNITS/") == {"ArmCom.lua": content}

    truncated = tmp_path / "packages" / "truncated.sdp"
    truncated.write_bytes(gzip.compress(entry[:-1]))
    with pytest.raises(ValueError, match="truncated rapid package index"):
        read_package(tmp_path, truncated, "units/")

    empty_name = tmp_path / "packages" / "empty_name.sdp"
    empty_name.write_bytes(gzip.compress(_pack_entry("", digest, len(content))))
    with pytest.raises(ValueError, match="empty entry name"):
        read_package(tmp_path, empty_name, "units/")

    wrong_size = tmp_path / "packages" / "wrong_size.sdp"
    wrong_size.write_bytes(gzip.compress(_pack_entry("units/a.lua", digest, len(content) + 1)))
    with pytest.raises(ValueError, match="size mismatch"):
        read_package(tmp_path, wrong_size, "units/")

    collision = tmp_path / "packages" / "collision.sdp"
    collision.write_bytes(
        gzip.compress(
            _pack_entry("Objects3d/foo.s3o", digest, len(content))
            + _pack_entry("objects3d/foo.s3o", digest, len(content))
        )
    )
    with pytest.raises(ValueError, match="case collision"):
        read_package(tmp_path, collision, "objects3d/")


def test_game_packages_skips_blank_lines_and_validates_fields(tmp_path):
    package_hash = "0123456789abcdef0123456789abcdef"
    package = tmp_path / "packages" / f"{package_hash}.sdp"
    package.parent.mkdir(parents=True)
    package.write_bytes(b"")
    versions = tmp_path / "rapid" / "repo" / "bar" / "versions.gz"
    versions.parent.mkdir(parents=True)
    versions.write_bytes(gzip.compress(f"\nbyar:test,{package_hash},,BAR test-1\n\n".encode()))

    assert game_packages(tmp_path, {"BAR test-1"}) == {"BAR test-1": package}

    for bad_line in (
        b"bad-line-without-commas\n",
        b",deadbeef,,BAR test-1\n",
        b"byar:test,,,BAR test-1\n",
        b"byar:test,not-hex,,BAR test-1\n",
        b"byar:test,deadbeef,,\n",
    ):
        versions.write_bytes(gzip.compress(bad_line))
        with pytest.raises(ValueError, match="line 1"):
            game_packages(tmp_path, {"BAR test-1"})
