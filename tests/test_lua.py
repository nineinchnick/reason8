"""Tests for the sandboxed Lua 5.1 loader (`reason8.lua`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from reason8.lua import (
    LuaError,
    LuaRuntimeError,
    LuaSyntaxError,
    decode_lua_bytes,
    load_lua_table,
)


def test_loads_literals_lists_comments_and_arithmetic():
    result = load_lua_table(
        """
        -- line comment
        --[[ block comment ]]
        return {
            name = "armsolar",
            long = [=[has [[inner]] brackets]=],
            flag = true,
            ratio = 1 / 70,
            computed = 1 + 2 * 3,
            empty = {},
            list = { "a", "b" },
            sparse = { [1] = "a", [3] = "c" },
            bool_key = { [true] = "yes" },
        }
        """
    )
    assert result == {
        "name": "armsolar",
        "long": "has [[inner]] brackets",
        "flag": True,
        "ratio": pytest.approx(1 / 70),
        "computed": 7,
        "empty": {},
        "list": ["a", "b"],
        "sparse": {1: "a", 3: "c"},
        "bool_key": {True: "yes"},
    }
    assert load_lua_table("return {}") == {}
    assert load_lua_table("local s = { a = 1 } return { x = s, y = s }") == {
        "x": {"a": 1},
        "y": {"a": 1},
    }


@pytest.mark.parametrize(
    "chunk",
    [
        "\x1bLuaQ\x00",
        "",
        "return 42",
        "return { unclosed = 1",
        "return { x = 1 / 0 }",
        "return { x = 0 / 0 }",
    ],
)
def test_rejects_bytecode_syntax_non_table_and_non_finite(chunk):
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:"):
        load_lua_table(chunk, source="bad.lua")


def test_rejects_cycles_excessive_depth_non_data_and_key_collisions():
    with pytest.raises(LuaError, match="cyclic"):
        load_lua_table("local t = {} t.self = t return t")
    with pytest.raises(LuaError, match=r"deep\.lua:.*nesting depth \(8\)"):
        load_lua_table(
            "local t = {} for i = 1, 12 do t = { c = t } end return t",
            max_depth=8,
            source="deep.lua",
        )
    with pytest.raises(LuaError, match="unsupported Lua value type 'function'"):
        load_lua_table("return { fn = function() end }")
    with pytest.raises(LuaError, match="unsupported Lua table key type 'table'"):
        load_lua_table("return { [{}] = 1 }")
    with pytest.raises(LuaError, match="colliding"):
        load_lua_table("return { [1] = 'one', [true] = 'yes' }")


def test_rejects_invalid_utf8_bytes_and_strings():
    assert decode_lua_bytes(b"return {}", source="ok.lua") == "return {}"
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:.*invalid UTF-8 bytes"):
        decode_lua_bytes(b"\xff\xfe", source="bad.lua")
    with pytest.raises(LuaError, match=r"direct\.lua:.*invalid UTF-8 string"):
        load_lua_table(r'return "\255"', source="direct.lua")
    with pytest.raises(LuaError, match=r"nested\.lua:.*invalid UTF-8 string"):
        load_lua_table(r'return { bad = "\255" }', source="nested.lua")


def test_traps_global_reads_writes_and_dangerous_globals():
    with pytest.raises(LuaRuntimeError, match="undefined global 'energy'") as read_err:
        load_lua_table("return { unitgroup = energy }", source="unit.lua")
    assert (read_err.value.global_name, read_err.value.global_access) == ("energy", "read")

    with pytest.raises(LuaRuntimeError, match="cannot assign global 'math'") as write_err:
        load_lua_table("math = 2 return { speed = math }", source="unit.lua")
    assert (write_err.value.global_name, write_err.value.global_access) == ("math", "write")

    for forbidden in ("os", "io", "debug", "require", "loadstring", "python", "_G"):
        with pytest.raises(LuaRuntimeError) as err:
            load_lua_table(f"return {{ x = {forbidden} }}", allow_stdlib=True)
        assert err.value.global_name == forbidden


def test_allow_stdlib_and_vfs_stub_support_mapinfo_and_block_escapes():
    result = load_lua_table(
        """
        local info = { MaxMetal = 0.93 }
        for k, v in pairs(info) do info[k:lower()] = v end
        if Spring then info.maxmetal = 999 end
        getfenv()["mapinfo"] = info
        info.files = #VFS.DirList("mapconfig/mapinfo/", "*.lua")
        getfenv()["mapinfo"] = nil
        return info
        """,
        allow_stdlib=True,
        vfs_stub=True,
    )
    assert result["maxmetal"] == 0.93 and result["files"] == 0

    with pytest.raises(LuaRuntimeError):
        load_lua_table("return { d = string.dump(function() end) }", allow_stdlib=True)
    with pytest.raises(LuaRuntimeError, match="getfenv"):
        load_lua_table("return getfenv(2)", allow_stdlib=True)


def test_memory_limit_recovers_and_threads_stay_isolated():
    with pytest.raises(LuaRuntimeError, match="memory limit"):
        load_lua_table(
            'return { s = string.rep("a", 2000000) }', allow_stdlib=True, max_memory=512 * 1024
        )
    assert load_lua_table("return { ok = true }", max_memory=512 * 1024) == {"ok": True}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: load_lua_table(f"return {{ i = {i} }}"), range(32)))
    assert results == [{"i": i} for i in range(32)]
