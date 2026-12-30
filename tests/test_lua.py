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


def test_loads_tables_numbers_strings_booleans_and_lists():
    result = load_lua_table(
        """
        -- line comment
        --[[ block comment ]]
        return {
            name = "armsolar",
            single = 'energy',
            long = [[
first
second]],
            leveled = [=[has [[inner]] brackets]=],
            flag = true,
            off = false,
            omitted = nil,
            integer = 42,
            negative = -20,
            fraction = 1.5,
            scientific = 2e3,
            hex = 0x10,
            ratio = 1 / 70,
            computed = 1 + 2 * 3,
            empty = {},
            list = { "a", "b", "c" },
            explicit_list = { [1] = "x", [2] = "y" },
            sparse = { [1] = "a", [3] = "c" },
            zero_based = { [0] = "z", [1] = "a" },
            mixed = { [1] = "a", name = "b" },
            bool_key = { [true] = "yes" },
        }
        """
    )
    assert result == {
        "name": "armsolar",
        "single": "energy",
        "long": "first\nsecond",
        "leveled": "has [[inner]] brackets",
        "flag": True,
        "off": False,
        "integer": 42,
        "negative": -20,
        "fraction": 1.5,
        "scientific": 2000,
        "hex": 16,
        "ratio": pytest.approx(1 / 70),
        "computed": 7,
        "empty": {},
        "list": ["a", "b", "c"],
        "explicit_list": ["x", "y"],
        "sparse": {1: "a", 3: "c"},
        "zero_based": {0: "z", 1: "a"},
        "mixed": {1: "a", "name": "b"},
        "bool_key": {True: "yes"},
    }
    assert type(result["integer"]) is int
    assert type(result["scientific"]) is int
    assert type(result["hex"]) is int
    assert type(result["fraction"]) is float


def test_empty_table_returns_empty_dict():
    assert load_lua_table("return {}") == {}


def test_shared_non_cyclic_table_dag_is_allowed():
    result = load_lua_table("local shared = { a = 1 } return { x = shared, y = shared }")
    assert result == {"x": {"a": 1}, "y": {"a": 1}}


def test_rejects_lua_bytecode():
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:.*bytecode"):
        load_lua_table("\x1bLuaQ\x00\x01\x04\x08\x04\x08\x00", source="bad.lua")


@pytest.mark.parametrize(
    "chunk",
    [
        "",
        "return",
        "return nil",
        "return 42",
        'return "text"',
        "return true",
        "return { unclosed = 1",
    ],
)
def test_rejects_syntax_errors_and_non_table_returns(chunk):
    with pytest.raises(LuaSyntaxError, match=r"sample\.lua:"):
        load_lua_table(chunk, source="sample.lua")


@pytest.mark.parametrize(
    "chunk",
    [
        "return { x = 1 / 0 }",
        "return { x = -1 / 0 }",
        "return { x = 0 / 0 }",
        "return { [1 / 0] = 1 }",
    ],
)
def test_rejects_non_finite_numbers(chunk):
    with pytest.raises(LuaSyntaxError, match="non-finite"):
        load_lua_table(chunk)


def test_rejects_cyclic_tables():
    with pytest.raises(LuaError, match="cyclic"):
        load_lua_table("local t = {} t.self = t return t")
    with pytest.raises(LuaError, match="cyclic"):
        load_lua_table("local a = {} local b = { a = a } a.b = b return a")


def test_rejects_deeply_nested_acyclic_tables_without_recursion_error():
    within_limit = "local t = {} for i = 1, 8 do t = { child = t } end return t"
    result = load_lua_table(within_limit, max_depth=8)
    assert isinstance(result, dict)

    too_deep = "local t = {} for i = 1, 70 do t = { child = t } end return t"
    with pytest.raises(LuaError, match=r"deep\.lua:.*nesting depth \(64\) exceeded"):
        load_lua_table(too_deep, source="deep.lua")


def test_rejects_exponential_dag_bomb():
    bomb = "local t = {1} for i = 1, 30 do t = {t, t} end return t"
    with pytest.raises(LuaRuntimeError, match="entry limit"):
        load_lua_table(bomb)


def test_rejects_non_data_values_and_table_keys():
    with pytest.raises(LuaError, match="unsupported Lua value type 'function'"):
        load_lua_table("return { fn = function() end }")
    with pytest.raises(LuaError, match="unsupported Lua table key type 'table'"):
        load_lua_table("return { [{}] = 1 }")
    with pytest.raises(LuaError, match="unsupported Lua table key type 'function'"):
        load_lua_table("return { [function() end] = 1 }")


def test_rejects_invalid_utf8_in_bytes_direct_return_and_nested_table():
    assert decode_lua_bytes(b"return { ok = true }", source="ok.lua") == "return { ok = true }"
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:.*invalid UTF-8 bytes"):
        decode_lua_bytes(b"\xff\xfe", source="bad.lua")

    with pytest.raises(LuaError, match=r"direct\.lua:.*invalid UTF-8 string"):
        load_lua_table(r'return "\255"', source="direct.lua")
    with pytest.raises(LuaError, match=r"nested\.lua:.*invalid UTF-8 string"):
        load_lua_table(r'return { bad = "\255" }', source="nested.lua")


@pytest.mark.parametrize(
    "chunk",
    [
        "return { [1] = 'one', [true] = 'yes' }",
        "return { [0] = 'zero', [false] = 'no' }",
    ],
)
def test_rejects_colliding_python_dict_keys(chunk):
    with pytest.raises(LuaError, match="colliding"):
        load_lua_table(chunk)


def test_strict_mode_distinguishes_global_reads_and_writes():
    with pytest.raises(LuaRuntimeError, match="undefined global 'energy'") as read_err:
        load_lua_table("return { unitgroup = energy }", source="unit.lua")
    assert read_err.value.global_name == "energy"
    assert read_err.value.global_access == "read"
    assert "unit.lua:" in str(read_err.value)

    with pytest.raises(LuaRuntimeError, match="cannot assign global 'math'") as write_err:
        load_lua_table("math = 2 return { speed = math }", source="unit.lua")
    assert write_err.value.global_name == "math"
    assert write_err.value.global_access == "write"

    with pytest.raises(LuaRuntimeError) as stdlib_err:
        load_lua_table("return { x = math.max(1, 2) }")
    assert stdlib_err.value.global_name == "math"
    assert stdlib_err.value.global_access == "read"

    with pytest.raises(LuaRuntimeError) as method_err:
        load_lua_table('return { x = ("ABC"):lower() }')
    assert method_err.value.global_name is None
    assert method_err.value.global_access is None


@pytest.mark.parametrize(
    "global_name",
    [
        "os",
        "io",
        "debug",
        "require",
        "dofile",
        "loadfile",
        "loadstring",
        "setfenv",
        "getmetatable",
        "setmetatable",
        "rawget",
        "rawset",
        "collectgarbage",
        "python",
        "_G",
        "package",
        "coroutine",
        "pcall",
        "xpcall",
    ],
)
def test_dangerous_globals_are_blocked_even_with_allow_stdlib(global_name):
    with pytest.raises(LuaRuntimeError) as err:
        load_lua_table(f"return {{ x = {global_name} }}", allow_stdlib=True)
    assert err.value.global_name == global_name
    assert err.value.global_access == "read"


def test_allow_stdlib_exposes_safe_subset_and_blocks_escapes():
    result = load_lua_table(
        """
        local info = { MaxMetal = 0.93, Sub = { MinHeight = -10 } }
        local function lowerkeys(tbl)
            local fix = {}
            for k, v in pairs(tbl) do
                if type(k) == "string" and k ~= k:lower() then
                    fix[#fix + 1] = k
                end
                if type(v) == "table" then
                    lowerkeys(v)
                end
            end
            for i = 1, #fix do
                local key = fix[i]
                tbl[key:lower()] = tbl[key]
                tbl[key] = nil
            end
        end
        lowerkeys(info)
        getfenv()["mapinfo"] = info
        local from_env = getfenv(1)["mapinfo"]
        getfenv(0)["mapinfo"] = nil
        from_env.computed = math.floor(tonumber("3.9")) + select("#", unpack({1, 2}))
        from_env.joined = table.concat({"a", "b"}, "-")
        return from_env
        """,
        allow_stdlib=True,
    )
    assert result == {
        "maxmetal": 0.93,
        "sub": {"minheight": -10},
        "computed": 5,
        "joined": "a-b",
    }

    with pytest.raises(LuaRuntimeError):
        load_lua_table("return { d = string.dump(function() end) }", allow_stdlib=True)
    with pytest.raises(LuaRuntimeError):
        load_lua_table('return { d = ("").dump(function() end) }', allow_stdlib=True)
    with pytest.raises(LuaRuntimeError, match="getfenv"):
        load_lua_table("return getfenv(2)", allow_stdlib=True)
    with pytest.raises(LuaRuntimeError, match="getfenv"):
        load_lua_table("return getfenv(pairs)", allow_stdlib=True)
    with pytest.raises(LuaRuntimeError) as err:
        load_lua_table("return { x = unknown_var }", allow_stdlib=True)
    assert err.value.global_name == "unknown_var"
    assert err.value.global_access == "read"


def test_vfs_stub_supports_mapinfo_patterns():
    result = load_lua_table(
        """
        local info = { maxmetal = 1.96 }
        if Spring then
            info.maxmetal = 999
        end
        local files = VFS.DirList("mapconfig/mapinfo/", "*.lua")
        local exists = VFS.FileExists("missing.lua")
        info.count = #files
        info.exists = exists
        return info
        """,
        allow_stdlib=True,
        vfs_stub=True,
    )
    assert result == {"maxmetal": 1.96, "count": 0, "exists": False}

    with pytest.raises(LuaRuntimeError) as err:
        load_lua_table("return { x = Spring }", allow_stdlib=True, vfs_stub=False)
    assert err.value.global_name == "Spring"


def test_instruction_limit_stops_infinite_loops_without_leaking_hooks():
    with pytest.raises(LuaRuntimeError, match="instruction limit"):
        load_lua_table("while true do end", max_instructions=1_000)

    assert load_lua_table("return { ok = true }", max_instructions=1_000) == {"ok": True}


def test_memory_limit_stops_large_allocations_and_recovers():
    with pytest.raises(LuaRuntimeError, match="memory limit"):
        load_lua_table(
            'return { s = string.rep("a", 2000000) }',
            allow_stdlib=True,
            max_memory=512 * 1024,
        )

    assert load_lua_table("return { ok = true }", max_memory=512 * 1024) == {"ok": True}


def test_thread_safety():
    def worker(index: int) -> dict[str, int]:
        result = load_lua_table(f"return {{ index = {index}, doubled = {index} * 2 }}")
        assert isinstance(result, dict)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(64)))
    assert results == [{"index": i, "doubled": i * 2} for i in range(64)]


def test_rejects_non_positive_limits():
    with pytest.raises(ValueError, match="max_instructions"):
        load_lua_table("return {}", max_instructions=0)
    with pytest.raises(ValueError, match="max_memory"):
        load_lua_table("return {}", max_memory=0)
    with pytest.raises(ValueError, match="max_depth"):
        load_lua_table("return {}", max_depth=0)
