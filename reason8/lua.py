"""Sandboxed Lua 5.1 loader for game, map, and AI data files.

BAR and Recoil run Lua 5.1 for unit definitions, map metadata, metal-spot layouts,
and AI descriptors. This module runs those data files inside a restricted
``lupa.lua51`` environment with instruction, memory, and nesting caps and converts
the returned Lua table into plain Python containers.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Literal

import lupa.lua51 as lua51

DEFAULT_MAX_INSTRUCTIONS = 200_000
DEFAULT_MAX_MEMORY = 16 * 1024 * 1024
DEFAULT_MAX_DEPTH = 64

type GlobalAccess = Literal["read", "write"]

_LUA_RUNNER_SOURCE = """
local error = error
local loadstring = loadstring
local next = next
local pcall = pcall
local setfenv = setfenv
local setmetatable = setmetatable
local sethook = debug.sethook
local tostring = tostring
local type = type

local safe_globals = {
    pairs = pairs,
    ipairs = ipairs,
    next = next,
    type = type,
    tonumber = tonumber,
    tostring = tostring,
    select = select,
    unpack = unpack,
}

local function shallow_copy(source, exclude)
    local copy = {}
    for key, value in pairs(source) do
        if not exclude or not exclude[key] then
            copy[key] = value
        end
    end
    return copy
end

-- Strip string.dump from the runtime so it cannot be reached via string methods.
string.dump = nil
local safe_math = shallow_copy(math)
local safe_table = shallow_copy(table)
local safe_string = shallow_copy(string, { dump = true })
local string_mt = getmetatable("")

-- Remove Python bridge globals from the underlying runtime as defense in depth.
python = nil

local function make_env(allow_stdlib, vfs_stub, on_missing_global)
    local env = {}
    if allow_stdlib then
        for name, fn in pairs(safe_globals) do
            env[name] = fn
        end
        env.math = shallow_copy(safe_math)
        env.table = shallow_copy(safe_table)
        env.string = shallow_copy(safe_string)
        env.getfenv = function(level)
            if level == nil or level == 0 or level == 1 then
                return env
            end
            error("getfenv level not allowed", 0)
        end
    end
    if vfs_stub then
        env.VFS = {
            DirList = function()
                return {}
            end,
            FileExists = function()
                return false
            end,
        }
    end

    local mt = {
        __metatable = false,
        __index = function(_, key)
            if vfs_stub and key == "Spring" then
                return nil
            end
            local name = tostring(key)
            on_missing_global("read", name)
            error("GLOBAL:" .. name, 0)
        end,
    }
    if not allow_stdlib then
        mt.__newindex = function(_, key)
            local name = tostring(key)
            on_missing_global("write", name)
            error("SETGLOBAL:" .. name, 0)
        end
    end
    setmetatable(env, mt)
    return env
end

return function(code, allow_stdlib, vfs_stub, max_instructions)
    local fn, syntax_err = loadstring(code, "=lua")
    if not fn then
        return "syntax", tostring(syntax_err), nil, nil
    end

    local missing_kind = nil
    local missing_name = nil
    local env = make_env(allow_stdlib, vfs_stub, function(kind, name)
        if missing_name == nil then
            missing_kind = kind
            missing_name = name
        end
    end)
    setfenv(fn, env)

    if string_mt then
        string_mt.__index = allow_stdlib and safe_string or nil
    end

    local timed_out = false
    sethook(function()
        timed_out = true
        error("INSTRUCTION_LIMIT", 0)
    end, "", max_instructions)
    local ok, result = pcall(fn)
    sethook()
    if string_mt then
        string_mt.__index = nil
    end

    if timed_out then
        return "timeout", "instruction limit exceeded", nil, nil
    end
    if not ok then
        return "runtime", tostring(result), missing_kind, missing_name
    end
    return "ok", result, nil, nil
end
"""

_THREAD_STATE = threading.local()


class LuaError(ValueError):
    """A Lua data file could not be parsed, executed safely, or converted to Python data."""


class LuaSyntaxError(LuaError):
    """A Lua data file is malformed, bytecode, non-table, or contains non-finite numbers."""


class LuaRuntimeError(LuaError):
    """Sandboxed execution of a Lua data file failed."""

    def __init__(
        self,
        message: str,
        *,
        global_name: str | None = None,
        global_access: GlobalAccess | None = None,
    ) -> None:
        super().__init__(message)
        self.global_name = global_name
        self.global_access = global_access


def decode_lua_bytes(data: bytes, *, source: str | None = None) -> str:
    """Decode Lua source bytes strictly as UTF-8, qualifying errors with `source`."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise LuaSyntaxError(_with_source(source, f"invalid UTF-8 bytes: {error}")) from error


def load_lua_table(
    text: str,
    *,
    allow_stdlib: bool = False,
    vfs_stub: bool = False,
    source: str | None = None,
    max_instructions: int = DEFAULT_MAX_INSTRUCTIONS,
    max_memory: int = DEFAULT_MAX_MEMORY,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> dict[Any, Any] | list[Any]:
    """Run a Lua 5.1 data chunk in a strict sandbox and return its table as Python data.

    In Lua 5.1 every number is an IEEE-754 double; ``lupa`` converts exact integral doubles
    within 64-bit integer range (such as ``1``, ``2e3``, ``0x10``) to Python ``int`` and
    fractional or out-of-range doubles to ``float``.
    """
    if max_instructions <= 0:
        raise ValueError("max_instructions must be positive")
    if max_memory <= 0:
        raise ValueError("max_memory must be positive")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    if text.startswith("\x1b"):
        raise LuaSyntaxError(_with_source(source, "Lua bytecode is not allowed"))

    try:
        runner = _get_runner(max_memory)
        status, payload, missing_kind, missing_name = runner(
            text, allow_stdlib, vfs_stub, max_instructions
        )
    except lua51.LuaMemoryError as error:
        _reset_runner()
        raise LuaRuntimeError(_with_source(source, "Lua memory limit exceeded")) from error
    except lua51.LuaError as error:
        _reset_runner()
        raise LuaRuntimeError(_with_source(source, str(error))) from error
    except UnicodeDecodeError as error:
        raise LuaError(
            _with_source(source, f"invalid UTF-8 string in Lua result: {error}")
        ) from error

    if status == "syntax":
        raise LuaSyntaxError(_with_source(source, payload))
    if status == "timeout":
        raise LuaRuntimeError(
            _with_source(source, f"Lua instruction limit ({max_instructions}) exceeded")
        )
    if status != "ok":
        if payload == "not enough memory":
            _reset_runner()
            raise LuaRuntimeError(_with_source(source, "Lua memory limit exceeded"))
        _raise_runtime_error(payload, missing_kind, missing_name, source)

    if lua51.lua_type(payload) != "table":
        got = lua51.lua_type(payload) or ("nil" if payload is None else type(payload).__name__)
        raise LuaSyntaxError(_with_source(source, f"expected a Lua table, got {got}"))

    try:
        return _to_python_table(
            payload,
            active=set(),
            remaining=[max(max_instructions, DEFAULT_MAX_INSTRUCTIONS)],
            depth=0,
            max_depth=max_depth,
            source=source,
        )
    except UnicodeDecodeError as error:
        raise LuaError(
            _with_source(source, f"invalid UTF-8 string in Lua result: {error}")
        ) from error


def _get_runner(max_memory: int) -> Any:
    cached = getattr(_THREAD_STATE, "runner_entry", None)
    if cached is not None and cached[0] == max_memory:
        return cached[2]
    runtime = lua51.LuaRuntime(
        max_memory=max_memory,
        unpack_returned_tuples=False,
        register_eval=False,
        register_builtins=False,
    )
    runner = runtime.execute(_LUA_RUNNER_SOURCE)
    _THREAD_STATE.runner_entry = (max_memory, runtime, runner)
    return runner


def _reset_runner() -> None:
    _THREAD_STATE.runner_entry = None


def _raise_runtime_error(
    message: str,
    missing_kind: str | None,
    missing_name: str | None,
    source: str | None,
) -> None:
    if missing_name is not None:
        access: GlobalAccess = "write" if missing_kind == "write" else "read"
        action = "cannot assign global" if access == "write" else "undefined global"
        raise LuaRuntimeError(
            _with_source(source, f"{action} {missing_name!r}"),
            global_name=missing_name,
            global_access=access,
        )
    raise LuaRuntimeError(_with_source(source, message))


def _to_python_table(
    table: Any,
    *,
    active: set[str],
    remaining: list[int],
    depth: int,
    max_depth: int,
    source: str | None,
) -> dict[Any, Any] | list[Any]:
    if depth > max_depth:
        raise LuaError(_with_source(source, f"Lua table nesting depth ({max_depth}) exceeded"))
    table_id = repr(table)
    if table_id in active:
        raise LuaError(_with_source(source, "cyclic Lua table"))
    active.add(table_id)
    try:
        entries: dict[Any, Any] = {}
        for raw_key, raw_value in table.items():
            remaining[0] -= 1
            if remaining[0] < 0:
                raise LuaRuntimeError(_with_source(source, "Lua table entry limit exceeded"))
            key = _to_python_key(raw_key, source=source)
            if key in entries:
                raise LuaError(_with_source(source, f"colliding Lua table key {key!r}"))
            entries[key] = _to_python_value(
                raw_value,
                active=active,
                remaining=remaining,
                depth=depth + 1,
                max_depth=max_depth,
                source=source,
            )
    finally:
        active.remove(table_id)

    count = len(entries)
    if count and all(type(key) is int and 1 <= key <= count for key in entries):
        return [entries[index] for index in range(1, count + 1)]
    return entries


def _to_python_key(value: Any, *, source: str | None) -> str | int | float | bool:
    lua_kind = lua51.lua_type(value)
    if lua_kind is not None:
        raise LuaError(_with_source(source, f"unsupported Lua table key type {lua_kind!r}"))
    if isinstance(value, float) and not math.isfinite(value):
        raise LuaSyntaxError(_with_source(source, f"non-finite number {value!r}"))
    if isinstance(value, (str, int, float, bool)):
        return value
    raise LuaError(_with_source(source, f"unsupported Lua table key type {type(value).__name__!r}"))


def _to_python_value(
    value: Any,
    *,
    active: set[str],
    remaining: list[int],
    depth: int,
    max_depth: int,
    source: str | None,
) -> Any:
    lua_kind = lua51.lua_type(value)
    if lua_kind == "table":
        return _to_python_table(
            value,
            active=active,
            remaining=remaining,
            depth=depth,
            max_depth=max_depth,
            source=source,
        )
    if lua_kind is not None:
        raise LuaError(_with_source(source, f"unsupported Lua value type {lua_kind!r}"))
    if isinstance(value, float) and not math.isfinite(value):
        raise LuaSyntaxError(_with_source(source, f"non-finite number {value!r}"))
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise LuaError(_with_source(source, f"unsupported Lua value type {type(value).__name__!r}"))


def _with_source(source: str | None, message: str) -> str:
    return f"{source}: {message}" if source else message
