"""Sandboxed Lua 5.1 loader for game, map, and AI data files."""

from __future__ import annotations

import math
import threading
from typing import Any, Literal

import lupa.lua51 as lua51

MAX_MEMORY = 16 * 1024 * 1024
MAX_DEPTH = 64

type GlobalAccess = Literal["read", "write"]

# lupa executes Lua rather than parsing an AST, so loadstring/setfenv/pcall run inside Lua
# to keep BAR data files isolated from os/io/debug/require and trap undefined globals.
_LUA_RUNNER = """
string.dump = nil
local stdlib = {
    pairs = pairs, ipairs = ipairs, next = next, type = type,
    tonumber = tonumber, tostring = tostring, select = select, unpack = unpack,
    math = math, table = table, string = string,
}
local vfs = {
    DirList = function() return {} end,
    FileExists = function() return false end,
}
return function(code, allow_stdlib, vfs_stub)
    local fn, err = loadstring(code, "=lua")
    if not fn then return "syntax", tostring(err) end
    local env = {}
    if allow_stdlib then
        for k, v in pairs(stdlib) do env[k] = v end
        env.getfenv = function(lvl)
            if lvl == nil or lvl == 0 or lvl == 1 then return env end
            error("getfenv level not allowed", 0)
        end
    end
    if vfs_stub then env.VFS = vfs end
    local access, missing
    local mt = {
        __index = function(_, key)
            if vfs_stub and key == "Spring" then return nil end
            access, missing = "read", tostring(key)
            error("undefined global " .. missing, 0)
        end,
    }
    if not allow_stdlib then
        mt.__newindex = function(_, key)
            access, missing = "write", tostring(key)
            error("cannot assign global " .. missing, 0)
        end
    end
    setfenv(fn, setmetatable(env, mt))
    local ok, res = pcall(fn)
    if not ok then return "runtime", tostring(res), access, missing end
    return "ok", res
end
"""

_THREAD_STATE = threading.local()


class LuaError(ValueError):
    """A Lua data file could not be parsed, run safely, or converted to Python data."""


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
        raise LuaSyntaxError(_qualify(source, f"invalid UTF-8 bytes: {error}")) from error


def load_lua_table(
    text: str,
    *,
    allow_stdlib: bool = False,
    vfs_stub: bool = False,
    source: str | None = None,
    max_memory: int = MAX_MEMORY,
    max_depth: int = MAX_DEPTH,
) -> dict[Any, Any] | list[Any]:
    """Run a Lua 5.1 data chunk in a restricted environment and return its table."""
    if text.startswith("\x1b"):
        raise LuaSyntaxError(_qualify(source, "Lua bytecode is not allowed"))

    try:
        status, payload, *missing = _runner(max_memory)(text, allow_stdlib, vfs_stub)
    except lua51.LuaMemoryError as error:
        _THREAD_STATE.runner = None
        raise LuaRuntimeError(_qualify(source, "Lua memory limit exceeded")) from error
    except lua51.LuaError as error:
        _THREAD_STATE.runner = None
        raise LuaRuntimeError(_qualify(source, str(error))) from error
    except UnicodeDecodeError as error:
        raise LuaError(_qualify(source, f"invalid UTF-8 string in Lua result: {error}")) from error

    if status == "syntax":
        raise LuaSyntaxError(_qualify(source, payload))
    if status != "ok":
        if payload == "not enough memory":
            _THREAD_STATE.runner = None
            raise LuaRuntimeError(_qualify(source, "Lua memory limit exceeded"))
        access, name = missing if len(missing) == 2 else (None, None)
        if name is not None:
            action = "cannot assign global" if access == "write" else "undefined global"
            raise LuaRuntimeError(
                _qualify(source, f"{action} {name!r}"), global_name=name, global_access=access
            )
        raise LuaRuntimeError(_qualify(source, payload))

    if lua51.lua_type(payload) != "table":
        got = lua51.lua_type(payload) or ("nil" if payload is None else type(payload).__name__)
        raise LuaSyntaxError(_qualify(source, f"expected a Lua table, got {got}"))

    try:
        return _to_python_table(payload, active=set(), depth=0, max_depth=max_depth, source=source)
    except UnicodeDecodeError as error:
        raise LuaError(_qualify(source, f"invalid UTF-8 string in Lua result: {error}")) from error


def _runner(max_memory: int) -> Any:
    cached = getattr(_THREAD_STATE, "runner", None)
    if cached is not None and cached[0] == max_memory:
        return cached[2]
    runtime = lua51.LuaRuntime(
        max_memory=max_memory,
        unpack_returned_tuples=False,
        register_eval=False,
        register_builtins=False,
    )
    runner = runtime.execute(_LUA_RUNNER)
    _THREAD_STATE.runner = (max_memory, runtime, runner)
    return runner


def _to_python_table(
    table: Any, *, active: set[str], depth: int, max_depth: int, source: str | None
) -> dict[Any, Any] | list[Any]:
    if depth > max_depth:
        raise LuaError(_qualify(source, f"Lua table nesting depth ({max_depth}) exceeded"))
    table_id = repr(table)
    if table_id in active:
        raise LuaError(_qualify(source, "cyclic Lua table"))
    active.add(table_id)
    try:
        entries: dict[Any, Any] = {}
        for raw_key, raw_value in table.items():
            key = _check_scalar(raw_key, is_key=True, source=source)
            if key in entries:
                raise LuaError(_qualify(source, f"colliding Lua table key {key!r}"))
            if lua51.lua_type(raw_value) == "table":
                entries[key] = _to_python_table(
                    raw_value, active=active, depth=depth + 1, max_depth=max_depth, source=source
                )
            else:
                entries[key] = _check_scalar(raw_value, is_key=False, source=source)
    finally:
        active.remove(table_id)

    count = len(entries)
    if count and all(type(key) is int and 1 <= key <= count for key in entries):
        return [entries[index] for index in range(1, count + 1)]
    return entries


def _check_scalar(value: Any, *, is_key: bool, source: str | None) -> Any:
    lua_kind = lua51.lua_type(value)
    if lua_kind is not None:
        role = "table key" if is_key else "value"
        raise LuaError(_qualify(source, f"unsupported Lua {role} type {lua_kind!r}"))
    if isinstance(value, float) and not math.isfinite(value):
        raise LuaSyntaxError(_qualify(source, f"non-finite number {value!r}"))
    if (not is_key and value is None) or isinstance(value, (str, int, float, bool)):
        return value
    role = "table key" if is_key else "value"
    raise LuaError(_qualify(source, f"unsupported Lua {role} type {type(value).__name__!r}"))


def _qualify(source: str | None, message: str) -> str:
    return f"{source}: {message}" if source else message
