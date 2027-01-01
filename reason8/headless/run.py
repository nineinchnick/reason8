"""Run a start script or play back a replay in spring-headless, and measure it.

    uv run reason8 headless run --data-dir data/bar SCRIPT.txt
    uv run reason8 headless run --data-dir data/bar --snapshots REPLAY.sdfz

Each run gets its own write dir (--run-dir, default: a new folder under
<data-dir>/../runs), so runs can go in parallel and never touch the shared
content in --data-dir (engine/, pool/, packages/, maps/), which the engine
reads through SPRING_DATADIR.

For a replay the engine is picked from the replay's header
(<data-dir>/engine/recoil_<version>) and our widget is installed: it sets the
speed, stops the run at game over or at the replay's last frame, and with
--snapshots writes the game state. For a start script, --speed is written
into the script as the MinSpeed/MaxSpeed mod options.

A Windows engine (spring-headless.exe, in a folder on the Windows drive) runs
from WSL the same way: the paths it is given are turned into Windows paths,
and the run dir should be on the Windows drive too. Its CPU time, peak memory
and threads are not measured (they would be WSL's, not the engine's).

Prints one JSON object: frames simulated, wall time, speed, peak memory, CPU
time and desync warnings. A replay that desyncs was not re-simulated
correctly (wrong engine or game version), so the exit code is then non-zero.
"""

from __future__ import annotations

import argparse
import ctypes
import filecmp
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from reason8.replays import sdfz

STATE_WIDGET = Path(__file__).resolve().parent / "widgets" / "reason8_state_export.lua"
STATE_FILE = Path("LuaUI") / "Config" / "reason8_state.jsonl"

# The few settings a headless run needs. Everything else stays at the default.
BASE_SETTINGS = {
    # BAR resolves rapid tags (byar:test) through these hosts
    "RapidTagResolutionOrder": "repos-cdn.beyondallreason.dev;repos.beyondallreason.dev",
    "LogFlushLevel": 0,
    # BAR stops user widgets that use "too much" memory; ours is the only one
    "UserWidgetMemoryLimits": 0,
}


#: The headless engine's file name: on Linux, and on Windows.
HEADLESS_NAMES = ("spring-headless", "spring-headless.exe")
#: prctl option that opts a process and its children into KSM (Linux 6.4 and later).
PR_SET_MEMORY_MERGE = 67
ISOLATED_CPUS_PATH = Path("/sys/devices/system/cpu/isolated")


def parse_cpu_list(text: str) -> set[int]:
    """Parse a Linux CPU list such as ``0-3,8`` into a set of CPU numbers."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            cpus.update(range(int(start_text), int(end_text) + 1))
        else:
            cpus.add(int(part))
    return cpus


def isolated_cpus(path: Path | None = None) -> set[int]:
    """CPUs excluded from the kernel scheduler via ``isolcpus``, or empty if none/unavailable."""
    target = ISOLATED_CPUS_PATH if path is None else path
    try:
        return parse_cpu_list(target.read_text(encoding="utf-8"))
    except OSError:
        return set()


def allowed_cpus(isolated_path: Path | None = None) -> set[int] | None:
    """Online CPUs available to this process minus any isolated CPUs, or None if unsupported."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return set(os.sched_getaffinity(0)) - isolated_cpus(isolated_path)


def resolve_cpu_affinity(
    cpu_affinity: Collection[int] | str | None = None,
    isolated_path: Path | None = None,
) -> set[int] | None:
    """CPU set to pin the headless engine to on Linux, or None to inherit the parent's."""
    if not hasattr(os, "sched_setaffinity"):
        return None
    if cpu_affinity is not None:
        cpus = parse_cpu_list(cpu_affinity) if isinstance(cpu_affinity, str) else set(cpu_affinity)
        return cpus or None
    isolated = isolated_cpus(isolated_path)
    if not isolated:
        return None
    allowed = allowed_cpus(isolated_path)
    return allowed or None


def headless_executable(engine_dir: Path) -> Path | None:
    """The engine's headless executable, Linux or Windows, or None."""
    for name in HEADLESS_NAMES:
        if (engine_dir / name).is_file():
            return engine_dir / name
    return None


def find_engine(data_dir: Path, version: str | None) -> Path:
    engines = data_dir / "engine"
    if version:
        tag = version.split()[0]
        for name in (f"recoil_{tag}", tag):
            if headless_executable(engines / name):
                return engines / name
        raise SystemExit(
            f"engine {tag} is not installed under {engines} (see `reason8 headless setup`)"
        )
    found = sorted(
        {executable.parent for name in HEADLESS_NAMES for executable in engines.glob(f"*/{name}")}
    )
    if not found:
        raise SystemExit(f"no engine under {engines} (see `reason8 headless setup`)")
    return found[-1]


def with_speed(script: str, speed: float) -> str:
    """Add MinSpeed/MaxSpeed to the [MODOPTIONS] section of a start script."""
    options = f"MinSpeed={speed:g};\n\t\tMaxSpeed={speed:g};"
    match = re.search(r"\[modoptions\]\s*\{", script, re.I)
    if match:
        return script[: match.end()] + "\n\t\t" + options + script[match.end() :]
    match = re.search(r"\[game\]\s*\{", script, re.I)
    if not match:
        raise SystemExit("start script has no [GAME] section")
    block = f"\n\t[MODOPTIONS]\n\t{{\n\t\t{options}\n\t}}"
    return script[: match.end()] + block + script[match.end() :]


def log_errors(infolog: Path, limit: int = 5) -> list[str]:
    """Lines that explain a failed run (version mismatch, missing content, desync)."""
    if not infolog.is_file():
        return []
    needles = ("Error", "error:", "corrupt", "not found", "Fatal", "terminate")
    noise = ("is deprecated", "missing model", "LoadSoundFile", "texture atlas")
    hits = []
    for line in infolog.read_text(encoding="utf-8", errors="replace").splitlines():
        if any(needle in line for needle in needles) and not any(word in line for word in noise):
            # desync messages name the players: keep the frame and checksums only
            line = re.sub(r"Sync error for .* in frame", "Sync error for <players> in frame", line)
            line = re.sub(r"from demo player (\d+) \(.*?\) does", r"from demo player \1 does", line)
            hits.append(line.strip()[:300])
    return hits[:limit]


def export_errors(infolog: Path) -> list[str]:
    """Explicit `[R8] ERROR` lines logged by the state export widget."""
    if not infolog.is_file():
        return []
    return [
        line.strip()[:300]
        for line in infolog.read_text(encoding="utf-8", errors="replace").splitlines()
        if "[R8] ERROR" in line
    ]


DESYNC_PATTERN = re.compile(
    r"\[DESYNC WARNING\].*for frame-number (\d+)|Sync error for .* in frame (\d+)"
)


def desyncs(infolog: Path) -> tuple[int, int | None]:
    """(number of desync messages, first desynced frame).

    While a replay plays, the engine compares its own state checksum with the
    ones the original players sent (every 60 frames) and logs each mismatch.
    None at all means the re-simulation matched the original game.
    """
    if not infolog.is_file():
        return 0, None
    frames = []
    with infolog.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            match = DESYNC_PATTERN.search(line)
            if match:
                frames.append(int(match.group(1) or match.group(2)))
    return len(frames), (min(frames) if frames else None)


@dataclass(frozen=True, kw_only=True)
class LaunchRequest:
    target: Path
    data_dir: Path
    engine_dir: Path
    run_dir: Path | None
    keep: bool
    out: Path | None
    timeout: float
    cpu_affinity: Collection[int] | str | None
    header: sdfz.DemoHeader | None
    script: str | None
    widgets: tuple[Path, ...]
    settings: dict[str, str | int]

    def game_identity(self) -> dict:
        if self.script is None:
            raise ValueError("A replay has no launch script")
        return {
            "timeout": self.timeout,
            "script_sha256": hashlib.sha256(self.script.encode()).hexdigest(),
            "settings": self.settings,
        }


def parse_settings(items: Collection[str]) -> tuple[tuple[str, str], ...]:
    parsed: list[tuple[str, str]] = []
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"setting {item!r} must be in KEY=VALUE form")
        parsed.append((key, value))
    return tuple(parsed)


def prepare(
    target: Path,
    *,
    data_dir: Path,
    engine_dir: Path | None = None,
    run_dir: Path | None = None,
    keep: bool = False,
    out: Path | None = None,
    timeout: float = 3600,
    cpu_affinity: Collection[int] | str | None = None,
    script: str | None = None,
    variables: Collection[tuple[str, str]] = (),
    speed: float = 100,
    threads: int = 0,
    snapshots: bool = False,
    snapshot_seconds: float = 5,
    max_frame: int = 0,
    extra_widgets: Collection[Path] = (),
    overrides: Collection[tuple[str, str]] = (),
) -> LaunchRequest:
    data_dir = data_dir.resolve()
    target = target.resolve()
    is_replay = target.suffix.lower() in (".sdfz", ".sdf")
    header = sdfz.read_header(target) if is_replay else None
    if engine_dir is None:
        engine_dir = find_engine(data_dir, header.engine_version if header else None)
    else:
        engine_dir = engine_dir.resolve()

    settings = dict(BASE_SETTINGS)
    widgets = [Path(widget).resolve() for widget in extra_widgets]
    if header is not None:
        # the replay's own script decides the mod options, so the widget sets the speed
        widgets.append(STATE_WIDGET)
        settings["Reason8SnapshotFrames"] = int(snapshot_seconds * 30) if snapshots else 0
        settings["Reason8Events"] = 1 if snapshots else 0
        settings["Reason8Speed"] = int(speed)
        if not max_frame and header.frames:
            max_frame = header.frames + 30
        settings["Reason8MaxFrame"] = int(max_frame or 0)
        # a replay is served on UDP port 8452 by default, so a second playback on the
        # same machine dies with "bind: Address already in use"; 0 = any free port
        settings["HostPortDefault"] = 0
        script = None
    else:
        if script is None:
            script = target.read_text(encoding="utf-8")
        for name, value in variables:
            script = script.replace("$" + name, value)
        if speed:
            script = with_speed(script, speed)
        if snapshots:
            # the host spectates; the widget records the game as it is played, and the
            # script's own mod options end it and set its speed
            widgets.append(STATE_WIDGET)
            settings["Reason8SnapshotFrames"] = int(snapshot_seconds * 30)
            settings["Reason8Events"] = 1
    if threads:
        settings["WorkerThreadCount"] = threads
    settings.update(overrides)

    return LaunchRequest(
        target=target,
        data_dir=data_dir,
        engine_dir=engine_dir,
        run_dir=run_dir.resolve() if run_dir else None,
        keep=keep,
        out=out,
        timeout=timeout,
        cpu_affinity=cpu_affinity,
        header=header,
        script=script,
        widgets=tuple(widgets),
        settings=settings,
    )


def play(request: LaunchRequest) -> dict:
    data_dir = request.data_dir
    engine_dir = request.engine_dir
    header = request.header
    widgets = request.widgets
    if request.run_dir:
        run_dir = request.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        runs = data_dir.parent / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=runs))

    launch = request.target
    if request.script is not None:
        launch = run_dir / "script.txt"
        launch.write_text(request.script, encoding="utf-8")
    if widgets:
        widget_dir = run_dir / "LuaUI" / "Widgets"
        widget_dir.mkdir(parents=True, exist_ok=True)
        for widget in widgets:
            shutil.copy2(widget, widget_dir / widget.name)
        config = run_dir / "LuaUI" / "Config" / "BYAR.lua"
        if not config.exists():
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text(widget_config(widgets), encoding="utf-8")
    (run_dir / "springsettings.cfg").write_text(
        "".join(f"{key} = {value}\n" for key, value in request.settings.items()), encoding="utf-8"
    )
    # the archive scan of a big pool takes seconds; reuse the shared cache when there is one
    cache = data_dir / "cache"
    if cache.is_dir() and not (run_dir / "cache").exists():
        shutil.copytree(cache, run_dir / "cache")

    executable = headless_executable(engine_dir)
    if executable is None:
        raise SystemExit(f"{engine_dir} has no {' or '.join(HEADLESS_NAMES)}")
    windows = executable.suffix == ".exe"
    as_argument = windows_path if windows else str
    command = [
        str(executable),
        "--isolation",
        "--write-dir",
        as_argument(run_dir),
        as_argument(launch),
    ]
    environment = {**os.environ, "SPRING_DATADIR": str(data_dir)}
    if windows:
        environment["WSLENV"] = wslenv_with(environment.get("WSLENV", ""), "SPRING_DATADIR/p")
    target_cpus = None if windows else resolve_cpu_affinity(request.cpu_affinity)

    def prepare_engine() -> None:
        if target_cpus:
            os.sched_setaffinity(0, target_cpus)
        offer_pages_for_merging()

    state = run_dir / STATE_FILE
    # Clear any stale export from an earlier run sharing the same --run-dir.
    state.unlink(missing_ok=True)
    start_time = time.monotonic()
    timed_out = False
    with (run_dir / "stdout.txt").open("w") as stdout_file:
        process = subprocess.Popen(
            command,
            cwd=run_dir,
            stdout=stdout_file,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
            preexec_fn=None if windows else prepare_engine,
        )
        peak_threads = 0
        deadline = start_time + request.timeout
        wait_error: str | None = None
        while True:
            try:
                # wait4 gives the child's own CPU time and peak memory
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            except ChildProcessError as error:
                wait_error = f"child process {process.pid} could not be awaited: {error}"
                status, usage = None, None
                break
            if pid:
                break
            try:
                process_status = Path(f"/proc/{process.pid}/status").read_text()
                match = re.search(r"^Threads:\s+(\d+)", process_status, re.M)
                peak_threads = max(peak_threads, int(match.group(1)) if match else 0)
            except OSError:
                pass
            if time.monotonic() > deadline:
                timed_out = True
                if windows:
                    stop_windows_engine(run_dir)
                os.killpg(process.pid, signal.SIGKILL)
                deadline = float("inf")
            time.sleep(0.5)
    wall_seconds = time.monotonic() - start_time
    process.returncode = -1 if wait_error is not None else os.waitstatus_to_exitcode(status)

    infolog = run_dir / "infolog.txt"
    load_seconds, sim_seconds, frames = sim_window(infolog)
    frames = max(frames, 0)
    sim_seconds = max(sim_seconds, 1e-9)
    if windows:
        usage = None  # WSL's process that relays to the engine, not the engine
        peak_threads = None
    cpu_seconds = (usage.ru_utime + usage.ru_stime) if usage else None
    desync_count, first_desync = desyncs(infolog)
    minutes, widget_seconds = widget_timing(infolog, load_seconds)
    result = {
        "target": request.target.name,
        "kind": "replay" if header else "script",
        "engine": engine_dir.name,
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "frames": frames,
        "game_minutes": round(frames / 1800, 2),
        "wall_seconds": round(wall_seconds, 1),
        "load_seconds": round(load_seconds, 1),
        "sim_seconds": round(sim_seconds, 1),
        # game minutes per wall minute: simulation only, and including load + shutdown
        "speed_x": round(frames / 30 / sim_seconds, 1),
        "speed_x_with_load": round(frames / 30 / wall_seconds, 1),
        "cpu_seconds": round(cpu_seconds, 1) if cpu_seconds is not None else None,
        "cores_used": round(cpu_seconds / wall_seconds, 2) if cpu_seconds is not None else None,
        "peak_rss_mb": round(usage.ru_maxrss / 1024) if usage else None,
        "peak_threads": peak_threads,
        "desyncs": desync_count,
        "first_desync_frame": first_desync,
        # simulation seconds until each game minute, and the state widget's own time
        "minute_seconds": minutes,
        "widget_seconds": widget_seconds,
        "run_dir": str(run_dir),
    }
    if header:
        result["replay_frames"] = header.frames
        result["replay_engine"] = header.engine_version
        result["replay_game"] = header.game
        result["replay_map"] = header.map
    state = run_dir / STATE_FILE
    if state.is_file():
        result["state_file"] = str(state)
        result["state_bytes"] = state.stat().st_size
    errors: list[str] = []
    if wait_error is not None:
        errors.append(wait_error)
    widget_errors = export_errors(infolog)
    if widget_errors:
        result["export_errors"] = widget_errors
        errors.extend(widget_errors)
    missing_state = bool(request.out and not state.is_file())
    if missing_state:
        result["missing_state"] = True
        errors.append(f"requested state file {STATE_FILE} was not produced for --out {request.out}")
    if process.returncode != 0 or frames <= 0 or errors:
        errors.extend(log_errors(infolog) or log_errors(run_dir / "stdout.txt"))
        result["errors"] = errors
    if request.out and state.is_file() and not widget_errors:
        out_path = request.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(state, out_path)
        result["state_file"] = str(out_path.resolve())
    if process.returncode == 0 and not timed_out and not missing_state and not widget_errors:
        share_archive_cache(run_dir / "cache", cache)
    if not request.keep and not request.run_dir:
        shutil.rmtree(run_dir, ignore_errors=True)
        result["run_dir"] = None
    return result


def share_archive_cache(run_cache: Path, shared_cache: Path) -> None:
    """Copy the archive cache a run brought up to date back to the shared one.

    The engine hashes every archive its cache lacks or lists with another modification
    time, at every start: a shared cache written before the maps were downloaded cost each
    run on Supreme Isthmus 16 s of a 48 s load. Runs write the same content, so the last
    one wins; the rename keeps a run starting meanwhile from copying half a file.
    """
    for updated in sorted(run_cache.glob("ArchiveCache*.lua")):
        target = shared_cache / updated.name
        if target.is_file() and filecmp.cmp(updated, target, shallow=False):
            continue
        shared_cache.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.{os.getpid()}-{threading.get_ident()}")
        shutil.copy2(updated, partial)
        os.replace(partial, target)


def offer_pages_for_merging() -> None:
    """Let the kernel merge this process's identical pages (KSM), and its children's.

    About 3.7 GB of an engine's 5.8 GB are zeros and copies of other pages, and merging
    frees about 4 GB per engine (docs/research/state-extraction.md). The flag is inherited
    across exec. Without KSM in the kernel, or with it switched off, nothing changes; the
    hosts switch it on at boot with tools/enable-ksm.sh.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(PR_SET_MEMORY_MERGE, 1, 0, 0, 0)


def windows_path(path: Path) -> str:
    """A path as a Windows program started from WSL needs it (``C:\\...``)."""
    return subprocess.run(
        ["wslpath", "-w", str(path)], capture_output=True, text=True, check=True
    ).stdout.strip()


def wslenv_with(wslenv: str, entry: str) -> str:
    """WSLENV with `entry` (``NAME/flags``), which passes NAME on to Windows programs."""
    name = entry.split("/")[0]
    kept = [item for item in wslenv.split(":") if item and item.split("/")[0] != name]
    return ":".join([*kept, entry])


def stop_windows_engine(run_dir: Path) -> None:
    """Stop the Windows engine of this run: the one whose command line has its write dir.

    Killing WSL's relay process does not stop the Windows program it started.
    """
    name = windows_path(run_dir).replace("'", "''")
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='spring-headless.exe'\" | "
        f"Where-Object {{ $_.CommandLine -like '*{name}*' }} | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=False)


_LUA_COMMENT = re.compile(r"--\[(?P<level>=*)\[.*?\](?P=level)\]|--[^\n]*", re.S)
_WIDGET_GET_INFO = re.compile(r"\bfunction\s+widget:GetInfo\s*\(\s*\)(.*?)\bend\b", re.S)


def widget_config(widgets: Collection[Path]) -> str:
    """BAR's widget handler config (LuaUI/Config/BYAR.lua) with our widgets switched on.

    Game versions before late 2026 do not enable a new user widget by itself,
    even with `enabled = true` in its GetInfo(): it needs an entry in the order list.
    """
    names = []
    for widget in widgets:
        stripped = _LUA_COMMENT.sub("", widget.read_text(encoding="utf-8"))
        info_match = _WIDGET_GET_INFO.search(stripped)
        if not info_match:
            raise ValueError(f"{widget}: widget has no widget:GetInfo() function")
        match = re.search(
            r"""\bname\s*=\s*(?:"([^"]+)"|'([^']+)')""",
            info_match.group(1),
        )
        if not match:
            raise ValueError(f'{widget}: widget:GetInfo() has no matchable name = "..." entry')
        names.append(match.group(1) or match.group(2))
    order = "".join(
        f'\t\t["{_escape_lua_string(name)}"] = {i + 1},\n' for i, name in enumerate(names)
    )
    return (
        f"return {{\n\tallowUserWidgets = true,\n\tdata = {{}},\n\torder = {{\n{order}\t}},\n}}\n"
    )


def _escape_lua_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def sim_window(infolog: Path) -> tuple[float, float, int]:
    """(load seconds, simulation seconds, last frame) from the engine log's timestamps.

    Loading ends at the last line logged before frame 1; the simulation ends at
    the first line logged at the last frame (shutdown is not counted).
    """
    pattern = re.compile(r"^\[t=(\d+):(\d+):(\d+\.\d+)\]\[f=(-?\d+)\]")
    load_end = 0.0
    last_frame, last_frame_time = -1, 0.0
    if not infolog.is_file():
        return 0.0, 0.0, -1
    with infolog.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            match = pattern.match(line)
            if not match:
                continue
            seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
            frame = int(match.group(4))
            if frame <= 0 and last_frame <= 0:
                load_end = seconds
            if frame > last_frame:
                last_frame, last_frame_time = frame, seconds
    return load_end, max(last_frame_time - load_end, 0.0), last_frame


WIDGET_LINE = re.compile(
    r"^\[t=(\d+):(\d+):(\d+\.\d+)\]\[f=-?\d+\] \[R8\] (minute (\d+)|widget time ([\d.]+) s)"
)


def widget_timing(infolog: Path, load_seconds: float) -> tuple[list[float], float | None]:
    """(simulation seconds until each game minute, the widget's own seconds) from the lines
    the state widget logs: one at the start of every game minute, and its own time at the
    end when ``Reason8Timing`` is set. Empty and None without them."""
    minutes: list[float] = []
    widget_seconds = None
    if not infolog.is_file():
        return minutes, widget_seconds
    with infolog.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if "[R8] " not in line:
                continue
            match = WIDGET_LINE.match(line)
            if not match:
                continue
            seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
            if match.group(5) is not None:
                minutes.append(round(max(seconds - load_seconds, 0.0), 1))
            else:
                widget_seconds = float(match.group(6))
    return minutes, widget_seconds


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("target", help="a start script (.txt) or a replay (.sdfz)")
    parser.add_argument(
        "--data-dir", required=True, help="content dir: engine/ pool/ packages/ maps/"
    )
    parser.add_argument(
        "--engine-dir", help="engine folder (default: from the replay, or the newest)"
    )
    parser.add_argument(
        "--run-dir", help="write dir for this run (default: a new temp folder, removed)"
    )
    parser.add_argument("--keep", action="store_true", help="keep the temp run dir (logs, demo)")
    parser.add_argument("--speed", type=float, default=100, help="game speed to ask for (0: leave)")
    parser.add_argument(
        "--threads", type=int, default=0, help="WorkerThreadCount (0: engine default)"
    )
    parser.add_argument(
        "--timeout", type=float, default=3600, help="kill the engine after this many s"
    )
    parser.add_argument(
        "--widget", action="append", default=[], help="extra widget file to install"
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="engine setting"
    )
    parser.add_argument(
        "--var", action="append", default=[], metavar="NAME=VALUE", help="script: $NAME"
    )
    parser.add_argument("--snapshots", action="store_true", help="write state snapshots")
    parser.add_argument(
        "--snapshot-seconds", type=float, default=5, help="game seconds per snapshot"
    )
    parser.add_argument("--max-frame", type=int, default=0, help="replay: stop at this frame")
    parser.add_argument("--out", help="copy the state file here")
    parser.add_argument(
        "--cpu-affinity",
        default=None,
        help="Linux CPU list (e.g. 0-3,8); default excludes isolated CPUs",
    )


def run(args: argparse.Namespace, *, cpu_affinity: Collection[int] | str | None = None) -> int:
    try:
        variables = parse_settings(args.var)
        overrides = parse_settings(args.set)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    request = prepare(
        Path(args.target),
        data_dir=Path(args.data_dir),
        engine_dir=Path(args.engine_dir) if args.engine_dir else None,
        run_dir=Path(args.run_dir) if args.run_dir else None,
        keep=args.keep,
        out=Path(args.out) if args.out else None,
        timeout=args.timeout,
        cpu_affinity=cpu_affinity if cpu_affinity is not None else args.cpu_affinity,
        variables=variables,
        speed=args.speed,
        threads=args.threads,
        snapshots=args.snapshots,
        snapshot_seconds=args.snapshot_seconds,
        max_frame=args.max_frame,
        extra_widgets=tuple(map(Path, args.widget)),
        overrides=overrides,
    )
    result = play(request)
    print(json.dumps(result, indent=1))
    ok = (
        result["exit_code"] == 0
        and not result["timed_out"]
        and not result["desyncs"]
        and not result.get("missing_state")
        and not result.get("export_errors")
    )
    return 0 if ok else 1
