"""The helper the dispatcher runs on a host, one action per call.

Fractal pipes this file's source to ``python3 -`` on the host (over SSH, or through a local
shell for Fractal itself), followed by a call of `main` with the request, and reads one JSON
object back. It uses only the standard library and runs on Python 3.12, the oldest Python of
the hosts, because it runs with the host's system Python, not the repository's.

Every process of a job carries ``REASON8_JOB_TOKEN=<job id>.<attempt>`` in its environment,
inherited from the wrapper that starts it. The headless engines start in sessions of their
own, so a process group or session does not hold all of a job; the token does, even for
processes whose parent died. Processes are found by that exact variable and killed by PID,
never by a pattern on their command line.
"""

import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time

TOKEN_VARIABLE = "REASON8_JOB_TOKEN"
KEEP_AWAKE_TOKEN = "keep-awake"
# by the executable's name: the engine renames its main thread, so its comm is "recoil-main"
ENGINE_NAMES = ("spring-headless", "spring", "spring-dedicated")

# The wrapper waits for its identity file before it starts the command, so a command never
# runs without the record that lets the dispatcher find, adopt or stop it.
WRAPPER = """#!/bin/bash
prefix=$1
working_directory=$2
nice_level=$3
for _ in $(seq 300); do
	[ -e "$prefix.identity.json" ] && break
	sleep 0.1
done
[ -e "$prefix.identity.json" ] || exit 125
code=126
if cd "$working_directory"; then
	nice -n "$nice_level" bash "$prefix.command.sh" </dev/null
	code=$?
fi
printf '%s\\n' "$code" >"$prefix.exit.part" && mv "$prefix.exit.part" "$prefix.exit"
"""


def main(request):
    actions = {
        "probe": probe,
        "launch": launch,
        "stop": stop,
        "tail": tail,
        "inventory": inventory,
        "attempt_file": attempt_file,
        "prepare_stage": prepare_stage,
        "publish_stage": publish_stage,
        "disk_free": check_disks,
        "remove_files": remove_files,
    }
    try:
        result = actions[request["action"]](request)
    except Exception as error:  # the dispatcher needs the reason, not a traceback
        result = {"error": f"{type(error).__name__}: {error}"}
    sys.stdout.write(json.dumps(result) + "\n")


def probe(request):
    """The host's free memory, disk, GPU and engines, and the state of the given attempts."""
    processes = read_processes()
    tokens = {attempt["token"] for attempt in request.get("attempts", [])}
    attempts = {
        attempt["token"]: attempt_state(attempt["prefix"], attempt["token"], processes)
        for attempt in request.get("attempts", [])
    }
    engines_outside = sum(
        1
        for process in processes.values()
        if process["name"] in ENGINE_NAMES and process["token"] not in tokens
    )
    result = {
        "boot_id": boot_id(),
        "cpus": os.cpu_count(),
        "load": os.getloadavg()[0],
        "engines_outside": engines_outside,
        "attempts": attempts,
        "code_present": [
            directory
            for directory in request.get("code_directories", [])
            if os.path.isdir(os.path.expanduser(directory))
        ],
        "stage_present": _present_verified_stages(request.get("stage_verified", [])),
        "time": time.time(),
        **memory(),
    }
    if request.get("disk_paths"):
        result["disk"] = {path: disk_free(path) for path in request["disk_paths"]}
    if request.get("nvidia_smi"):
        result["gpu"] = gpu(request["nvidia_smi"])
    keep_awake = request.get("keep_awake")
    if keep_awake is not None:
        try:
            result["keep_awake"] = manage_keep_awake(keep_awake, processes)
        except (OSError, subprocess.SubprocessError) as error:
            # the host may fall asleep, but its jobs still have to be followed and stopped
            result["keep_awake_error"] = f"{type(error).__name__}: {error}"
    return result


def launch(request):
    """Start one attempt of a job in a session of its own and record who it is."""
    prefix = os.path.expanduser(request["prefix"])
    identity_path = prefix + ".identity.json"
    if os.path.exists(identity_path):
        return {"error": f"attempt already launched: {identity_path}"}
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    job_directory = os.path.expanduser(request["environment"].get("REASON8_JOB_DIR", ""))
    if job_directory:
        os.makedirs(job_directory, exist_ok=True)
    write_file(prefix + ".command.sh", request["command"] + "\n")
    write_file(prefix + ".wrapper.sh", WRAPPER)
    environment = dict(os.environ)
    for name, value in request["environment"].items():
        environment[name] = os.path.expanduser(value)
    path_prefix = [os.path.expanduser(entry) for entry in request.get("path", [])]
    if path_prefix:
        environment["PATH"] = os.pathsep.join([*path_prefix, environment.get("PATH", "")])
    environment[TOKEN_VARIABLE] = request["token"]
    working_directory = os.path.expanduser(request["working_directory"])
    with open(prefix + ".log", "ab") as log:
        process = subprocess.Popen(
            [
                "bash",
                prefix + ".wrapper.sh",
                prefix,
                working_directory,
                str(request.get("nice", 0)),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
    identity = {
        "pid": process.pid,
        "start_time": start_time(process.pid),
        "boot_id": boot_id(),
        "launched": time.time(),
        "prefix": prefix,
    }
    write_file(identity_path, json.dumps(identity))
    return identity


def stop(request):
    """Stop every process of the given attempts: TERM, then KILL after the grace period.

    Returns how many processes of each attempt are still alive (0 when it is stopped)."""
    tokens = set(request["tokens"])
    keep_awake = request.get("keep_awake")
    if keep_awake is not None:
        remove_marker(keep_awake)
    signalled = signal_tokens(tokens, signal.SIGTERM)
    deadline = time.time() + request.get("grace_seconds", 5)
    while signalled and time.time() < deadline and alive_by_token(tokens):
        time.sleep(0.2)
    if alive_by_token(tokens):
        signal_tokens(tokens, signal.SIGKILL)
        deadline = time.time() + 5
        while time.time() < deadline and alive_by_token(tokens):
            time.sleep(0.2)
    remaining = alive_by_token(tokens)
    return {"remaining": {token: remaining.get(token, 0) for token in tokens}}


def tail(request):
    path = os.path.expanduser(request["path"])
    if not os.path.exists(path):
        return {"error": f"no such file: {path}"}
    with open(path, "rb") as log:
        log.seek(0, os.SEEK_END)
        size = log.tell()
        log.seek(max(0, size - request.get("bytes", 20000)))
        text = log.read().decode("utf-8", "replace")
    return {"text": "\n".join(text.splitlines()[-request.get("lines", 40) :])}


def attempt_file(request):
    """Retries share the work folder, so an earlier attempt's list must not be used."""
    directory = request["directory"]
    command = os.path.join(directory, f"attempt-{request['attempt']}.command.sh")
    path = os.path.join(directory, "work", request["file"])
    status = os.lstat(path)
    if not stat.S_ISREG(status.st_mode):
        raise ValueError(f"{path} is not a regular file")
    if status.st_mtime_ns < os.stat(command).st_mtime_ns:
        raise ValueError(f"{path} predates this attempt")
    with open(path, encoding="utf-8") as file:
        return {"text": file.read()}


STAGE_META_DIR = ".reason8-stage"


def check_disks(request):
    keep_awake_dir = request.get("keep_awake_directory")
    if keep_awake_dir:
        marker = os.path.join(os.path.expanduser(keep_awake_dir), "marker")
        if os.path.exists(marker):
            os.utime(marker)
    return {"disk": {path: disk_free(path) for path in request.get("disk_paths", [])}}


def _present_verified_stages(checks):
    present = []
    for entry in checks:
        root = entry.get("root")
        target = entry.get("target")
        digest = entry.get("digest")
        if not (root and target and digest):
            continue
        expanded = os.path.expanduser(root)
        if not os.path.isdir(expanded):
            continue
        resolved_root = os.path.realpath(expanded)
        try:
            destination = resolve_contained(resolved_root, target)
        except ValueError:
            continue
        marker = os.path.join(
            resolved_root, STAGE_META_DIR, "markers", f"{_target_key(target)}.json"
        )
        if _marker_matches(destination, marker, target, digest, os.path.isdir(destination)):
            present.append([target, digest])
    return present


def prepare_stage(request):
    """Validate and prepare a stage destination under ``root`` without following symlinks."""
    root = os.path.expanduser(request["root"])
    os.makedirs(root, exist_ok=True)
    resolved_root = os.path.realpath(root)
    target = request["target"]
    is_dir = bool(request.get("is_dir"))
    digest = request.get("digest")
    destination = resolve_contained(resolved_root, target)
    meta_root = _ensure_meta_dir(resolved_root)
    key = _target_key(target)
    marker = os.path.join(meta_root, "markers", f"{key}.json")
    if digest is not None and _marker_matches(destination, marker, target, digest, is_dir):
        return {"status": "present", "path": destination}
    partial_dir = os.path.join(meta_root, "partial")
    os.makedirs(partial_dir, exist_ok=True)
    _check_type(destination, is_dir)
    if digest is not None:
        temp_path = os.path.join(meta_root, "tmp", key)
        _check_type(temp_path, is_dir)
        os.makedirs(temp_path if is_dir else os.path.dirname(temp_path), exist_ok=True)
        return {
            "status": "stage",
            "path": destination,
            "temp_path": temp_path,
            "partial_dir": partial_dir,
        }
    _invalidate_overlapping_markers(meta_root, target)
    os.makedirs(destination if is_dir else os.path.dirname(destination), exist_ok=True)
    return {
        "status": "stage",
        "path": destination,
        "temp_path": None,
        "partial_dir": partial_dir,
    }


def publish_stage(request):
    """Verify the staged copy's manifest digest and atomically publish it to ``target``."""
    resolved_root = os.path.realpath(os.path.expanduser(request["root"]))
    target = request["target"]
    destination = resolve_contained(resolved_root, target)
    meta_root = _ensure_meta_dir(resolved_root)
    key = _target_key(target)
    temp_path = os.path.join(meta_root, "tmp", key)
    marker = os.path.join(meta_root, "markers", f"{key}.json")
    is_dir = bool(request.get("is_dir"))
    expected = request["digest"]
    if _marker_matches(destination, marker, target, expected, is_dir):
        _remove_path(temp_path)
        return {"status": "present", "path": destination}
    _check_type(destination, is_dir)
    actual = _path_manifest_digest(temp_path, is_dir)
    if actual != expected:
        raise ValueError(
            f"staged copy at {temp_path} digest mismatch: expected {expected[:12]},"
            f" got {actual[:12]}"
        )
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    backup = None
    if os.path.lexists(destination):
        backup = os.path.join(meta_root, "tmp", f"{key}.old.{os.getpid()}")
        _remove_path(backup)
        os.rename(destination, backup)
    try:
        _invalidate_overlapping_markers(meta_root, target)
        os.replace(temp_path, destination)
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        write_file(marker, json.dumps({"target": target, "digest": expected}) + "\n")
    except Exception:
        if backup is not None and os.path.lexists(backup) and not os.path.lexists(destination):
            os.rename(backup, destination)
        raise
    if backup is not None:
        _remove_path(backup)
    return {"status": "published", "path": destination}


def resolve_contained(resolved_root, relative):
    """Resolve ``relative`` inside ``resolved_root``, rejecting symlinks and reserved paths."""
    if not relative or relative.startswith(("/", "~")) or relative.endswith("/"):
        raise ValueError(f"invalid relative stage target: {relative!r}")
    parts = [part for part in relative.split("/") if part]
    if any(part in (".", "..") for part in parts) or parts[0] == STAGE_META_DIR:
        raise ValueError(f"invalid relative stage target: {relative!r}")
    current = resolved_root
    for part in parts:
        current = os.path.join(current, part)
        if os.path.islink(current):
            raise ValueError(f"{relative!r} traverses a symlink at {current}")
        resolved = os.path.realpath(current)
        if os.path.commonpath([resolved_root, resolved]) != resolved_root:
            raise ValueError(f"{relative!r} resolves outside {resolved_root}")
    return os.path.join(resolved_root, *parts)


def _ensure_meta_dir(resolved_root):
    meta_root = os.path.join(resolved_root, STAGE_META_DIR)
    for sub in ("", "tmp", "markers", "partial"):
        candidate = os.path.join(meta_root, sub) if sub else meta_root
        if os.path.islink(candidate):
            raise ValueError(f"stage metadata path is a symlink: {candidate}")
        os.makedirs(candidate, exist_ok=True)
        resolved = os.path.realpath(candidate)
        if os.path.commonpath([resolved_root, resolved]) != resolved_root:
            raise ValueError(f"stage metadata path resolves outside {resolved_root}")
    return meta_root


def _target_key(target):
    return hashlib.sha256(target.encode("utf-8")).hexdigest()[:24]


def _invalidate_overlapping_markers(meta_root, target):
    markers_dir = os.path.join(meta_root, "markers")
    if not os.path.isdir(markers_dir):
        return
    target_parts = target.split("/")
    for name in os.listdir(markers_dir):
        if not name.endswith(".json"):
            continue
        path = os.path.join(markers_dir, name)
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            continue
        other = record.get("target")
        if not isinstance(other, str):
            continue
        other_parts = other.split("/")
        length = min(len(target_parts), len(other_parts))
        if target_parts[:length] == other_parts[:length]:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


def _check_type(path, is_dir):
    if is_dir and os.path.lexists(path) and not os.path.isdir(path):
        raise ValueError(f"{path} exists and is not a directory")
    if not is_dir and os.path.isdir(path):
        raise ValueError(f"{path} exists and is a directory")


def _marker_matches(destination, marker, target, digest, is_dir):
    if not os.path.exists(destination) or os.path.isdir(destination) != is_dir:
        return False
    try:
        with open(marker, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return False
    return record.get("target") == target and record.get("digest") == digest


def _remove_path(path):
    if not os.path.lexists(path):
        return
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def _path_manifest_digest(path, is_dir):
    entries = []
    if not is_dir:
        mode = os.stat(path).st_mode
        entries.append([".", bool(mode & 0o111), _sha256_file(path)])
    else:
        for directory, dirs, names in os.walk(path):
            dirs.sort()
            names.sort()
            for name in names:
                full = os.path.join(directory, name)
                rel = os.path.relpath(full, path).replace(os.sep, "/")
                mode = os.stat(full).st_mode
                entries.append([rel, bool(mode & 0o111), _sha256_file(full)])
    entries.sort()
    return hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1048576):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(request):
    """The files a collection brings back: size and modification time of each, by its path
    relative to ``base``, the folder they are copied from.

    A folder source lists every regular file in it, or only ``files`` (paths relative to it)
    when given; a file source is its folder's one file. ``missing`` names what is not there."""
    source = os.path.expanduser(request["source"]).rstrip("/") or "/"
    listed = request.get("files")
    if os.path.isfile(source):
        if listed is not None:
            raise ValueError(f"a file list needs a directory source: {source}")
        base = os.path.dirname(source)
        listed = [os.path.basename(source)]
    else:
        base = source
    if not os.path.isdir(base):
        return {"base": base, "files": [], "missing": [request["source"]]}
    found = []
    missing = []
    if listed is None:
        for directory, _, names in os.walk(base):
            for name in names:
                path = os.path.join(directory, name)
                status = os.lstat(path)
                if stat.S_ISREG(status.st_mode):
                    found.append([os.path.relpath(path, base), status.st_size, status.st_mtime])
    else:
        for relative in listed:
            try:
                status = os.lstat(os.path.join(base, relative))
            except FileNotFoundError:
                missing.append(relative)
                continue
            if not stat.S_ISREG(status.st_mode):
                missing.append(relative)
                continue
            found.append([relative, status.st_size, status.st_mtime])
    found.sort()
    return {"base": base, "files": found, "missing": missing}


def remove_files(request):
    """Remove the copies a collection brought back, only those still of the size and time
    that were copied; a file that changed since is kept and named."""
    removed = 0
    kept = []
    for relative, size, modified in request["files"]:
        path = os.path.join(request["base"], relative)
        try:
            status = os.lstat(path)
        except FileNotFoundError:
            continue
        if status.st_size != size or int(status.st_mtime) != int(modified):
            kept.append(relative)
            continue
        os.remove(path)
        removed += 1
    return {"removed": removed, "kept": kept}


def attempt_state(prefix, token, processes):
    """running, exited (with its code), lost (gone without an exit record) or unlaunched.

    ``leftover`` counts the attempt's processes still alive, for example engines whose batch
    process died; they are stopped before the job runs again."""
    prefix = os.path.expanduser(prefix)
    leftover = [pid for pid, process in processes.items() if process["token"] == token]
    memory_gb = sum(processes[pid]["rss_kb"] for pid in leftover) / 1048576
    peak_memory_gb = sum(processes[pid]["peak_rss_kb"] for pid in leftover) / 1048576
    engines = sum(1 for pid in leftover if processes[pid]["name"] in ENGINE_NAMES)
    state = {
        "leftover": len(leftover),
        "memory_gb": round(memory_gb, 2),
        "peak_memory_gb": round(peak_memory_gb, 2),
        "engines": engines,
        "directory": os.path.dirname(prefix),
    }
    exit_path = prefix + ".exit"
    if os.path.exists(exit_path):
        with open(exit_path) as exit_file:
            text = exit_file.read().strip()
        return {**state, "state": "exited", "exit_code": int(text) if text else -1}
    identity = read_identity(prefix)
    if identity is None:
        return {**state, "state": "unlaunched"}
    if identity["boot_id"] == boot_id() and start_time(identity["pid"]) == identity["start_time"]:
        return {**state, "state": "running", "pid": identity["pid"]}
    return {**state, "state": "lost"}


def read_identity(prefix):
    try:
        with open(prefix + ".identity.json") as identity_file:
            return json.load(identity_file)
    except FileNotFoundError:
        return None


def read_processes():
    """pid -> executable name, resident memory now and at its peak, and job token, for every
    process this user can read."""
    processes = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as environ_file:
                environ = environ_file.read()
            with open(f"/proc/{entry}/cmdline", "rb") as cmdline_file:
                executable = cmdline_file.read().split(b"\0", 1)[0]
            name = os.path.basename(executable.decode("utf-8", "replace"))
            with open(f"/proc/{entry}/statm") as statm_file:
                resident_pages = int(statm_file.read().split()[1])
            peak_rss_kb = read_peak_rss_kb(entry)
        except (OSError, ValueError, IndexError):
            continue
        token = None
        marker = TOKEN_VARIABLE.encode() + b"="
        for variable in environ.split(b"\0"):
            if variable.startswith(marker):
                token = variable[len(marker) :].decode("utf-8", "replace")
                break
        processes[int(entry)] = {
            "name": name,
            "token": token,
            "rss_kb": resident_pages * os.sysconf("SC_PAGE_SIZE") // 1024,
            "peak_rss_kb": peak_rss_kb,
        }
    return processes


def read_peak_rss_kb(pid):
    """The process's highest resident memory so far (``VmHWM``), 0 when the kernel gives none.

    A headless engine is largest while it loads; kernel page merging then shrinks it by about
    two thirds, so its memory now says nothing about whether it has reached its peak."""
    with open(f"/proc/{pid}/status") as status_file:
        for line in status_file:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return 0


def alive_by_token(tokens):
    counts = {}
    for process in read_processes().values():
        if process["token"] in tokens:
            counts[process["token"]] = counts.get(process["token"], 0) + 1
    return counts


def signal_tokens(tokens, signal_number):
    signalled = 0
    for pid, process in read_processes().items():
        if process["token"] not in tokens or pid == os.getpid():
            continue
        try:
            os.kill(pid, signal_number)
            signalled += 1
        except ProcessLookupError:
            pass
    return signalled


def start_time(pid):
    """The process's start time in clock ticks since boot; with the boot id it names one
    process even after its PID is reused."""
    try:
        with open(f"/proc/{pid}/stat") as stat_file:
            stat = stat_file.read()
    except OSError:
        return None
    return int(stat.rsplit(")", 1)[1].split()[19])


def boot_id():
    with open("/proc/sys/kernel/random/boot_id") as boot_file:
        return boot_file.read().strip()


def memory():
    values = {}
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            name, value = line.split(":", 1)
            values[name] = int(value.split()[0])
    return {
        "memory_available_gb": round(values["MemAvailable"] / 1048576, 2),
        "memory_total_gb": round(values["MemTotal"] / 1048576, 2),
    }


def disk_free(path):
    """The GB free on the file system holding ``path``, for an unprivileged user."""
    try:
        stats = os.statvfs(os.path.expanduser(path))
    except OSError as error:
        return {"error": str(error)}
    return {"free_gb": round(stats.f_bavail * stats.f_frsize / 1024**3, 1)}


def gpu(nvidia_smi):
    """Memory used on the first GPU and the compute processes nvidia-smi lists (none on WSL,
    which does not list them)."""
    try:
        usage = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.splitlines()[0]
        applications = subprocess.run(
            [nvidia_smi, "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError, IndexError) as error:
        return {"error": str(error)}
    used, total = (int(value.strip()) for value in usage.split(","))
    return {"used_mb": used, "total_mb": total, "applications": len(applications)}


def manage_keep_awake(settings, processes):
    """Keep Windows awake while wanted: refresh the marker, and run our own copy of the
    PowerShell loop next to anyone else's. When not wanted, remove the marker; the loop ends
    by itself within half a minute. It also ends when the marker is ten minutes old, so a
    dispatcher that stopped does not keep the PC awake."""
    directory = os.path.expanduser(settings["directory"])
    marker = os.path.join(directory, "marker")
    prefix = os.path.join(directory, "keep-awake")
    if not settings["wanted"]:
        remove_marker(settings)
        return "off"
    os.makedirs(directory, exist_ok=True)
    with open(marker, "a"):
        os.utime(marker)
    if any(process["token"] == KEEP_AWAKE_TOKEN for process in processes.values()):
        return "on"
    write_file(prefix + ".ps1", settings["script"])
    for suffix in (".identity.json", ".exit"):
        if os.path.exists(prefix + suffix):
            os.remove(prefix + suffix)
    windows_script = windows_path(prefix + ".ps1")
    windows_marker = windows_path(marker)
    command = (
        f"'{settings['powershell']}' -NoProfile -ExecutionPolicy Bypass"
        f" -File '{windows_script}' -Marker '{windows_marker}'"
    )
    launch(
        {
            "prefix": prefix,
            "token": KEEP_AWAKE_TOKEN,
            "command": command,
            "working_directory": directory,
            "environment": {},
        }
    )
    return "started"


def remove_marker(settings):
    marker = os.path.join(os.path.expanduser(settings["directory"]), "marker")
    if os.path.exists(marker):
        os.remove(marker)


def windows_path(path):
    return subprocess.run(
        ["wslpath", "-w", path], capture_output=True, text=True, check=True, timeout=15
    ).stdout.strip()


def write_file(path, text):
    with open(path + ".part", "w") as part:
        part.write(text)
    os.replace(path + ".part", path)
