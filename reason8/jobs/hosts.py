"""The hosts jobs run on, read from ``hosts.toml`` in the jobs directory.

The real file is not committed: it names the machines' addresses. `hosts.example.toml` next to
this module shows every setting; copy it to ``<data>/jobs/hosts.toml`` and fill it in.
"""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from reason8.jobs.wol import parse_mac

DEFAULT_SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5")
EXAMPLE = Path(__file__).with_name("hosts.example.toml")


@dataclass(frozen=True, kw_only=True)
class Host:
    name: str
    # None runs the helper through a local shell instead of SSH (Fractal itself, and tests)
    address: str | None = None
    ssh: tuple[str, ...] = DEFAULT_SSH
    python: str = "python3"
    work_directory: str = "~/reason8-jobs"
    # where a job without a commit runs
    repository: str = "~"
    environment: dict[str, str] = field(default_factory=dict)
    path: tuple[str, ...] = ()
    # attended hosts are the ones a bare `reason8 jobs pause` or `resume` acts on
    attended: bool = False
    memory_floor_gb: float = 8.0
    # path -> free GB under which no job starts on the host
    disk_floor_gb: dict[str, float] = field(default_factory=dict)
    # path -> free GB under which the host's running jobs are stopped and queued again
    disk_stop_gb: dict[str, float] = field(default_factory=dict)
    # mount point -> the file its file system lives in on another disk, such as WSL's disk
    # file on the Windows drive: what is written there takes room on that drive only while
    # the file can still grow (`reason8 workflow plan`)
    disk_files: dict[str, str] = field(default_factory=dict)
    max_engines: int | None = None
    threads: int | None = None
    gpu: bool = False
    nvidia_smi: str = "nvidia-smi"
    # more GPU memory in use than this, with no job of ours on the GPU, means someone else's
    # training or game holds it
    gpu_busy_mb: int = 4000
    nice: int = 0
    keep_awake: bool = False
    powershell: str = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    stop_grace_seconds: float = 5.0
    # where a collection's relative source paths start; REASON8_DATA_DIR of `environment` when
    # not set
    data_directory: str | None = None
    # rsync's limit for collecting the host's results, in MB/s; none when not set
    collect_mb_per_second: float | None = None
    # the network card a Wake-on-LAN packet is addressed to; without it or `wol_command`
    # the host is never woken
    wol_mac: str | None = None
    wol_broadcast: str = "255.255.255.255"
    wol_port: int = 9
    # sends the wake request in place of our own packet
    wol_command: tuple[str, ...] | None = None
    # the dispatcher wakes the host at most this often
    wol_cooldown_seconds: float = 120.0
    # how long `jobs wake --wait` waits for the host to answer
    wol_wait_seconds: float = 120.0
    # how long a `keep_awake` host is still held awake after a job of ours ends there
    keep_awake_grace_seconds: float = 600.0

    def __post_init__(self) -> None:
        if self.wol_mac is not None:
            parse_mac(self.wol_mac)
        # it goes into a PowerShell script, so nothing but an address is taken
        ipaddress.IPv4Address(self.wol_broadcast)
        if not (isinstance(self.wol_port, int) and 0 < self.wol_port < 65536):
            raise ValueError(f"wol_port is not a port number: {self.wol_port!r}")
        has_env_data = "REASON8_DATA_DIR" in self.environment
        env_data = self.environment.get("REASON8_DATA_DIR")
        if self.data_directory is not None:
            _check_data_root("data_directory", self.data_directory)
        if has_env_data:
            _check_data_root("REASON8_DATA_DIR", env_data or "")
        if self.data_directory is not None and has_env_data:
            if self.data_directory.rstrip("/") != (env_data or "").rstrip("/"):
                raise ValueError(
                    f"data_directory ({self.data_directory!r}) and"
                    f" REASON8_DATA_DIR ({env_data!r}) differ"
                )

    @property
    def is_local(self) -> bool:
        return self.address is None

    @property
    def data_path(self) -> str | None:
        return self.data_directory or self.environment.get("REASON8_DATA_DIR")

    @property
    def disk_paths(self) -> list[str]:
        return sorted(set(self.disk_floor_gb) | set(self.disk_stop_gb))


def _check_data_root(name: str, value: str) -> None:
    if not value or not value.startswith(("/", "~")):
        raise ValueError(f"{name} must be an absolute or '~'-prefixed path: {value!r}")


def host_tables(path: Path) -> dict[str, dict]:
    """Every host's settings as the file has them, also ones only a newer checkout knows."""
    hosts = tomllib.loads(path.read_text(encoding="utf-8")).get("hosts", {})
    if not isinstance(hosts, dict):
        raise ValueError(f"{path}: hosts is not a table")
    return {name: values for name, values in hosts.items() if isinstance(values, dict)}


def load_hosts(path: Path) -> dict[str, Host]:
    """The hosts of a ``hosts.toml``, in the order the file lists them."""
    if not path.exists():
        raise SystemExit(f"no host settings at {path}: copy {EXAMPLE} there and fill it in")
    settings = tomllib.loads(path.read_text(encoding="utf-8"))
    hosts = {}
    for name, values in settings.get("hosts", {}).items():
        values = dict(values)
        for name_of_list in ("ssh", "path"):
            if name_of_list in values:
                values[name_of_list] = tuple(values[name_of_list])
        command = values.get("wol_command")
        if command is not None:
            values["wol_command"] = (
                ("sh", "-c", command) if isinstance(command, str) else tuple(command)
            )
        try:
            hosts[name] = Host(name=name, **values)
        except ValueError as error:
            raise SystemExit(f"{path}: [hosts.{name}]: {error}") from error
    if not hosts:
        raise SystemExit(f"{path} names no [hosts.<name>] table")
    return hosts
