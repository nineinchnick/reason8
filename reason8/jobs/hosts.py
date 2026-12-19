"""The hosts jobs run on, read from ``hosts.toml`` in the jobs directory.

The real file is not committed: it names the machines' addresses. `hosts.example.toml` next to
this module shows every setting; copy it to ``<data>/jobs/hosts.toml`` and fill it in.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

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

    @property
    def is_local(self) -> bool:
        return self.address is None

    @property
    def data_path(self) -> str | None:
        return self.data_directory or self.environment.get("REASON8_DATA_DIR")

    @property
    def disk_paths(self) -> list[str]:
        return sorted(set(self.disk_floor_gb) | set(self.disk_stop_gb))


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
        hosts[name] = Host(name=name, **values)
    if not hosts:
        raise SystemExit(f"{path} names no [hosts.<name>] table")
    return hosts
