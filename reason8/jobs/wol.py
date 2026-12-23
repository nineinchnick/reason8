"""Wake a sleeping host with a Wake-on-LAN magic packet, sent from this machine.

WSL's NAT network keeps a broadcast inside the virtual network, so on WSL the packet is sent
by Windows PowerShell through the PC's own network card. ``wol_command`` in ``hosts.toml``
replaces both ways of sending.
"""

from __future__ import annotations

import re
import socket
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from reason8.jobs.hosts import Host

# exists only under WSL
WINDOWS_POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
SEND_TIMEOUT_SECONDS = 30
MAC_ADDRESS = re.compile(r"[0-9a-f]{2}([:-])(?:[0-9a-f]{2}\1){4}[0-9a-f]{2}", re.IGNORECASE)


class WakeError(Exception):
    """The wake packet could not be sent."""


def can_wake(host: Host) -> bool:
    return host.wol_mac is not None or host.wol_command is not None


def wake(host: Host) -> None:
    """Send one wake request; nothing tells whether the host received it."""
    try:
        if host.wol_command is not None:
            run_sender(list(host.wol_command))
            return
        packet = magic_packet(host.wol_mac)
        if Path(WINDOWS_POWERSHELL).exists():
            run_sender(windows_sender(packet, host.wol_broadcast, host.wol_port))
            return
        send_packet(packet, host.wol_broadcast, host.wol_port)
    except subprocess.CalledProcessError as error:
        output = (error.stderr or error.stdout or "").strip()[-300:]
        raise WakeError(f"the wake command exited {error.returncode}: {output}") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise WakeError(f"the wake packet was not sent: {error}") from error


def magic_packet(mac: str) -> bytes:
    return b"\xff" * 6 + parse_mac(mac) * 16


def parse_mac(mac: str) -> bytes:
    if MAC_ADDRESS.fullmatch(mac) is None:
        raise ValueError(f"not a MAC address (xx:xx:xx:xx:xx:xx or xx-xx-...): {mac!r}")
    return bytes.fromhex(re.sub("[:-]", "", mac))


def send_packet(packet: bytes, broadcast: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sender.sendto(packet, (broadcast, port))


def windows_sender(packet: bytes, broadcast: str, port: int) -> list[str]:
    script = (
        "$ErrorActionPreference = 'Stop'; "
        f"$packet = [byte[]]({','.join(str(byte) for byte in packet)}); "
        "$client = New-Object System.Net.Sockets.UdpClient; "
        "$client.EnableBroadcast = $true; "
        f"[void]$client.Send($packet, $packet.Length, '{broadcast}', {port}); "
        "$client.Close()"
    )
    return [WINDOWS_POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script]


def run_sender(command: list[str]) -> None:
    # powershell.exe reads an open standard input and would hang on it
    subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=SEND_TIMEOUT_SECONDS,
        check=True,
    )
