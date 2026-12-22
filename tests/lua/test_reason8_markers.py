import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("lua5.1") is None, reason="widget tests require lua5.1")
def test_trusted_host_relays_allied_points():
    script = Path(__file__).with_suffix(".lua")
    subprocess.run(["lua5.1", script], cwd=script.parents[2], check=True)
