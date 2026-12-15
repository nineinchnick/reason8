"""Audit live and replay counts independently of the bot check exit status."""

import json
import re
from pathlib import Path


def audit(check, log):
    live = check["log"]["governor_by_team"]
    replay = {str(team["team"]): team["replay_budget"] for team in check["teams"]}
    ticks = dict(re.findall(r"team (\d+): officer ticks 600 max_ms ([\d.]+)", log))
    if len(live) != 8 or live.keys() != replay.keys() or live.keys() != ticks.keys():
        raise ValueError("Expected 600 officer ticks and both counts for each of eight teams")
    peaks = {
        team: [source[team]["windows"]["5 min"]["most"] for source in (live, replay)]
        for team in sorted(live)
    }
    decision = max(
        check["log"][kind][team]["max_ms"]
        for team in live
        for kind in ("general_times_by_team", "general_retreats_by_team")
    )
    officer = max(map(float, ticks.values()))
    return dict(
        live_replay=peaks,
        max_ms=decision,
        officer_ms=officer,
        passed=check["ok"]
        and all(team["ok"] for team in live.values())
        and max(max(pair) for pair in peaks.values()) <= 250
        and decision <= 50
        and officer < 2,
    )


if __name__ == "__main__":
    check = json.loads(Path("smoke.check").read_text())
    log = Path("smoke/infolog.txt").read_text(errors="replace")
    print(json.dumps(audit(check, log), indent=2))
