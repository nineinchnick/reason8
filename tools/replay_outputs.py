"""List the checked, clean games of a headless batch, including a partially failed one.

    uv run python tools/replay_outputs.py STATE_DIR REPORT_DIR

REPORT_DIR holds batch.jsonl and check.jsonl. Publish collect.txt there atomically.
"""

import argparse
import json
import sys
from pathlib import Path

from reason8.headless.state import state_path
from reason8.headless.tables import TABLES, table_path
from reason8.openings.clean import clean_games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_dir", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    write_list(args.state_dir, args.report_dir)


def write_list(state_dir: Path, report_dir: Path) -> None:
    batch = report_dir / "batch.jsonl"
    played = set()
    for line in batch.read_text().splitlines():
        row = json.loads(line)
        if row["ok"]:
            played.add(row["target"])
            continue
        reason = f"exit {row.get('exit_code', 'unknown')}"
        if row.get("desyncs"):
            reason = f"desync at frame {row['first_desync_frame']}"
        elif row.get("timed_out"):
            reason = "timed out"
        elif row.get("missing"):
            reason = "missing " + ", ".join(row["missing"])
        print(f"{row['target']}: {reason}", file=sys.stderr)

    files = []
    if played:
        checked = checked_states(report_dir / "check.jsonl", batch)
        verdicts = clean_games()
        clean = set(verdicts.filter(verdicts["clean"])["replay_file_name"])
        for name in sorted(played & clean):
            state = state_path(state_dir, Path(name))
            if state not in checked:
                raise ValueError(f"no table check for {state}")
            files.append(state)
            files.extend(table_path(state, table) for table in TABLES)

    partial = report_dir / "collect.txt.part"
    partial.write_text("".join(f"{path.relative_to(state_dir)}\n" for path in files))
    partial.replace(report_dir / "collect.txt")


def checked_states(report: Path, batch: Path) -> set[Path]:
    if report.stat().st_mtime_ns < batch.stat().st_mtime_ns:
        raise ValueError(f"{report} predates this batch")
    checked = set()
    with report.open() as checks:
        for line in checks:
            row = json.loads(line)
            if "snapshots" not in row["counts"]:
                raise ValueError(f"expected headless tables --check output in {report}")
            checked.add(Path(row["state_file"]))
    return checked


if __name__ == "__main__":
    main()
