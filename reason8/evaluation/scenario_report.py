"""Format summary tables for scripted scenario runs."""

from __future__ import annotations

from collections.abc import Mapping


def spread_text(table: Mapping[str, Mapping]) -> str:
    """Format a `spread()` table as fixed-width plain text."""

    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:g}"

    lines = [f"{'measure':<16} {'games':>5} {'mean':>9} {'sd':>8} {'min':>8} {'max':>8}"]
    for name, row in table.items():
        lines.append(
            f"{name:<16} {row['games']:>5} {cell(row['mean']):>9} {cell(row['sd']):>8} "
            f"{cell(row['min']):>8} {cell(row['max']):>8}"
        )
    return "\n".join(lines)
