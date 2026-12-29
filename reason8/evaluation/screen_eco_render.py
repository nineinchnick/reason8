"""Plain-English aligned Markdown and strict JSON rendering for `eval screen-eco`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reason8.evaluation.diagnose_render import TableAlignment, aligned_table
from reason8.evaluation.screen_eco_gates import format_metric_value


def emit_output(markdown_text: str, payload: Mapping[str, Any], json_out: Path | None) -> None:
    """Print Markdown and/or write strict JSON (`allow_nan=False`)."""
    if json_out != Path("-"):
        print(markdown_text, end="")
    if json_out is None:
        return
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    if json_out == Path("-"):
        print(serialized)
        return
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(serialized + "\n", encoding="utf-8")


def render_dry_run_markdown(plan: Mapping[str, Any]) -> str:
    """Render the economy screen dry-run plan as aligned plain-English Markdown."""
    stage_chain = " -> ".join(stage["stage"] for stage in plan["stages"])
    fail_fast_text = "enabled (stop after first failing stage)" if plan["fail_fast"] else "disabled"
    resume_text = "enabled (preflight and reuse matching saved starts)" if plan["resume"] else "off"
    lines = [
        "# Authentic-Clock Economy & Builder Screen Plan (Dry Run)",
        "",
        f"- **Stages:** `{stage_chain}` "
        f"({plan['total_games']} authentic-clock 8v8 games from frame 0; seed `{plan['seed']}`).",
        f"- **Fail-fast:** {fail_fast_text} | **Resume:** {resume_text}.",
        f"- **Opponent:** `{plan['opponent']}` | **Jobs:** `{plan['jobs']}` | "
        f"**Threads:** `{plan['threads']}` | **Free RAM floor:** `{plan['free_memory_gb']:g} GB`.",
        f"- **Output:** `{plan['out_dir'] or '(not set; pass --out DIR to run)'}`.",
    ]
    if plan["game"]:
        lines.append(f"- **Game:** `{plan['game']}`.")
    if plan["engine_dir"]:
        lines.append(f"- **Engine:** `{plan['engine_dir']}`.")
    if plan["baseline_dir"]:
        lines.append(f"- **Baseline:** `{plan['baseline_dir']}`.")
    if plan.get("effective_ai_options") is not None:
        rendered_opts = _format_options(plan["effective_ai_options"])
        lines.append(f"- **Effective AI options:** `{rendered_opts}` ({plan['ai_options_note']}).")
    else:
        lines.append(f"- **Default AI options:** `{', '.join(plan['default_ai_options'])}`.")
        if plan["ai_option_overrides"]:
            lines.append(f"- **AI option overrides:** `{', '.join(plan['ai_option_overrides'])}`.")
        lines.append(f"- **Options resolution:** {plan['ai_options_note']}.")
    lines.append("")

    for stage in plan["stages"]:
        lines.extend(_render_dry_run_stage(stage))
    for note in plan.get("reference_notes") or ():
        lines.extend([note, ""])
    return "\n".join(lines).rstrip() + "\n"


def render_report_markdown(report: Mapping[str, Any]) -> str:
    """Render the verdict, played AI options, stage summaries, and gate tables as Markdown."""
    verdict = report["verdict"]
    stages = report["stages"]
    passed_stages = sum(1 for stage in stages if stage["status"] == "pass")
    failed_stages = sum(1 for stage in stages if stage["status"] == "fail")
    skipped_stages = sum(1 for stage in stages if stage["status"] == "skipped_fail_fast")
    has_baseline = report.get("baseline_dir") is not None
    seed_text = f"; seed `{report['seed']}`" if report.get("seed") is not None else ""

    lines = [
        f"# Authentic-Clock Economy & Builder Screen: {verdict} ({report['candidate_label']})",
        "",
        f"- **Verdict:** **{verdict}** - {passed_stages} passed, {failed_stages} failed, "
        f"{skipped_stages} skipped (fail-fast {'on' if report['fail_fast'] else 'off'}; "
        f"opponent `{report['opponent']}`{seed_text}).",
        f"- **Output:** `{report['out_dir']}`.",
    ]
    if report.get("played_options"):
        lines.append(f"- **Played AI options:** `{_format_options(report['played_options'])}`.")
    if report.get("limits_note"):
        lines.append(f"- **ADR 0004 limits:** {report['limits_note']}.")
    if has_baseline:
        lines.append(f"- **Baseline:** {report['baseline_label']} (`{report['baseline_dir']}`).")
    if report.get("stopped_after_stage"):
        lines.append(
            f"- **Fail-fast stop:** Stopped after stage `{report['stopped_after_stage']}` failed."
        )
    for error in report.get("cross_stage_errors") or ():
        lines.append(f"- **Cross-stage error:** {error}")
    for error in report.get("baseline_cross_stage_errors") or ():
        lines.append(f"- **Baseline comparison unavailable (cross-stage):** {error}")
    lines.append("")

    for stage in stages:
        lines.extend(_render_report_stage(stage, include_baseline=has_baseline))
    for note in report.get("reference_notes") or ():
        lines.extend([note, ""])
    return "\n".join(lines).rstrip() + "\n"


# --- Private helpers: Stage tables and option formatting


def _format_options(options: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(options.items()))


def _render_dry_run_stage(stage: Mapping[str, Any]) -> list[str]:
    est_jobs = min(3, len(stage["starts"]))
    lines = [
        f"## {stage['title']} (`{stage['stage']}`)",
        "",
        f"- **Clock:** `{stage['minutes']:g}` game min "
        f"(timeout `{stage['timeout_seconds']:.0f} s`, "
        f"est. ~`{stage['wall_estimate_min']:g}` min wall at `--jobs {est_jobs}` on 56 GB host).",
        f"- **Targets:** {stage['purpose']}",
        "",
    ]
    start_headers = ["Start", "Map", "Seed", "Side", "Reason8 Faction", "Opponent", "Game Min"]
    start_rows = [
        [
            start["start_id"],
            start["map"],
            str(start["seed"]),
            start["side"],
            start["reason8_faction"],
            start["opponent"],
            f"{start['minutes']:g}",
        ]
        for start in stage["starts"]
    ]
    lines.extend(
        aligned_table(
            start_headers,
            start_rows,
            ("left", "left", "right", "left", "left", "left", "right"),
        )
    )
    lines.append("")
    gate_headers = ["Gate", "Target", "Unit", "Source", "Reference"]
    gate_rows = [
        [
            gate["label"],
            f"{gate['operator']} {gate['threshold']:g}",
            gate["unit"],
            gate["source"],
            gate["reference"],
        ]
        for gate in stage["gates"]
    ]
    lines.extend(aligned_table(gate_headers, gate_rows, ("left", "right", "left", "left", "left")))
    lines.append("")
    return lines


def _render_report_stage(stage: Mapping[str, Any], *, include_baseline: bool) -> list[str]:
    status_badge = stage["status"].upper()
    lines = [f"## {stage['title']} (`{stage['stage']}`): {status_badge}", ""]
    if stage["status"] == "skipped_fail_fast":
        lines.extend([stage.get("skip_reason") or "Skipped by fail-fast.", ""])
        return lines

    wall_note = (
        f", {stage['wall_seconds']:.1f} s wall"
        if isinstance(stage.get("wall_seconds"), int | float)
        else ""
    )
    lines.append(
        f"- **Games:** {stage['valid_games']}/{stage['planned_games']} valid, "
        f"{stage['broken_games']} broken/missing (`{stage['minutes']:g}` game min{wall_note})."
    )
    if stage.get("seat_factory_summary"):
        lines.append(f"- **Seats without factory by 5:00:** {stage['seat_factory_summary']}.")
    for error in stage["errors"]:
        lines.append(f"- **Error:** {error}")
    if stage.get("baseline_status") == "comparison_unavailable":
        lines.append(
            "- **Baseline comparison:** comparison unavailable (candidate verdict is unaffected)."
        )
    for error in stage.get("baseline_errors") or ():
        lines.append(f"- **Baseline error:** {error}")
    for warning in stage.get("warnings") or ():
        lines.append(f"- **Warning:** {warning}")
    lines.append("")
    lines.extend(_render_stage_gate_table(stage["gates"], include_baseline=include_baseline))
    lines.append("")

    broken_games = [game for game in stage["games"] if not game["ok"]]
    if broken_games:
        lines.extend(["### Broken or Failed Starts", ""])
        for game in broken_games:
            reasons = "; ".join(game["problems"]) or "unknown failure"
            lines.append(
                f"- Start `{game['start_id']}` ({game['map_name']}, seed {game['seed']}, "
                f"side `{game['side']}`, {game['faction']}): {reasons}"
            )
        lines.append("")

    if stage.get("health_offenders"):
        lines.extend(["### Health Gate Violations", ""])
        for offender in stage["health_offenders"]:
            lines.append(f"- {offender}")
        lines.append("")

    if stage["red_flags"]:
        lines.extend(
            [
                "### Advisory Diagnostic Red Flags (`eval diagnose`)",
                "",
                "Advisory only: `eval diagnose` applies separate red-flag thresholds and does not "
                "override the stage pass/fail verdict above.",
                "",
            ]
        )
        for flag in stage["red_flags"]:
            lines.append(f"- {flag}")
        lines.append("")
    return lines


def _render_stage_gate_table(
    gates: Sequence[Mapping[str, Any]], *, include_baseline: bool
) -> list[str]:
    headers = ["Gate", "Observed", "Target", "Unit"]
    alignments: list[TableAlignment] = ["left", "right", "right", "left"]
    if include_baseline:
        headers.append("Baseline")
        alignments.append("right")
    headers.extend(["Status", "Source", "Reference"])
    alignments.extend(["left", "left", "left"])

    rows: list[list[str]] = []
    for gate in gates:
        observed = gate.get("observed")
        obs_text = (
            "-"
            if observed is None
            else format_metric_value(
                float(observed), operator=gate["operator"], threshold=float(gate["threshold"])
            )
        )
        target_text = f"{gate['operator']} {gate['threshold']:g}"
        row = [gate["label"], obs_text, target_text, gate["unit"]]
        if include_baseline:
            baseline = gate.get("baseline")
            row.append("-" if baseline is None else format_metric_value(float(baseline)))
        status_text = str(gate["status"]).upper()
        if gate["status"] != "pass" and gate.get("detail"):
            status_text = f"{status_text} ({gate['detail']})"
        row.extend([status_text, gate["source"], gate["reference"]])
        rows.append(row)
    return aligned_table(headers, rows, alignments)
