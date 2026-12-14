"""What the general's forward tilt gained in the bot's explore games, or how noisy the
lane outcomes are in games without one.

    uv run python -m tools.army_tilt_effects OUTCOMES [--tilts TILTS]
        [--zero-arm OUTCOMES --barb-arm OUTCOMES]
    uv run python -m tools.army_tilt_effects OUTCOMES --noise

``OUTCOMES`` is a directory of `tools.army_lane_outcomes`. ``TILTS`` holds each draw
(``game``, ``team``, ``block``, ``beta``, ``probability``), by default the ones the
library recorded (``OUTCOMES/tilts.parquet``). With tilts it prints the
effects of the β levels drawn with their 95% intervals, the built-metal check, the
mechanics and the stop rule's verdict for the highest level against 0 with the fail band
``--band`` (`reason8.army.tilt_effects`); with ``--noise``, the spread of the outcomes and
the games an effect of ``--band`` extractors per player-block needs, for placebo draws
from ``--levels``.
"""

import argparse
from pathlib import Path

import polars as pl
from polars import col

from reason8.army import tilt_effects
from reason8.markdown import table

OUTCOMES = ("extractors_change", "exchange_metal", "held_change", "home_extractors_change")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outcomes", type=Path)
    parser.add_argument("--tilts", type=Path)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--zero-arm", type=Path, help="outcomes of the β = 0 arm")
    parser.add_argument("--barb-arm", type=Path, help="outcomes of the arm with BARb's army")
    parser.add_argument("--ai", default="Reason8")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument(
        "--band", type=float, default=tilt_effects.NEGLIGIBLE, help="the fail band, extractors"
    )
    parser.add_argument(
        "--levels",
        type=lambda text: tuple(int(level) for level in text.split(",")),
        default=tilt_effects.LEVELS,
        help="β levels of the placebo draws with --noise, as 0,3",
    )
    arguments = parser.parse_args(argv)
    blocks = tilt_effects.bot_blocks(
        pl.read_parquet(arguments.outcomes / "player_blocks.parquet"), arguments.ai
    )
    games = pl.read_parquet(arguments.outcomes / "player_games.parquet")
    if arguments.noise:
        print(noise_report(blocks, games, arguments.band, arguments.levels))
        return
    tilts = pl.read_parquet(arguments.tilts or arguments.outcomes / "tilts.parquet")
    metal_ratio = None
    if arguments.zero_arm and arguments.barb_arm:
        metal_ratio = tilt_effects.built_metal_ratio(
            pl.read_parquet(arguments.zero_arm / "player_games.parquet"),
            pl.read_parquet(arguments.barb_arm / "player_games.parquet"),
            arguments.ai,
        )
    print(effects_report(blocks, games, tilts, metal_ratio, arguments.draws, arguments.band))


def effects_report(blocks, games, tilts, metal_ratio, draws, band) -> str:
    rows = tilt_effects.with_tilts(blocks, tilts, games)
    levels = tilt_effects.levels_of(rows)
    lines = [f"{rows['game'].n_unique()} games, {len(rows)} player-blocks", ""]
    found = {name: tilt_effects.resampled(rows, name, draws=draws) for name in OUTCOMES}
    header = [
        "Outcome",
        *(f"β={level} vs {levels[0]}" for level in levels[1:]),
        "Spillover",
    ]
    body = [
        [name, *(_interval(intervals[effect]) for effect in intervals)]
        for name, intervals in found.items()
    ]
    lines += [*table(header, body), ""]
    metal = tilt_effects.built_metal_slope(games, tilts, draws=draws)
    forward = tilt_effects.forward_share(rows, levels[-1])
    mechanics_hold = forward >= tilt_effects.FORWARD_AT_3 and (
        metal_ratio is None or abs(metal_ratio - 1) <= tilt_effects.METAL_RATIO - 1
    )
    lines += [
        f"- Built metal at 20:00, log per unit of mean β: {_interval(metal)}",
        f"- Army metal on the enemy half at β={levels[-1]}, minutes 6-10: {forward:.1%}",
        "- Built metal at 10:00, β=0 arm over BARb's army: "
        + ("not given" if metal_ratio is None else f"×{metal_ratio:.2f}"),
    ]
    effect = found["extractors_change"][f"effect_{levels[-1]}"]
    known = mechanics_hold if metal_ratio is not None else (None if mechanics_hold else False)
    lines.append(f"- Verdict (band ±{band}): {tilt_effects.verdict(effect, metal, known, band)}")
    return "\n".join(lines)


def noise_report(blocks, games, band, levels) -> str:
    blocks = blocks.sort("game", "team", "block").with_columns(
        previous=col("extractors_change").shift(1).over("game", "team").fill_null(0)
    )
    header = [
        "Outcome",
        "Covariates",
        "Raw sd",
        "σ",
        "Same player",
        "SE, placebo",
        "SE, resampled",
        "Design effect",
        "Seen in 100 games",
        f"Games, {band} at 80%",
        f"Games, ±{band} interval",
    ]
    body = []
    variants = [(name, ()) for name in OUTCOMES]
    variants.insert(1, ("extractors_change", ("extractors_lead", "previous")))
    for name, covariates in variants:
        measured = tilt_effects.noise(blocks, games, name, covariates, levels=levels)
        extractors = name.endswith("extractors_change")
        body.append(
            [
                name,
                "+".join(covariates) or "-",
                f"{measured.raw_sigma:.2f}",
                f"{measured.sigma:.2f}",
                f"{measured.player_correlation:.2f}",
                f"{measured.placebo_se:.3f}",
                f"{measured.resampled_se:.3f}",
                f"{measured.design_effect:.2f}",
                f"{tilt_effects.smallest_effect(measured):.2f}",
                f"{tilt_effects.games_needed(measured, band):,.0f}" if extractors else "-",
                f"{tilt_effects.games_needed(measured, band, tilt_effects.Z_95):,.0f}"
                if extractors
                else "-",
            ]
        )
    games_count = blocks["game"].n_unique()
    return "\n".join(
        [f"{games_count} games, {len(blocks)} player-blocks", "", *table(header, body)]
    )


def _interval(interval) -> str:
    return f"{interval.estimate:+.2f} ({interval.low:+.2f} to {interval.high:+.2f})"


if __name__ == "__main__":
    main()
