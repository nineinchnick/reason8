"""What the scoring of the bot's own games needs besides a test's deaths
(`reason8.army.own_games.outcomes.Game`), for tests whose deaths all have a named
destroyer, so that the chain step keeps them as they are."""

import polars as pl

from reason8.army.own_games import chains, outcomes

NO_WEAPONS = chains.Weapons(
    owners=pl.DataFrame(schema=chains.OWNER_SCHEMA),
    bombs=pl.DataFrame(schema={"unit_def": pl.String}),
)


def named_deaths(deaths: pl.DataFrame, sides: dict[int, int]) -> dict[str, pl.DataFrame]:
    """The `outcomes.Game` fields of the deaths: `deaths` (`outcomes.DEATH_SCHEMA`) as
    `Deaths.of`'s, each destroyed by a named unit of a team of its killer's side (`sides`,
    team to side), and no other destroyed unit."""
    team_of = {side: min(team for team in sides if sides[team] == side) for side in sides.values()}
    destroyed = deaths.with_row_index("event_order").select(
        "event_order",
        "frame",
        "unit_id",
        "unit_def",
        "team",
        pl.col("attacker").fill_null(-1),
        pl.col("killer_ally").replace_strict(team_of, return_dtype=pl.Int32).alias("by_team"),
        pl.lit(0).alias("weapon_def"),
        pl.lit(True).alias("built"),
        pl.lit(False).alias("reclaimed"),
        "x",
        "z",
    )
    return {
        "deaths_of": deaths,
        "destroyed": destroyed.cast(outcomes.DESTROYED_SCHEMA),
        "built_by": pl.DataFrame(schema=outcomes.BUILT_BY_SCHEMA),
        "death_costs": pl.DataFrame(
            schema={
                "frame": pl.Int64,
                "unit_id": pl.Int64,
                "unit_def": pl.String,
                "finished": pl.Boolean,
                "static": pl.Boolean,
                "extractor": pl.Boolean,
                "metal": pl.Float64,
                "value": pl.Float64,
            }
        ),
    }
