import polars as pl

from reason8.army import reactions


def _threats(kind: str, skill: float, times: list[float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {"kind": [kind] * len(times), "skill": [skill] * len(times), "answer_s": times},
        schema={"kind": pl.String, "skill": pl.Float64, "answer_s": pl.Float64},
    )


def test_bands_with_enough_answers_keep_their_own_times(monkeypatch):
    monkeypatch.setattr(reactions, "MIN_THREATS", 3)
    threats = pl.concat(
        [
            _threats("front", 35.0, [1.0, 2.0, 3.0, None]),
            _threats("front", 5.0, [10.0, 20.0, 30.0, 40.0]),
            _threats("front", 15.0, [100.0]),
        ]
    )
    table = reactions.reaction_table(threats)["front"]
    assert table["30-40"]["answered"] == 0.75
    assert table["30-40"]["quantiles"][reactions.QUANTILES // 2] == 2.0
    assert not table["30-40"]["every_band"]
    assert table["below 10"]["quantiles"][0] > 10.0
    # too few answers of its own: every band's times
    assert table["10-20"]["every_band"]
    assert table["10-20"]["quantiles"][-1] > 40.0
    assert table["40 and up"]["threats"] == 0
    assert len(table["30-40"]["quantiles"]) == reactions.QUANTILES


def test_band_names():
    assert [reactions.band_name(low, high) for low, high in reactions.BANDS] == [
        "below 10",
        "10-20",
        "20-30",
        "30-40",
        "40 and up",
    ]
