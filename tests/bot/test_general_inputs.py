import base64

import numpy as np
import polars as pl

from reason8.army import general
from reason8.bot import events, general_inputs


def decision(moment: int, tick: bool, kinds: list[str]) -> events.Event:
    return events.make(
        "general_decision", frame=moment + 1, team=3, moment=moment, tick=tick, kinds=kinds
    )


def logged_grid(moment: int, values: np.ndarray) -> events.Event:
    grid = base64.b64encode(values.astype("<f2").tobytes()).decode()
    return events.make("general_inputs", frame=moment + 1, team=3, moment=moment, grid=grid)


def test_a_logged_grid_decodes_to_its_half_precision_values():
    values = np.linspace(-2, 2, len(general.CHANNELS) * general.CELLS).astype(np.float32)
    decoded = general_inputs.decode(logged_grid(900, values).grid)
    assert np.allclose(decoded, values, atol=2e-3)


def test_moments_are_matched_by_tick_and_by_stretch():
    queried = pl.DataFrame(
        {
            "team": [3, 3, 3, 3],
            "frame": [900, 1003, 1310, 1800],
            "tick": [True, False, False, True],
            "kinds": [[], ["threat"], ["sighting"], []],
        }
    )
    library = [
        decision(900, True, []),
        decision(1010, False, ["threat"]),
        decision(1600, False, ["ping"]),
        decision(1800, True, []),
    ]
    found = general_inputs.compare_moments(library, queried, 3)
    assert found["ticks"] == {"library": 2, "queries": 2, "both": 2}
    assert found["events"]["library"] == 2
    assert found["events"]["queries"] == 2
    assert found["events"]["same_stretch"] == 1
    assert found["events"]["same_frame"] == 0
    assert found["events"]["same_kinds"] == 1
    assert found["events"]["first_missed"] == [(1310, ["sighting"])]
    assert found["events"]["first_extra"] == [(1600, ["ping"])]


def test_inputs_differ_only_beyond_half_precision():
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.full(size, 0.5, np.float32)
    mine = theirs.copy()
    channel = general.CHANNELS.index("event_sighting")
    mine[channel * general.CELLS + 7] = 0.0
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    found = general_inputs.compare_inputs([logged_grid(900, mine)], theirs[None], frames, 3)
    assert found["compared"] == 1
    assert list(found["channels_differ"]) == ["event_sighting"]
    sighting = found["channels_differ"]["event_sighting"]
    assert sighting["moments"] == 1
    assert sighting["first"]["cells"] == [[7, 0.0, 0.5]]
    assert sighting["difference_share"] == round(0.5 / (0.5 * general.CELLS), 4)
