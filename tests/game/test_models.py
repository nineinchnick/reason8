import struct

import numpy as np
import pytest

from reason8.army import general_data
from reason8.game import models, unitdefs


def s3o(radius, middle, side=0.0, forward=0.0):
    header = struct.pack("<12si5f", models.S3O_MAGIC, 0, radius, 40.0, side, middle, forward)
    return header + b"\0" * 8


def test_a_model_gives_its_radius_and_the_height_of_its_middle():
    assert models.read_s3o_shape(s3o(24.0, 13.0)) == (24.0, 13.0)


def test_a_model_gives_its_middle_from_its_base():
    assert models.read_s3o_middle(s3o(24.0, 13.0, side=3.25, forward=-2.0)) == (3.25, 13.0, -2.0)


def test_only_units_with_an_s3o_model_have_a_middle(monkeypatch):
    files = {"Units/LAB.S3O": s3o(24.0, 13.0, side=3.25), "units/raptor.dae": b"<?xml version"}
    monkeypatch.setattr(models, "find_game_package", lambda *_: None)
    monkeypatch.setattr(models, "read_package", lambda *_: files)
    units = [
        unitdefs.UnitDef("lab", {"objectname": "Units/LAB.s3o"}),
        unitdefs.UnitDef("raptor", {"objectname": "Units/raptor.dae"}),
        unitdefs.UnitDef("missing", {"objectname": "Units/missing.s3o"}),
    ]
    assert models.unit_middles(None, "game", units) == {"lab": (3.25, 13.0, 0.0)}


def test_unit_models_rejects_case_folding_collisions(monkeypatch):
    files = {"Units/lab.s3o": s3o(24.0, 13.0), "units/LAB.s3o": s3o(10.0, 5.0)}
    monkeypatch.setattr(models, "find_game_package", lambda *_: None)
    monkeypatch.setattr(models, "read_package", lambda *_: files)
    with pytest.raises(ValueError, match=r"Units/lab\.s3o.*units/LAB\.s3o"):
        models.unit_middles(
            None, "game", [unitdefs.UnitDef("lab", {"objectname": "units/lab.s3o"})]
        )


def test_a_file_that_is_no_s3o_model_is_refused():
    with pytest.raises(ValueError, match="not an s3o model"):
        models.read_s3o_shape(b"\0" * 64)


@pytest.mark.parametrize(
    ("ground", "under"),
    [(-36.0, False), (-37.0, False), (-38.0, True), (-80.0, True)],
)
def test_a_structure_on_the_ground_is_under_water_when_its_top_is(ground, under):
    # an extractor: middle 13 above its base, radius 24, so under water below -37; at
    # -37 its top touches the surface
    assert models.under_water(models.Shape(24.0, 13.0, None), ground) is under


def test_a_floating_structure_stays_at_its_waterline_over_deep_water():
    tidal = models.Shape(28.0, -7.0, 2.5)
    assert not models.under_water(tidal, -200.0)


def test_the_ground_height_lies_between_the_nearest_heights():
    heights = np.array([[0.0, 8.0], [16.0, 24.0]])
    found = general_data._ground_height(heights, np.array([0, 4, 8]), np.array([0, 4, 8]))
    np.testing.assert_allclose(found, [0.0, 12.0, 24.0])


def test_the_ground_height_lies_on_the_triangle_holding_the_place():
    # one corner raised: the square's diagonal through the other two stays at 0
    heights = np.array([[0.0, 0.0], [0.0, 8.0]])
    found = general_data._ground_height(heights, np.array([4, 6, 2]), np.array([4, 6, 2]))
    np.testing.assert_allclose(found, [0.0, 4.0, 0.0])
