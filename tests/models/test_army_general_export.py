import json

from reason8.army import general
from tools import export_army_general as export
from tools.army_general_data import MOMENT_KINDS, SETTINGS


def test_vectors_hold_for_their_files():
    assert export.check(export.SYNTHETIC)["general"] <= export.TOLERANCE


def test_manifest_names_the_channels_and_settings_the_training_used():
    manifest = json.loads((export.SYNTHETIC / "manifest.json").read_text())
    channels = manifest["channels"]
    assert (*channels["cells"], *channels["static"], *channels["global"]) == general.CHANNELS
    assert tuple(manifest["classes"]) == general.CLASSES
    assert manifest["settings"] == SETTINGS
    assert tuple(manifest["moment_kinds"]) == MOMENT_KINDS
    assert manifest["tilt_scale"] == export.TILT_SCALE
    assert manifest["played_horizon"] == general.HORIZONS[export.PLAYED_HORIZON]
