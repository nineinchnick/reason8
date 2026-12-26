from reason8.game.versions import (
    BALANCE_PATCHES,
    UNIT_RENAMES,
    TrainedOn,
    balance_options,
    build_number,
    current_unit_name,
    loaded_factions,
    opening_era,
    unit_name_changes,
)


def test_build_number():
    assert build_number("Beyond All Reason test-32018-ad135b9") == 32018
    assert build_number("Beyond All Reason pr-9493-31506-5476673") is None
    assert build_number("Beyond All Reason test-1") is None
    assert build_number(None) is None


def test_patches_are_in_build_and_date_order():
    builds = [patch.first_build for patch in BALANCE_PATCHES]
    dates = [patch.released for patch in BALANCE_PATCHES]
    assert builds == sorted(set(builds))
    assert dates == sorted(dates)


def test_opening_era():
    assert opening_era(28000) is None
    assert opening_era(29240).name == "July 2025 balance patch"
    assert opening_era(29241).name == "Season 3"
    # the shield rework and the February patch do not start an era
    assert opening_era(30235).name == "Season 3"
    assert opening_era(31075).name == "August balance patch"
    assert opening_era(32018).first_build == 31357


def test_balance_options():
    modoptions = {
        "naval_balance_tweaks": "1",
        "community_balance_patch": "disabled",
        "proposed_unit_reworks": "0",
        "experimentalshields": "unchanged",
        "experimentallegionfaction": "1",
        "tweakunits": "",
        "tweakdefs3": "bG9jYWw=",
        "multiplier_buildpower": "1",
        "multiplier_metalextraction": "2",
        "startmetal": "1000",
    }
    assert balance_options(modoptions) == {
        "experimentallegionfaction": "1",
        "multiplier_metalextraction": "2",
        "naval_balance_tweaks": "1",
        "tweakdefs3": "bG9jYWw=",
    }
    assert balance_options({"community_balance_patch": "enabled"}) == {
        "community_balance_patch": "enabled"
    }


def test_unit_names(monkeypatch):
    monkeypatch.setitem(UNIT_RENAMES, "armsolar_old", "armsolar")
    monkeypatch.setitem(UNIT_RENAMES, "armsolar", "armsun")
    assert current_unit_name("armsolar_old") == "armsun"
    added, removed = unit_name_changes(["", "armsolar", "legmext15"], ["", "armsun", "armnew"])
    assert (added, removed) == (["armnew"], ["legmext15"])


def test_trained_on_round_trip():
    trained = TrainedOn(31400, 31900, frozenset({"armmex", "armlab", "legmex"}))
    assert TrainedOn.from_json(trained.to_json()) == trained


def test_loaded_factions():
    assert loaded_factions(["", "armcom", "corcom", "armmex", "legnanotcbase"]) == {"arm", "cor"}
    assert loaded_factions(["armcom", "corcom", "legcom"]) == {"arm", "cor", "leg"}
    assert loaded_factions([]) == set()
