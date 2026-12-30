import gzip
import math
from dataclasses import replace

import polars as pl
import pytest

from reason8.army.retreat_trees import OBJECTIVE, TREES_FORMAT
from reason8.bot import events
from tools import learned_retreat_parity as parity


def test_unmatched_rows_explain_why_parity_is_unavailable():
    row = pl.DataFrame(
        {"game": [0], "unit_id": [1], "frame": [15], **{key: [1.0] for key in parity.INPUTS}}
    )
    with pytest.raises(SystemExit, match="No whole-second"):
        parity.compare(row, row, {})


#: Every unit dies with the chance 0.5.
EVEN = {
    "format": TREES_FORMAT,
    "objective": OBJECTIVE,
    "inputs": list(parity.INPUTS),
    "base_margin": 0.0,
    "trees": [
        {
            "feature": [-1],
            "threshold": [0.0],
            "left": [-1],
            "right": [-1],
            "default_left": [False],
            "leaf": [0.0],
        }
    ],
}


def test_nan_risk_is_not_hidden_by_parity_summary():
    base = {"game": [0], "unit_id": [1], "frame": [30], **{key: [1.0] for key in parity.INPUTS}}
    logged = pl.DataFrame({**base, "risk": [float("nan")]})
    queried = pl.DataFrame(base)
    report = parity.compare(logged, queried, EVEN)
    assert math.isinf(report["evaluator"]["whole_seconds"]["worst_risk_difference"])
    assert math.isinf(report["risk_from_queried_inputs"]["worst_difference"])
    assert report["risk_from_queried_inputs"]["nan_risks"] == 1


def test_half_seconds_are_evaluated_apart_and_the_played_cut_is_the_default():
    rows = {
        "game": [0, 0, 0],
        "unit_id": [1, 1, 1],
        "frame": [30, 45, 60],
        **{key: [1.0] * 3 for key in parity.INPUTS},
    }
    queried = pl.DataFrame(rows).filter(pl.col("frame") % 30 == 0)
    report = parity.compare(pl.DataFrame({**rows, "risk": [0.5, 0.7, 0.5]}), queried, EVEN)
    whole, half = report["evaluator"]["whole_seconds"], report["evaluator"]["half_seconds"]
    assert (whole["rows"], whole["worst_risk_difference"], whole["at_or_above_the_cut"]) == (
        2,
        0,
        2,
    )
    assert half["rows"] == 1
    assert half["worst_risk_difference"] == pytest.approx(0.2)
    assert (report["matched"], report["library_only"]) == (2, 0)
    assert report["risk_from_queried_inputs"]["cut_disagreements_at_0.50"] == 0
    strict = parity.compare(pl.DataFrame({**rows, "risk": [0.9, 0.5, 0.5]}), queried, EVEN, cut=0.8)
    assert strict["risk_from_queried_inputs"]["cut_disagreements_at_0.80"] == 1


def write_extract(folder, *teams: tuple[int, int]) -> list:
    """An extract of the Reason8 `teams`, each a game and its number, and where the library
    of each game wrote."""
    games = sorted({game for game, _ in teams})
    pl.DataFrame(
        {"game": games, "prefix": [str(folder / str(game) / "state.") for game in games]}
    ).write_parquet(folder / "games.parquet")
    pl.DataFrame(
        {
            "game": [game for game, _ in teams],
            "role": ["Reason8"] * len(teams),
            "team": [team for _, team in teams],
        }
    ).write_parquet(folder / "teams.parquet")
    directories = [folder / str(game) / "run" / events.DIRECTORY for game in games]
    for directory in directories:
        directory.mkdir(parents=True)
    return [directory / "2026-12-01_12-00-00_42_Reason8.jsonl" for directory in directories]


@pytest.fixture
def extract(tmp_path):
    """An extract of one game with the Reason8 team 1, and where its library wrote."""
    (path,) = write_extract(tmp_path, (0, 1))
    return tmp_path, path


def logged(*, team: int = 1, cut: float = parity.PLAYED_CUT, rated: int = 1, **row) -> list:
    """What a team's general logs of the cut it plays and of the units it rated: one, with
    the fields of `row`, or none."""
    inputs = [None, *[1.0] * (len(parity.INPUTS) - 1)]
    unit = {"moment": 45, "unit": 7, "risk": 0.1, "inputs": inputs} | row
    models = {"retreat_cut": cut, "retreat_cut_source": "option", "log_inputs": True}
    return [
        events.make("file", short_name="Reason8"),
        events.make("general_models", -1, team, **models),
        *[events.make("general_retreat_inputs", 46, team, **unit)] * rated,
        events.make("general_retreats", 9000, team, started=0, rated=rated, cut=cut),
    ]


def test_the_rows_of_an_archived_game_are_read(extract):
    folder, plain = extract
    events.write_file(plain, [*logged(), *logged(team=2)])
    plain.with_name(plain.name + ".gz").write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    found = parity.library_rows(folder)
    assert found.select("game", "frame", "unit_id", "risk").rows() == [(0, 45, 7, 0.1)]
    assert found["health_pct"].is_nan().all()


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('{"v":1,"fra', "1 lines are damaged"),
        ('{"v":99,"frame":1,"team":1,"ai":0,"kind":"state"}', "1 lines are of a newer schema"),
        ('{"v":1,"frame":1,"team":1,"ai":0,"kind":"new"}', "does not know the kinds {'new': 1}"),
        ('{"v":1,"frame":1,"team":1,"ai":0,"kind":"capped"}', "reached its size cap"),
    ],
)
def test_a_log_that_was_not_read_whole_is_refused(extract, line, problem):
    folder, path = extract
    events.write_file(path, logged())
    with path.open("a") as file:
        file.write(line + "\n")
    with pytest.raises(SystemExit) as refused:
        parity.library_rows(folder)
    assert problem in str(refused.value)
    assert path.name in str(refused.value)


def test_a_log_that_does_not_say_whose_it_is_is_refused(extract):
    folder, path = extract
    path.write_text("")
    with pytest.raises(SystemExit, match="1 files do not name the AI that wrote them"):
        parity.library_rows(folder)


def test_the_cut_has_to_be_the_one_played(extract):
    folder, path = extract
    events.write_file(path, [*logged(cut=0.8), *logged(team=2, cut=0.3)])
    assert len(parity.library_rows(folder, cut=0.8)) == 1
    with pytest.raises(SystemExit, match="team 1 played the retreat cut 0.8, not 0.5"):
        parity.library_rows(folder)


@pytest.mark.parametrize("evidence", ["no file", "only its teammate's records"])
def test_a_game_or_a_team_without_its_log_is_refused(tmp_path, evidence):
    first, second = write_extract(tmp_path, (0, 1), (1, 1), (1, 2))
    events.write_file(first, logged())
    if evidence != "no file":
        events.write_file(second, logged())
    missing = 1 if evidence == "no file" else 2
    with pytest.raises(SystemExit, match=f"1/run: team {missing} has no event file"):
        parity.library_rows(tmp_path)
    events.write_file(second, [*logged(), *logged(team=2)])
    assert len(parity.library_rows(tmp_path)) == 3


def test_a_team_that_rated_no_unit_says_so(tmp_path):
    first, second = write_extract(tmp_path, (0, 1), (1, 1))
    events.write_file(first, logged())
    events.write_file(second, logged(rated=0))
    assert len(parity.library_rows(tmp_path)) == 1
    events.write_file(second, logged(rated=0)[:-1])
    with pytest.raises(
        SystemExit, match="1/run: team 1 cannot be used: 0 general_retreats records"
    ):
        parity.library_rows(tmp_path)


def test_an_extract_whose_teams_rated_no_unit_has_nothing_to_compare(extract):
    folder, path = extract
    events.write_file(path, logged(rated=0))
    with pytest.raises(SystemExit, match="No general_retreat_inputs"):
        parity.library_rows(folder)


def test_units_rated_and_not_logged_are_refused(extract):
    folder, path = extract
    file, models, _, totals = logged()
    events.write_file(path, [file, replace(models, log_inputs=False), totals])
    with pytest.raises(SystemExit, match="logged 0 of the 1 units it rated"):
        parity.library_rows(folder)


@pytest.mark.parametrize(
    "row",
    [
        {"risk": True},
        {"risk": None},
        {"unit": True},
        {"moment": 45.0},
        {"inputs": [True] * len(parity.INPUTS)},
        {"inputs": [1.0]},
    ],
)
def test_a_row_bot_check_would_not_take_is_refused(extract, row):
    folder, path = extract
    events.write_file(path, logged(**row))
    with pytest.raises(SystemExit, match="team 1 cannot be used: 1 rated units cannot be read"):
        parity.library_rows(folder)


@pytest.mark.parametrize("cut", ["0", "-0.5", "1.5", "nan", "inf", "half"])
def test_a_cut_the_library_would_refuse_is_no_argument(cut, capsys):
    with pytest.raises(SystemExit):
        parity.main(["extract", "--trees", "trees.json", f"--cut={cut}"])
    assert "--cut" in capsys.readouterr().err


def test_worker_parity_checks_the_manifest_instead_of_the_default_army_cut(tmp_path):
    from tests.bot.test_general_retreat import TEAM, changed, shadow, worker_bundle

    (path,) = write_extract(tmp_path, (0, TEAM))
    folder = worker_bundle(tmp_path)
    lines = [
        events.make("file", short_name="Reason8"),
        *shadow(folder, asked="", retreat_cut=0.8, retreat_cut_source="manifest"),
    ]
    events.write_file(path, lines)
    assert parity.library_rows(tmp_path, workers=folder)["unit_id"].to_list() == [7, 8]

    with pytest.raises(SystemExit, match="manifest's 0.7"):
        parity.library_rows(tmp_path, workers=replace(folder, cut=0.7))
    events.write_file(path, changed(lines, "general_models", manifest_sha256="wrong"))
    with pytest.raises(SystemExit, match="manifest differs"):
        parity.library_rows(tmp_path, workers=folder)


def test_worker_parity_reports_each_cadence_missing_lives_and_cut_flips(tmp_path):
    from tests.bot.test_general_retreat import TEAM, shadow, worker_bundle

    (path,) = write_extract(tmp_path, (0, TEAM))
    folder = worker_bundle(tmp_path)
    lines = [events.make("file", short_name="Reason8"), *shadow(folder)]
    events.write_file(path, lines)
    logged_rows = parity.library_rows(tmp_path, workers=folder)
    whole = logged_rows.filter(pl.col("frame") == 60)
    queried = pl.concat([whole, whole.with_columns(from_frame=pl.lit(20, pl.Int64))])
    report = parity.compare_workers(logged_rows, queried, folder)
    assert report["commander"]["half_second_only_starts"] == [[0, 7, 10, 45]]
    assert report["commander"]["evaluator"]["whole_seconds"]["cut_disagreements"] == []
    assert report["commander"]["evaluator"]["half_seconds"]["worst_risk_difference"] < 1e-6
    ground = report["ground"]
    assert (ground["matched"], ground["queried_only"], ground["library_only"]) == (1, 1, 0)
    assert ground["evaluator"]["whole_seconds"]["worst_risk_difference"] < 1e-6
    assert ground["inputs"]["health_pct_5s_before"]["differ"] == 0
    wrong = whole.with_columns(risk=0.5, would_retreat=True)
    flipped = parity.compare_workers(wrong, queried, folder)["ground"]
    for result in (flipped["evaluator"]["whole_seconds"], flipped["risk_from_queried_inputs"]):
        assert [x["unit_id"] for x in result["cut_disagreements"]] == [8]
    events.write_file(path, lines[:-2] + lines[-1:])
    with pytest.raises(SystemExit, match="2 inputs, 1 scores"):
        parity.library_rows(tmp_path, workers=folder)


def test_worker_parity_separates_live_games_from_shadow_games(tmp_path):
    from tests.bot.test_general_retreat import TEAM, changed, shadow, worker_bundle

    paths = write_extract(tmp_path, (0, TEAM), (1, TEAM))
    folder = worker_bundle(tmp_path)
    old = [events.make("file", short_name="Reason8"), *shadow(folder)]
    live = changed(old, "worker_retreat_mode", mode="live")
    for path in paths:
        events.write_file(path, live)
    assert parity.library_rows(tmp_path, workers=folder)["mode"].unique().to_list() == ["live"]
    events.write_file(paths[1], old)
    with pytest.raises(SystemExit, match="mixed live and shadow"):
        parity.library_rows(tmp_path, workers=folder)
