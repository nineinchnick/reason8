import polars as pl
import pytest

from reason8.army.retreat_trees import OBJECTIVE, TREES_FORMAT
from tools import learned_retreat_parity as parity


def test_empty_logs_and_unmatched_rows_explain_why_parity_is_unavailable(tmp_path):
    pl.DataFrame({"game": [0], "prefix": [str(tmp_path / "state.")]}).write_parquet(
        tmp_path / "games.parquet"
    )
    pl.DataFrame({"game": [0], "role": ["Reason8"], "team": [1]}).write_parquet(
        tmp_path / "teams.parquet"
    )
    with pytest.raises(SystemExit, match="No general_retreat_inputs"):
        parity.library_rows(tmp_path)
    row = pl.DataFrame(
        {"game": [0], "unit_id": [1], "frame": [15], **{key: [1.0] for key in parity.INPUTS}}
    )
    with pytest.raises(SystemExit, match="No whole-second"):
        parity.compare(row, row, {})


def test_nan_risk_is_not_hidden_by_parity_summary():
    import math

    document = {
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
    base = {"game": [0], "unit_id": [1], "frame": [30], **{key: [1.0] for key in parity.INPUTS}}
    logged = pl.DataFrame({**base, "risk": [float("nan")]})
    queried = pl.DataFrame(base)
    report = parity.compare(logged, queried, document)
    assert math.isinf(report["evaluator_worst_risk_difference"])
    assert math.isinf(report["risk_from_queried_inputs"]["worst_difference"])
    assert report["risk_from_queried_inputs"]["nan_risks"] == 1
