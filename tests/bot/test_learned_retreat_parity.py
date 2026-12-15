import polars as pl
import pytest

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
