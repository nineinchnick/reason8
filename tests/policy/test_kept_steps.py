"""Tests for the late steps the policy's training samples keep (`reason8.policy.samples`)."""

import polars as pl
from polars.testing import assert_frame_equal

from reason8.policy import samples


def steps(split: str) -> pl.DataFrame:
    count = 4000
    return pl.DataFrame(
        {
            "match_id": [1] * count,
            "player_slot": [0] * count,
            "split": [split] * count,
            "step_idx": list(range(count)),
            "frame": [samples.LATE_FRAME - 2000 + index for index in range(count)],
        }
    )


def test_the_training_split_keeps_a_share_of_its_late_steps():
    found = samples.kept_steps(steps("train"), 0.5)
    early = found.filter(pl.col("frame") <= samples.LATE_FRAME)
    late = found.filter(pl.col("frame") > samples.LATE_FRAME)
    assert early.height == 2001  # every step to 20:00
    assert 850 < late.height < 1150  # about half of the 1,999 after it
    # the same each time
    assert_frame_equal(samples.kept_steps(steps("train"), 0.5), found, check_exact=True)
    assert samples.kept_steps(steps("validation"), 0.5).height == 4000
    assert samples.kept_steps(steps("train"), 1.0).height == 4000
