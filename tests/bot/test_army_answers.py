from reason8.bot import army_answers

LINES = [
    "model army_v1_converged (the army model) from reason8/army.r8army: 416051 weights",
    "frame 3600: threat 4 front begins at frame 3590 at 2350 4120; reaction 4.7 s",
    "frame 3600: threat 5 economy begins at frame 3600 at 100 100; reaction 9 s",
    "frame 3600: threat 4 front: decided send (send 0.3 pull_back 0.1 in_place 0.1 other 0.1"
    " none 0.4) in 0.5 ms",
    "frame 3741: threat 4 front: sends 6 units (1,2,3,4,5,6) to 2400 4100 by move, decided at"
    " frame 3600, 151 frames after the threat began",
    "frame 3750: threat 4 front: decided pull_back (send 0.1 pull_back 0.5 in_place 0.1 other"
    " 0.1 none 0.2) in 0.3 ms",
    "frame 3750: threat 4 front: pulls back 2 units (1,2) to 2000 4000 by move, decided at"
    " frame 3750, 160 frames after the threat began",
    "frame 3755: threat 5 economy: decided none (send 0.1 pull_back 0.1 in_place 0.1 other"
    " 0.1 none 0.6) in 0.2 ms",
    "frame 7200: threat 4 front: hands back 5 units (the threat closed); 1 gone",
    "totals: threats sighted=0 massing=0 economy=1 front=1 away=0 commander=0; decisions"
    " send=1 pull_back=1 in_place=0 other=0 none=1; units taken 6, handed back 5, gone 1,"
    " taken back by BARb 0, held at the end 0; decisions took 0.3 ms on average",
]


def test_summary_counts_threats_answers_and_units():
    teams: dict[int, dict] = {}
    for line in LINES:
        army_answers.count_line(teams, 3, line)
    found = army_answers.summary(teams[3])
    assert found["model"] == "army_v1_converged"
    assert found["threats"] == 2
    assert found["threats_by_kind"]["front"] == 1 and found["threats_by_kind"]["economy"] == 1
    assert found["decided"] == {"send": 1, "pull_back": 1, "in_place": 0, "other": 0, "none": 1}
    assert found["answers_by_kind"] == {"front": {"send": 1, "pull_back": 1, "in_place": 0}}
    assert found["units_sent"] == 6
    assert found["share_with_a_send"] == 0.5
    assert found["first_send_median_s"] == round(151 / 30, 1)
    assert found["pulled_back"] == 1 and found["share_pulled_back"] == 1.0
    assert found["units_handed_back"] == 5
    assert found["never_returned"] == 0
    assert found["decision_ms_mean"] == round((0.5 + 0.3 + 0.2) / 3, 3)
    total = army_answers.total({3: found, 4: found})
    assert total["threats"] == 4 and total["units_sent"] == 12
    assert total["share_with_a_send"] == 0.5


def test_a_unit_kept_at_the_end_is_never_returned():
    teams: dict[int, dict] = {}
    army_answers.count_line(
        teams,
        1,
        "totals: threats sighted=0; decisions send=0; units taken 4, handed back 2, gone 1,"
        " taken back by BARb 0, held at the end 0",
    )
    assert army_answers.summary(teams[1])["never_returned"] == 1
