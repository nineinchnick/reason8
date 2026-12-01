from reason8.bot import army_answers

LINES = [
    "model army_v2 (the army model) from reason8/army.r8army: 416051 weights",
    "frame 3600: threat 4 front begins at frame 3590 at 2350 4120; reaction 4.7 s",
    "frame 3600: threat 5 economy begins at frame 3600 at 100 100; reaction 9 s",
    "frame 3600: threat 6 sighted begins at frame 3600 at 2400 4150; reaction 3 s",
    "frame 3600: moment of 3 threats (6/0,4/0,5): gesture 0 decided send (send 0.3 pull_back"
    " 0.1 in_place 0.1 other 0.1 none 0.4) for threat 6 in 0.5 ms",
    "frame 3600: threat 6 sighted (with 4): sends 6 units (1,2,3,4,5,6) to 2400 4100 by move,"
    " decided at frame 3600, 0 frames after the threat began",
    "frame 3600: moment of 3 threats (6/0,4/0,5): gesture 1 decided none (send 0.1 pull_back"
    " 0.1 in_place 0.1 other 0.1 none 0.6) in 0.3 ms",
    "frame 3750: moment of 3 threats (6/0,4/0,5): gesture 0 decided pull_back (send 0.1"
    " pull_back 0.5 in_place 0.1 other 0.1 none 0.2) for threat 6 in 0.2 ms",
    "frame 3750: threat 6 sighted (with 4): pulls back 2 units (1,2) to 2000 4000 by move,"
    " decided at frame 3750, 150 frames after the threat began",
    "frame 3750: moment of 3 threats (6/0,4/0,5): gesture 1 decided none (send 0.1 pull_back"
    " 0.1 in_place 0.1 other 0.1 none 0.6) in 0.2 ms",
    "frame 7200: threat 6 sighted: hands over 4 units to threat 4 (the threat closed, joined"
    " with that one)",
    "frame 7300: threat 4 front: hands back 5 units (the threat closed); 1 gone",
    "totals: threats sighted=1 massing=0 economy=1 front=1 away=0 commander=0; moments 2 (1"
    " sooner for an event; 3 answering groups' events);"
    " gestures send=1 pull_back=1 in_place=0 other=0 none=2; units from another answer 1,"
    " handed over 4; units taken 6, handed back 5, gone 1, taken back by BARb 0, held at the"
    " end 0; decisions took 0.3 ms on average",
]


def test_summary_counts_threats_answers_and_units():
    teams: dict[int, dict] = {}
    for line in LINES:
        army_answers.count_line(teams, 3, line)
    found = army_answers.summary(teams[3])
    assert found["model"] == "army_v2"
    assert found["threats"] == 3
    assert found["threats_by_kind"]["front"] == 1 and found["threats_by_kind"]["economy"] == 1
    assert found["decided"] == {"send": 1, "pull_back": 1, "in_place": 0, "other": 0, "none": 2}
    assert found["moments"] == 2 and found["gestures"] == 2
    assert found["answers_by_kind"] == {"sighted": {"send": 1, "pull_back": 1, "in_place": 0}}
    assert found["units_sent"] == 6
    # the send answered threat 6 and threat 4 joined with it
    assert found["threats_with_a_send"] == 2 and found["share_with_a_send"] == round(2 / 3, 3)
    assert found["first_send_median_s"] == round((0 + 10) / 2 / 30, 1)
    assert found["pulled_back"] == 2 and found["share_pulled_back"] == 1.0
    assert found["units_handed_back"] == 5 and found["units_handed_over"] == 4
    assert found["units_from_another_answer"] == 1
    assert found["moments_sooner_for_an_event"] == 1 and found["answering_group_events"] == 3
    assert found["never_returned"] == 0
    assert found["decision_ms_mean"] == round((0.5 + 0.3 + 0.2 + 0.2) / 4, 3)
    total = army_answers.total({3: found, 4: found})
    assert total["threats"] == 6 and total["units_sent"] == 12 and total["moments"] == 4
    assert total["share_with_a_send"] == round(4 / 6, 3)


def test_a_unit_kept_at_the_end_is_never_returned():
    teams: dict[int, dict] = {}
    army_answers.count_line(
        teams,
        1,
        "totals: threats sighted=0; decisions send=0; units taken 4, handed back 2, gone 1,"
        " taken back by BARb 0, held at the end 0",
    )
    assert army_answers.summary(teams[1])["never_returned"] == 1
