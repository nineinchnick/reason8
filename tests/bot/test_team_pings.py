from reason8.bot import team_pings
from tests.bot.test_check import write_log

TALLY = (
    "enemy seen 2310 at most (own army 800 then), now 0 against 650; lost 1540 (2 structures),"
    " enemy lost 3900"
)
LINES = [
    "on: the markers are the AI's host's, a spectator, and only spectators see them",
    f"frame 8100: fight 110 of threat 11 front over after 20 s: {TALLY}",
    'frame 9100: need_help "Bot: Need help" at 2350 4120 for fight 120 of threat 12 front,'
    f" 12 s after it began: {TALLY}",
    f"frame 10500: fight 120 of threat 12 front over after 41 s: {TALLY}; big",
    'frame 10500: held "Bot: Held here" at 2350 4120 for fight 120 of threat 12 front,'
    f" 71 s after it began: {TALLY}",
    "frame 9400: held back lost (same_fight) at 2400 4100 for fight 130 of threat 13"
    f" economy, 50 s after it began: {TALLY}",
    "frame 9600: held back need_help for fight 140 of threat 14 away (bot_gap)",
    'frame 11000: lost "Bot: Lost here" at 100 200 for fight 150 of threat 15 economy,'
    f" 30 s after it began: {TALLY}",
    "totals: pings need_help=1 held=1 lost=1; held back need_help=1 held=0 lost=1; fights over"
    " 31, big 4",
]


def test_summary_counts_pings_and_what_was_held_back():
    teams: dict[int, dict] = {}
    for line in LINES:
        team_pings.count_line(teams, 2, line)
    found = team_pings.summary(teams[2], game_minutes=20.5)
    assert found["on"] is True
    assert found["pings"] == 3
    assert found["pings_by_kind"] == {"need_help": 1, "held": 1, "lost": 1}
    assert found["pings_per_minute"] == round(3 / 20.5, 3)
    # minute 5 (frames 9000 to 10799) had two
    assert found["busiest_minute"] == (5, 2)
    assert found["held_back_by_kind"] == {"need_help": 1, "held": 0, "lost": 1}
    assert found["held_back_by_limit"] == {"bot_gap": 1, "same_fight": 1}
    assert found["fights_over"] == 2 and found["big_fights"] == 1
    assert found["totals"]["fights"] == 31
    assert team_pings.problems(2, found) == []
    total = team_pings.total({2: found, 3: found})
    assert total["pings"] == 6 and total["teams_on"] == 2
    assert total["held_back_by_kind"]["lost"] == 2


def test_pings_while_off_are_an_error():
    teams: dict[int, dict] = {}
    team_pings.count_line(teams, 1, "off (the AI option team_pings)")
    team_pings.count_line(teams, 1, LINES[2])
    found = team_pings.summary(teams[1])
    assert found["on"] is False
    assert team_pings.problems(1, found) == ["pings of team 1: 1 pings while off"]


def test_check_infolog_counts_pings(tmp_path):
    from reason8.bot import check

    log = write_log(
        tmp_path,
        [
            "Skirmish AI <Reason8-0.1>: Load script: /engine/Reason8/0.1/script/hard/main.as",
            *(f"Skirmish AI <Reason8-0.1>: Reason8 pings: team 0: {line}" for line in LINES),
        ],
    )
    result = check.check_infolog(log, "Reason8")
    assert result["pings_by_team"][0]["pings"] == 3
    assert result["pings"]["pings_by_kind"]["held"] == 1
    assert result["errors"] == []


def test_general_ping_eval_advances_last_frame_for_rate_denominator():
    from reason8.bot import events

    teams: dict[int, dict] = {}
    team_pings.count_event(teams, events.make("pings_state", 0, 0, 0, on=True, text="on"))
    team_pings.count_event(
        teams,
        events.make("ping", 1800, 0, 0, ping="need_help", label="Bot: Need help", x=100, z=200),
    )
    team_pings.count_event(
        teams,
        events.make(
            "general_ping_eval",
            36000,
            0,
            0,
            moment=35999,
            probs=[0.1, 0.1, 0.1],
            cells=[0, 0, 0],
            ping="",
            cell=-1,
            p=0.0,
            limit="below_threshold",
            label="",
            x=0,
            z=0,
        ),
    )
    found = team_pings.summary(teams[0])
    assert found["pings"] == 1
    assert found["pings_per_minute"] == 0.05

    quiet: dict[int, dict] = {}
    team_pings.count_event(quiet, events.make("pings_state", 0, 1, 0, on=True, text="on"))
    team_pings.count_event(
        quiet,
        events.make("general_ping_eval", 18000, 1, 0, moment=17999, limit="below_threshold"),
    )
    assert team_pings.summary(quiet[1])["pings_per_minute"] == 0.0
