from reason8.bot import army_inputs

LINE = (
    "frame 3600: threat 4 front: inputs at 2350 4120; threat 0.6934 0 0 0 0.6934 0 0 1.79 1.1"
    " 1.79 0 0 0 0 0; base -1200 300; vector 1 4.5 0 1 3 2;"
    " army 101:52:-40:12:100:0:30:-8:2:0 102:52:-41:12:100:-1:0:0:255:-1;"
    " enemies 9:597:5:6:255:2; hurt 101:4:-40:12:3:2 101:4:-40:12:1:6; remembered;"
    " allies 300:10:1:2:100"
)


def test_an_inputs_line_is_read_by_group():
    match = army_inputs.INPUTS.match(LINE)
    assert match is not None
    found = army_inputs.parse_inputs(match)
    assert found["frame"] == 3600 and found["kind"] == "front" and found["threat"] == 4
    assert found["centre"] == (2350.0, 4120.0) and found["base"] == (-1200, 300)
    assert len(found["features"]) == 15 and found["has_vector"]
    assert found["army"][101]["order_dx"] == 30 and found["army"][102]["order"] == -1
    assert found["enemies"][9] == {"type": 597, "dx": 5, "dz": 6, "health": 255, "flags": 2}
    # a unit hurt twice: the first event is kept
    assert found["hurt"][101]["age"] == 3
    assert found["remembered"] == {}
    assert found["allies"][300]["health"] == 100


def test_threats_match_by_kind_within_a_few_seconds():
    import polars as pl

    table = pl.DataFrame({"kind": ["front", "front", "economy"], "first": [100, 5000, 300]})
    lines = [
        "frame 110: threat 0 front begins at frame 100 at 1 2; reaction 0 s",
        "frame 2000: threat 1 front begins at frame 2000 at 1 2; reaction 0 s",
        "frame 300: threat 2 sighted begins at frame 300 at 1 2; reaction 0 s",
    ]
    found = army_inputs.compare_threats(lines, table)
    assert found["front"] == {
        "library": 2,
        "table": 2,
        "library_in_table": 1,
        "table_in_library": 1,
    }
    assert found["economy"]["table_in_library"] == 0 and found["sighted"]["library"] == 1
