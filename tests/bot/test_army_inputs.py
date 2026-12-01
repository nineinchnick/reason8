from reason8.bot import army_inputs, engine_log

LINE = (
    "frame 3600: moment: inputs at 2350 4120; moment 0 0.6934 1.099; threats"
    " 0:0:8:0.6934:1.79:1.1:1.79:0:0:0:0:0 400:-120:33:1.099:2:1:0.5:0:0:0:1:3; base -1200 300;"
    " vector 1 4.5 0 1 3 2;"
    " army 101:52:-40:12:100:0:30:-8:2:0 102:52:-41:12:100:-1:0:0:255:-1;"
    " enemies 9:597:5:6:255:2; hurt 101:4:-40:12:3:2 101:4:-40:12:1:6; remembered;"
    " allies 300:10:1:2:100"
)


def test_an_inputs_line_is_read_by_group():
    event = engine_log.army(0, LINE)
    assert event is not None and event.kind == "army_inputs"
    found = army_inputs.inputs_of(event)
    assert found["frame"] == 3600 and len(found["moment"]) == 3
    assert found["centre"] == (2350.0, 4120.0) and found["base"] == (-1200, 300)
    assert [threat["kinds"] for threat in found["threats"]] == [8, 33]
    assert found["threats"][1]["dx"] == 400 and len(found["threats"][1]["numbers"]) == 9
    assert found["has_vector"]
    assert found["army"][101]["order_dx"] == 30 and found["army"][102]["order"] == -1
    assert found["enemies"][9] == {"type": 597, "dx": 5, "dz": 6, "health": 255, "flags": 2}
    # a unit hurt twice: the first event is kept
    assert found["hurt"][101]["age"] == 3
    assert found["remembered"] == {}
    assert found["allies"][300]["health"] == 100


def test_the_table_joins_threats_open_at_a_moment():
    import polars as pl

    threats = pl.DataFrame(
        {
            "kind": ["front", "economy", "sighted"],
            "first": [100, 120, 130],
            "frames": [[100, 200], [120], [130]],
            "xs": [[1000.0, 1100.0], [1500.0], [5000.0]],
            "zs": [[1000.0, 1000.0], [1000.0], [5000.0]],
        }
    )
    found = army_inputs.table_moment_threats(threats, 250)
    # the front and the economy threat lie 400 apart: one; the sighting apart, more recent
    assert [item["kinds"] for item in found] == [8 | 4, 1]
    assert found[0]["x"] == 1100.0 and found[0]["latest"] == 200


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
