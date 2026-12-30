import httpx
import pytest

from reason8.game.maps import (
    COMMIT,
    MAP_LIST_URL,
    bounding_box,
    decode_option,
    encode_option,
    fetch_map_list,
    load_map_list,
    map_list_path,
    parse_box_sets,
    parse_boxes,
    parse_map_list,
    parse_start_positions,
)
from tests import synthetic


def test_parse_start_positions_reads_layouts_and_roles():
    positions = parse_start_positions(synthetic.START_POSITIONS)
    assert [(layout.team_count, layout.players_per_team) for layout in positions.layouts] == [
        (2, 2),
        (2, 1),
    ]
    layout = positions.layout_for(2, 2)
    assert [[point.id for point in side] for side in layout.sides] == [["P1", "P2"], ["P3", "P4"]]
    first = layout.sides[0][0]
    # the list's y is the engine's z
    assert (first.x, first.z, first.role) == (3000, 7000, "front")
    assert positions.layout_for(2, 8) is None
    assert positions.layout_for(4, 2) is None
    assert parse_start_positions(None) is None
    assert parse_start_positions({"positions": {}, "team": []}) is None


def test_parse_boxes_and_sets():
    sets = parse_box_sets(synthetic.BOX_SETS)
    assert list(sets) == [2]
    assert sets[2][0] == ((0, 100, None), (100, 200, None))
    assert bounding_box(sets[2][0]) == (0, 0.5, 0.5, 1)
    # the map list keys arrangements by an id: the number of boxes is the number of teams
    assert parse_box_sets({"someId": synthetic.BOX_SETS["2"]}, opaque_keys=True) == sets
    curved = {"startboxes": [{"poly": [{"x": 0, "y": 0}, {"x": 50, "y": 20, "strength": 0.5}]}]}
    assert parse_boxes(curved) == (((0, 0, None), (50, 20, 0.5)),)
    assert parse_boxes(None) is None and parse_boxes({}) is None
    assert parse_box_sets(None) == {}
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_box_sets("")


def test_options_round_trip_and_reject_other_text():
    import base64
    import zlib

    encoded = encode_option(synthetic.START_POSITIONS)
    assert "=" not in encoded
    assert decode_option(encoded) == synthetic.START_POSITIONS
    for value in (None, "", "0"):
        assert decode_option(value) is None
    trailing = base64.urlsafe_b64encode(zlib.compress(b"{}") + b"junk").decode().rstrip("=")
    for value in ("not an option", encoded[:-9], encode_option(None), trailing):
        with pytest.raises(ValueError, match="invalid encoded lobby option"):
            decode_option(value)


def test_map_parsers_reject_malformed_documents():
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_start_positions("not a mapping")
    with pytest.raises(ValueError, match="unknown spawnPoint"):
        parse_start_positions(
            {
                "positions": {"P1": {"x": 100, "y": 200}},
                "team": [
                    {
                        "teamCount": 1,
                        "playersPerTeam": 1,
                        "sides": [{"starts": [{"spawnPoint": "P99"}]}],
                    }
                ],
            }
        )
    with pytest.raises(KeyError):
        parse_start_positions({"positions": {}, "team": [{"teamCount": 2}]})
    with pytest.raises(ValueError, match="teamCount must be a positive int"):
        parse_start_positions({"positions": {}, "team": [{"teamCount": True, "playersPerTeam": 1}]})
    with pytest.raises(ValueError, match="teamCount must be a positive int"):
        parse_start_positions({"positions": {}, "team": [{"teamCount": 0, "playersPerTeam": 1}]})
    with pytest.raises(ValueError, match="declares teamCount=2, got 1 sides"):
        parse_start_positions(
            {
                "positions": {"P1": {"x": 100, "y": 200}},
                "team": [
                    {
                        "teamCount": 2,
                        "playersPerTeam": 1,
                        "sides": [{"starts": [{"spawnPoint": "P1"}]}],
                    }
                ],
            }
        )
    with pytest.raises(ValueError, match="declares playersPerTeam=2, got 1 starts"):
        parse_start_positions(
            {
                "positions": {"P1": {"x": 100, "y": 200}},
                "team": [
                    {
                        "teamCount": 1,
                        "playersPerTeam": 2,
                        "sides": [{"starts": [{"spawnPoint": "P1"}]}],
                    }
                ],
            }
        )
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_boxes("not a mapping")
    with pytest.raises(ValueError, match="missing 'startboxes'"):
        parse_boxes({"other": 1})
    with pytest.raises(ValueError, match="at least 2 points"):
        parse_boxes({"startboxes": [{"poly": [{"x": 0, "y": 0}]}]})
    with pytest.raises(ValueError, match="finite number"):
        parse_boxes({"startboxes": [{"poly": [{"x": float("nan"), "y": 0}, {"x": 1, "y": 1}]}]})
    with pytest.raises(ValueError, match="declares 3 teams, got 2 boxes"):
        parse_box_sets({"3": synthetic.BOX_SETS["2"]})
    with pytest.raises(ValueError, match="positive integer"):
        parse_box_sets({"-3": synthetic.BOX_SETS["2"]})
    with pytest.raises(ValueError, match="positive integer"):
        parse_box_sets({"someId": synthetic.BOX_SETS["2"]})
    with pytest.raises(ValueError, match="has no start boxes"):
        parse_box_sets({"3": {"startboxes": []}})
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_map_list("- not-a-mapping\n")
    with pytest.raises(ValueError, match="springName"):
        parse_map_list("entry:\n  startPosActive: true\n")


def test_parse_map_list():
    maps = parse_map_list(synthetic.MAP_LIST_YAML)
    assert set(maps) == {synthetic.MAP, "Empty Plains 2.0"}
    metadata = maps[synthetic.MAP]
    assert metadata.overlay_default is True
    assert metadata.start_positions.layout_for(2, 2).sides[1][1].role == "air"
    assert metadata.start_boxes == parse_box_sets(synthetic.BOX_SETS)
    empty = maps["Empty Plains 2.0"]
    assert (empty.start_positions, empty.overlay_default, empty.start_boxes) == (None, None, {})
    assert parse_map_list("") == {}


def test_fetch_map_list_downloads_once(tmp_path):
    requests = []

    def server(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(200, text=synthetic.MAP_LIST_YAML)

    path = fetch_map_list(tmp_path, httpx.Client(transport=httpx.MockTransport(server)))
    assert path == map_list_path(tmp_path)
    assert COMMIT[:12] in path.name and COMMIT in MAP_LIST_URL
    assert requests == [MAP_LIST_URL]
    assert synthetic.MAP in load_map_list(path)
    # the cached file is not asked for again
    again = fetch_map_list(tmp_path, httpx.Client(transport=httpx.MockTransport(server)))
    assert again == path and len(requests) == 1
    assert not list(tmp_path.glob("*.part"))


def test_fetch_map_list_leaves_nothing_behind_on_an_error(tmp_path):
    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        fetch_map_list(tmp_path, httpx.Client(transport=httpx.MockTransport(server)))
    assert list(tmp_path.iterdir()) == []
    # reading never fetches: without a cached file there is no map list
    assert load_map_list(map_list_path(tmp_path)) == {}
