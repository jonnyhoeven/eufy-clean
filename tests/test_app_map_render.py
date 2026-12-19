"""Unit tests for the app-style map renderer (api/app_map_render)."""

import io
import math

import pytest
from PIL import Image

from custom_components.robovac_mqtt.api.app_map_render import (
    render_app_map,
    room_color_numbers,
)
from custom_components.robovac_mqtt.api.map_render import MapOverlay
from custom_components.robovac_mqtt.api.map_stream import MapData
from custom_components.robovac_mqtt.proto.cloud.p2pdata_pb2 import CompletePath

_WALL = (62 << 2) | 1
_FLOOR = (61 << 2) | 2
_UNKNOWN = 60 << 2
_NEW = 16
RED = (255, 138, 138)  # colour number 0


def _room(number: int) -> int:
    return (number << 2) | 2


def _map(rows: list[list[int]], **fields) -> MapData:
    """Build a map from rows of cells, the first row being the southern edge."""
    width, height = len(rows[0]), len(rows)
    return MapData(
        raw_pixels=b"",
        width=width,
        height=height,
        room_pixels=b"".join(bytes(row) for row in rows),
        room_outline_width=width,
        room_outline_height=height,
        **fields,
    )


def _render(md: MapData, overlay: MapOverlay | None = None, **kwargs) -> Image.Image:
    data = render_app_map(md, overlay or MapOverlay(), max_px=md.width * 10, **kwargs)
    return Image.open(io.BytesIO(data))


def _colors(image: Image.Image) -> set:
    return {color for _, color in image.getcolors(image.width * image.height)}


def test_cells_are_drawn_in_the_apps_colours_with_north_up():
    image = _render(_map([[_room(1), _WALL], [_FLOOR, _UNKNOWN]]))
    assert image.size == (20, 20)
    assert image.getpixel((5, 15)) == RED
    assert image.getpixel((15, 15)) == (192, 196, 204)
    assert image.getpixel((5, 5)) == (74, 75, 77)
    assert image.getpixel((15, 5)) == (0, 0, 0)


def _touching(*pairs: tuple[int, int]) -> bytes:
    """One row per pair of adjoining rooms, kept apart by unknown cells."""
    return b"".join(bytes([_room(a), _room(b), _UNKNOWN] + [_UNKNOWN] * 3) for a, b in pairs)


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        # Up to four rooms simply count up, also when they do not touch.
        ([(7, 2), (2, 4)], {2: 0, 4: 1, 7: 2}),
        # Rooms 1 and 2 do not touch, so they are the pair sharing a colour.
        ([(1, 3), (1, 4), (1, 5), (2, 5)], {1: 0, 2: 0, 3: 1, 4: 2, 5: 3}),
        # Now they do, and room 3 is the first that can share.
        ([(1, 2), (3, 4), (4, 5)], {1: 0, 2: 1, 3: 0, 4: 2, 5: 3}),
    ],
)
def test_room_colour_numbers(pairs, expected):
    rows = [_touching(pair) + bytes([_UNKNOWN]) * 6 for pair in pairs]
    assert room_color_numbers(b"".join(rows), 6) == expected


def test_rooms_that_all_touch_still_get_a_colour():
    """Five mutually adjoining rooms cannot be told apart with four colours."""
    pairs = [(a, b) for a in range(1, 6) for b in range(a + 1, 6)]
    rows = [_touching(pair) + bytes([_UNKNOWN]) * 6 for pair in pairs]
    numbers = room_color_numbers(b"".join(rows), 6)
    assert sorted(numbers) == [1, 2, 3, 4, 5]
    assert set(numbers.values()) == {0, 1, 2, 3}


def test_colour_search_gives_up_on_a_home_with_very_many_rooms():
    pairs = [(n, n) for n in range(1, 27)]
    pairs += [(a, b) for a in range(27, 32) for b in range(a + 1, 32)]
    rows = [_touching(pair) + bytes([_UNKNOWN]) * 6 for pair in pairs]
    assert len(room_color_numbers(b"".join(rows), 6)) == 31


def _open_floor(**fields) -> MapData:
    return _map([[_room(1)] * 60 for _ in range(40)], **fields)


def test_a_long_straight_stretch_of_the_path_is_drawn():
    """Only the flags mark a gap, not the distance between two points."""
    path = [(5, 20, _NEW | CompletePath.SWEEP), (55, 20, CompletePath.SWEEP)]
    image = _render(_open_floor(), MapOverlay(path=path))
    assert RED not in {image.getpixel((x, 194)) for x in range(60, 540)}


def test_transit_is_dashed_and_a_new_segment_leaves_a_gap():
    path = [
        (5, 30, _NEW | CompletePath.SWEEP),
        (20, 30, CompletePath.SWEEP),
        (40, 30, _NEW | CompletePath.SWEEP),
        (55, 30, CompletePath.SWEEP),
        (55, 10, CompletePath.NAVI),
        (5, 10, CompletePath.NAVI),
    ]
    image = _render(_open_floor(), MapOverlay(path=path))
    assert {image.getpixel((x, 94)) for x in range(230, 380)} == {RED}
    transit = [image.getpixel((x, 294)) for x in range(80, 530)]
    gaps = sum(a == RED != b for a, b in zip(transit, transit[1:]))
    assert gaps > 10


@pytest.mark.parametrize(("heading", "dx", "dy"), [(0.0, 1, 0), (math.pi / 2, 0, -1)])
def test_robot_turret_points_where_the_robot_is_heading(heading, dx, dy):
    """The turret sits between the centre and the front of the disc."""
    image = _render(_open_floor(), MapOverlay(robot=(30, 20), robot_heading=heading)).convert("L")

    def darkest(sign: int) -> int:
        # The turret's outline, at half the radius from the centre.
        x, y = 305 + sign * dx * 26, 195 + sign * dy * 26
        return min(image.getpixel((x + i, y + j)) for i in range(-3, 4) for j in range(-3, 4))

    assert darkest(1) < darkest(-1)


def test_dock_is_set_back_from_its_position_and_turned():
    overlay = MapOverlay(dock=(30, 20))
    boxes = []
    for heading in (0.0, math.pi / 2):
        image = _render(_open_floor(), overlay, dock_heading=heading)
        mask = image.convert("RGB").point(lambda v: 255 if v == 236 else 0).convert("L")
        boxes.append(mask.point(lambda v: 255 if v == 255 else 0).getbbox())
    sideways, upright = boxes[0], boxes[1]
    assert sideways[2] - sideways[0] < sideways[3] - sideways[1]
    assert (sideways[0] + sideways[2]) / 2 < 300
    assert upright[2] - upright[0] > upright[3] - upright[1]
    assert (upright[1] + upright[3]) / 2 > 200


def test_zones_walls_and_room_names_are_drawn():
    square = [(50, 50), (100, 50), (100, 100), (50, 100)]
    plain = _colors(_render(_open_floor()))
    assert plain == {RED}
    no_go = _colors(_render(_open_floor(forbidden_zones=[square])))
    no_mop = _colors(_render(_open_floor(ban_mop_zones=[square])))
    wall = _colors(_render(_open_floor(virtual_walls=[((50, 50), (100, 100))])))
    assert (255, 76, 76) in no_go & wall
    assert (255, 138, 0) in no_mop
    named = _open_floor(room_names={1: "Hall", 2: "Not on the map"})
    assert (162, 69, 69) in _colors(_render(named))
    assert _colors(_render(named, MapOverlay(show_labels=False))) == {RED}


def test_unusable_map_is_rejected():
    with pytest.raises(ValueError, match="map size"):
        render_app_map(MapData(raw_pixels=b"", width=0, height=0), MapOverlay())
