"""Unit tests for the LiDAR grid clean-up (api/map_cleanup)."""

import pytest

from custom_components.robovac_mqtt.api.map_cleanup import (
    FLOOR,
    OBSTACLE,
    ROOM_BASE,
    UNKNOWN,
    WALL,
    clean_floor_grid,
)

WIDTH, HEIGHT = 44, 34


class Plan:
    """A grid to draw rectangles on, and its tidied copy."""

    def __init__(self) -> None:
        self.grid = bytearray(WIDTH * HEIGHT)

    def fill(self, left, top, right, bottom, value) -> "Plan":
        for y in range(top, bottom + 1):
            self.grid[y * WIDTH + left : y * WIDTH + right + 1] = bytes([value]) * (right - left + 1)
        return self

    def room(self, left, top, right, bottom, wall=1) -> "Plan":
        """Floor from corner to corner, with walls around it."""
        self.fill(left - wall, top - wall, right + wall, bottom + wall, WALL)
        return self.fill(left, top, right, bottom, FLOOR)

    def clean(self, rooms=()) -> list[bytes]:
        out = clean_floor_grid(self.grid, WIDTH, HEIGHT, rooms)
        return [out[y * WIDTH : (y + 1) * WIDTH] for y in range(HEIGHT)]


def _outline(left, top, right, bottom):
    return [
        (x, y)
        for y in range(top, bottom + 1)
        for x in range(left, right + 1)
        if x in (left, right) or y in (top, bottom)
    ]


def _bounds(rows, value):
    cells = [(x, y) for y, row in enumerate(rows) for x, v in enumerate(row) if v == value]
    xs, ys = zip(*cells)
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize("thickness", [1, 3])
def test_walls_become_one_cell_thick(thickness):
    rows = Plan().room(8, 8, 30, 24, wall=thickness).clean()
    left, top, right, bottom = _bounds(rows, WALL)
    for y in range(top, bottom + 1):
        edge = y in (top, bottom)
        inside = rows[y][left + 1 : right]
        assert rows[y][left] == rows[y][right] == WALL
        assert set(inside) == {WALL if edge else FLOOR}


def test_a_small_gap_in_a_wall_is_closed():
    rows = Plan().room(8, 8, 30, 24).fill(15, 7, 16, 7, UNKNOWN).clean()
    _, top, _, _ = _bounds(rows, WALL)
    assert set(rows[top][10:28]) == {WALL}


def test_a_ragged_edge_is_straightened():
    """A notch two cells deep in the outer wall is filled up with floor."""
    ragged = Plan().room(8, 8, 30, 24)
    ragged.fill(14, 7, 18, 7, UNKNOWN).fill(13, 8, 19, 8, WALL)
    assert ragged.clean() == Plan().room(8, 8, 30, 24).clean()


def test_stray_floor_outside_the_home_is_dropped():
    rows = Plan().room(8, 8, 24, 24).room(34, 10, 38, 14).clean()
    assert all(not any(row[32:]) for row in rows)


def test_a_second_area_one_cell_away_is_kept():
    """The gap between the two becomes wall."""
    rows = Plan().room(5, 5, 18, 27).room(22, 5, 40, 27).clean()
    assert rows[15][10] == rows[15][32] == FLOOR
    assert rows[15][20] == WALL


def test_furniture_becomes_an_obstacle_and_a_wall_stub_stays_wall():
    plan = Plan().room(8, 8, 34, 26)
    plan.fill(26, 16, 28, 17, WALL)  # standing free
    plan.fill(8, 16, 18, 17, WALL)  # sticking out of the left wall
    rows = plan.clean()
    assert rows[17].count(OBSTACLE) == 3
    assert rows[17][8:20].count(WALL) > 10


def test_rooms_grow_until_they_meet_a_wall_or_each_other():
    """The outlines leave a margin; no floor stays unassigned."""
    rows = Plan().room(8, 8, 34, 24).clean(
        [(0, _outline(10, 10, 19, 22)), (5, _outline(22, 10, 32, 22))]
    )
    values = set(b"".join(rows))
    assert values == {UNKNOWN, WALL, ROOM_BASE, ROOM_BASE + 5}
    assert rows[15][12] == ROOM_BASE
    assert rows[15][30] == ROOM_BASE + 5


def test_a_room_outline_along_a_wall_also_fills_the_other_side():
    border = [(x, y) for x in (19, 20, 21) for y in range(10, 20)]
    rows = Plan().room(6, 6, 19, 26).room(21, 6, 38, 26).clean(
        [(3, _outline(8, 8, 17, 24) + border)]
    )
    assert rows[15][10] == rows[15][30] == ROOM_BASE + 3


def test_room_outlines_outside_the_grid_are_ignored():
    plan = Plan().room(8, 8, 34, 24)
    assert plan.clean([(1, [(-5, -5), (500, 500)]), (2, [])]) == plan.clean()


def test_the_first_bit_of_a_new_map_is_kept():
    """No area is large enough yet to tell the home from stray floor."""
    assert FLOOR in b"".join(Plan().room(8, 8, 12, 12).clean())
    assert not any(b"".join(Plan().clean()))
