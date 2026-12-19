"""Tidy a raw LiDAR occupancy grid into straight, one-cell-thick walls.

The T2278 uploads the grid its SLAM produced: walls several cells thick, ragged
edges, stray readings behind glass. The Eufy app cleans that up on the phone
before drawing it. :func:`clean_floor_grid` applies equivalent steps so both
show the same floor plan:

1. close gaps in the walls and keep only the wall cells that face floor,
2. straighten the outline by cutting off corners and filling notches,
3. drop areas that do not belong to the main floor,
4. put back wall stubs and furniture legs, marked as obstacles,
5. grow every room until it meets a wall or another room.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence

# Cell values of the grids taken and returned by ``clean_floor_grid``. Rooms
# are returned as ``ROOM_BASE + room_id``.
UNKNOWN = 0
FLOOR = 1
WALL = 2
OBSTACLE = 3
ROOM_BASE = 10

# Only used on scratch grids.
_OUTER_CORNER = 4  # wall cell with two wall and two unknown neighbours
_INNER_CORNER = 5  # wall cell with two wall and two floor neighbours
_MAIN_AREA = 6

# Empty cells kept around the grid, so no step has to check for its edges.
_MARGIN = 8

_CLOSE_REACH = range(-1, 3)
_STRAIGHTEN_PASSES = 4
_MIN_RUN = 4
_MIN_AREA_CELLS = 150
_WALL_STUB_REACH = 5
_ROOM_JUMP = 4

_IS_WALL = bytes(value in (WALL, _OUTER_CORNER, _INNER_CORNER) for value in range(256))


class _FloorCleaner:
    """Working state for one grid; every offset is an index into ``cells``."""

    def __init__(self, cells: bytearray, width: int) -> None:
        self.cells = cells
        self.width = width
        self.cross = (-width, width, -1, 1)
        self.around = tuple(
            dy * width + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx
        )

    def find(self, value: int, cells: bytearray | None = None) -> list[int]:
        """Return the index of every cell holding ``value``."""
        cells = self.cells if cells is None else cells
        found = []
        pos = cells.find(value)
        while pos >= 0:
            found.append(pos)
            pos = cells.find(value, pos + 1)
        return found

    def close_walls(self) -> None:
        """Thicken walls to close gaps, then let the floor take the excess back."""
        reach = [dy * self.width + dx for dy in _CLOSE_REACH for dx in _CLOSE_REACH]
        cells = self.cells
        for pos in self.find(WALL):
            for offset in reach:
                cells[pos + offset] = WALL
        before = bytes(cells)
        for pos in self.find(WALL):
            if any(before[pos - offset] == FLOOR for offset in reach):
                cells[pos] = FLOOR

    def drop_hidden_walls(self) -> None:
        """Remove wall cells that do not touch any floor."""
        cells = self.cells
        hidden = [
            pos for pos in self.find(WALL) if all(cells[pos + o] != FLOOR for o in self.around)
        ]
        for pos in hidden:
            cells[pos] = UNKNOWN

    def lift_inner_walls(self) -> list[int]:
        """Turn wall cells away from the outline into floor and return them."""
        cells = self.cells
        lifted = [
            pos for pos in self.find(WALL) if all(cells[pos + o] != UNKNOWN for o in self.around)
        ]
        for pos in lifted:
            cells[pos] = FLOOR
        return lifted

    def outline(self) -> list[int]:
        """Return the wall cells that touch the space outside the floor plan.

        Walls around an unknown spot in the middle of a room do not count.
        """
        cells, size = self.cells, len(self.cells)
        seen = bytearray(size)
        seen[0] = 1
        outside = [0]
        while outside:
            pos = outside.pop()
            for offset in self.cross:
                there = pos + offset
                if 0 <= there < size and not seen[there] and cells[there] == UNKNOWN:
                    seen[there] = 1
                    outside.append(there)
        return [pos for pos in self.find(WALL) if any(seen[pos + o] for o in self.around)]

    def straighten(self) -> None:
        """Replace corners and notches in the outline with straight wall."""
        outline = Counter(self.outline())
        for _ in range(_STRAIGHTEN_PASSES):
            self._straighten_once(outline)

    def _straighten_once(self, outline: Counter[int]) -> None:
        cells, width = self.cells, self.width
        marked = bytearray(cells)
        corners = []
        for pos, count in outline.items():
            near = [cells[pos + o] for o in self.cross]
            if count <= 0 or near.count(WALL) != 2:
                continue
            if near.count(UNKNOWN) == 2:
                corners.append((pos, count))
                marked[pos] = _OUTER_CORNER
            elif near.count(FLOOR) == 2:
                marked[pos] = _INNER_CORNER

        directions = ((width, 1), (-width, 1), (1, width), (-1, width))
        replaced: Counter[int] = Counter()
        new_walls: Counter[int] = Counter()
        for corner, count in corners:
            # Next to a step in the outline, a short run is only filled when the
            # step itself is part of a long wall.
            step = next((corner + o for o in self.cross if marked[corner + o] == _INNER_CORNER), None)
            beside_long_wall = step is None or any(
                marked[step + ahead] == FLOOR
                and len(self._run_along_wall(marked, step, ahead, side)) > _MIN_RUN
                for ahead, side in directions
            )
            for ahead, side in directions:
                if marked[corner + ahead] != UNKNOWN:
                    continue
                run = self._run_along_wall(marked, corner, ahead, side)
                if len(run) < 2 or not (beside_long_wall or len(run) > _MIN_RUN):
                    continue
                run.append(corner)
                for pos in run:
                    new_walls[pos] += count
                    for beside in (pos - side, pos + side):
                        if marked[beside] in (WALL, _INNER_CORNER):
                            cells[beside] = FLOOR
                            replaced[beside] += count

        outline.subtract({pos: min(n, outline[pos]) for pos, n in replaced.items()})
        for pos in new_walls:
            cells[pos] = WALL
        outline.update(new_walls)

    @staticmethod
    def _run_along_wall(marked: bytearray, start: int, ahead: int, side: int) -> list[int]:
        """Follow cells like the first one while a wall lies on exactly one side.

        The first cell is listed twice when it qualifies itself.
        """
        pos = start + ahead
        kind = marked[pos]
        run = [pos]
        while marked[pos] == kind and _IS_WALL[marked[pos - side]] != _IS_WALL[marked[pos + side]]:
            run.append(pos)
            pos += ahead
        return run

    def _areas(self) -> list[tuple[list[int], list[int]]]:
        """Return ``(floor, walls)`` of every area worth keeping, largest first."""
        todo = bytearray(self.cells)
        areas = []
        start = todo.find(FLOOR)
        while start >= 0:
            todo[start] = UNKNOWN
            floor: list[int] = []
            walls: list[int] = []
            queue = [start]
            while queue:
                pos = queue.pop()
                floor.append(pos)
                for offset in self.around:
                    if todo[pos + offset] == WALL:
                        todo[pos + offset] = UNKNOWN
                        walls.append(pos + offset)
                for offset in self.cross:
                    if todo[pos + offset] == FLOOR:
                        todo[pos + offset] = UNKNOWN
                        queue.append(pos + offset)
            if walls and len(floor) >= _MIN_AREA_CELLS:
                areas.append((floor, walls))
            start = todo.find(FLOOR, start)
        return sorted(areas, key=lambda area: -len(area[1]))

    def drop_detached_areas(self) -> list[int]:
        """Keep the largest area and those one cell away from it.

        Returns the cells that separate the kept areas.
        """
        areas = self._areas()
        if not areas:
            return []
        cells = self.cells
        marked = bytearray(cells)
        main_floor, main_walls = areas[0]
        for pos in main_walls:
            marked[pos] = _MAIN_AREA
        keep = main_floor + main_walls
        gaps = []
        for floor, walls in areas[1:]:
            found = [
                pos + offset
                for pos in walls
                for offset in self.cross
                if marked[pos + offset] == UNKNOWN and marked[pos + 2 * offset] == _MAIN_AREA
            ]
            if found:
                gaps += found
                keep += floor + walls
        kept = bytearray(len(cells))
        for pos in keep:
            kept[pos] = cells[pos]
        cells[:] = kept
        return gaps

    def restore_inner_walls(self, lifted: list[int]) -> None:
        """Put lifted wall cells back, joining stubs to the wall they point at."""
        cells = self.cells
        before = bytearray(cells)
        for pos in lifted:
            before[pos] = OBSTACLE
        restored = list(lifted)
        for pos in lifted:
            # A stub that only just reaches a wall is not joined any further.
            for offset in (1, self.width, -1, -self.width):
                bridge = self._bridge(before, pos, offset)
                restored += bridge
                if len(bridge) == _WALL_STUB_REACH - 1:
                    break
        for pos in restored:
            cells[pos] = WALL

    @staticmethod
    def _bridge(cells: bytearray, start: int, offset: int) -> list[int]:
        """Return the floor between ``start`` and the next wall, if it is near."""
        bridge: list[int] = []
        for pos in range(start + offset, start + offset * (_WALL_STUB_REACH + 1), offset):
            if cells[pos] == WALL:
                return bridge
            if cells[pos] != FLOOR:
                break
            bridge.append(pos)
        return []

    def mark_obstacles(self) -> None:
        """Mark walls that are not connected to the outline as obstacles."""
        cells = self.cells
        reached = self.outline()
        loose = set(self.find(WALL)).difference(reached)
        while reached:
            pos = reached.pop()
            for offset in self.around:
                if pos + offset in loose:
                    loose.remove(pos + offset)
                    reached.append(pos + offset)
        for pos in loose:
            cells[pos] = OBSTACLE

    def paint_rooms(self, rooms: Iterable[tuple[int, list[int]]]) -> None:
        """Fill each room outline, then grow the rooms over the floor left over."""
        cells = self.cells
        edge: list[int] = []
        for value, border in rooms:
            for pos in self._enclosed(border):
                if cells[pos] not in (UNKNOWN, WALL, OBSTACLE):
                    cells[pos] = value
            edge += border
        unreached = self._grow(edge)
        # Floor beside a wall-less edge takes the value found a few cells away.
        jumped = []
        for pos in unreached:
            for offset in (-self.width, -1, 1, self.width):
                value = cells[pos + offset * _ROOM_JUMP]
                if cells[pos] == FLOOR and value != WALL:
                    cells[pos] = value
                    jumped.append(pos)
        self._grow(jumped)

    def _enclosed(self, border: list[int]) -> list[int]:
        """Return the cells on or inside a closed ``border``."""
        if not border:
            return []
        width = self.width
        columns = [pos % width for pos in border]
        left, right = min(columns) - 1, max(columns) + 1
        top, bottom = min(border) // width - 1, max(border) // width + 1
        outside = bytearray(len(self.cells))
        for pos in border:
            outside[pos] = 1
        queue = [top * width + left]
        outside[queue[0]] = 2
        while queue:
            pos = queue.pop()
            row, column = divmod(pos, width)
            for offset, allowed in (
                (-width, row > top),
                (width, row < bottom),
                (-1, column > left),
                (1, column < right),
            ):
                if allowed and not outside[pos + offset]:
                    outside[pos + offset] = 2
                    queue.append(pos + offset)
        return [
            pos
            for row in range(top, bottom + 1)
            for pos in range(row * width + left, row * width + right + 1)
            if outside[pos] != 2
        ]

    def _grow(self, seeds: Iterable[int]) -> list[int]:
        """Spread the value of each seed over adjoining unassigned floor.

        Returns the floor cells next to a seed that had nothing to spread.
        """
        cells = self.cells
        queue = deque(seeds)
        skipped = []
        while queue:
            pos = queue.popleft()
            value = cells[pos]
            for offset in (-self.width, -1, 0, 1, self.width):
                if cells[pos + offset] != FLOOR:
                    continue
                if value in (WALL, FLOOR):
                    skipped.append(pos + offset)
                else:
                    cells[pos + offset] = value
                    queue.append(pos + offset)
        return skipped


def clean_floor_grid(
    grid: bytes | bytearray,
    width: int,
    height: int,
    rooms: Sequence[tuple[int, Sequence[tuple[int, int]]]] = (),
) -> bytes:
    """Return a tidied copy of ``grid`` (``UNKNOWN``, ``FLOOR`` and ``WALL`` cells).

    ``rooms`` holds ``(room_id, [(x, y), ...])`` outlines in grid cells.
    """
    padded_width = width + 2 * _MARGIN
    side = bytes(_MARGIN)
    end = bytes(padded_width * _MARGIN)
    cells = bytearray(end)
    for row in range(height):
        cells += side + grid[row * width : (row + 1) * width] + side
    cells += end

    cleaner = _FloorCleaner(cells, padded_width)
    cleaner.close_walls()
    cleaner.drop_hidden_walls()
    lifted = cleaner.lift_inner_walls()
    cleaner.straighten()
    gaps = cleaner.drop_detached_areas()
    cleaner.restore_inner_walls(lifted)
    cleaner.drop_hidden_walls()
    for pos in gaps:
        cells[pos] = WALL
    cleaner.mark_obstacles()
    cleaner.paint_rooms(
        (
            ROOM_BASE + room_id,
            [
                (y + _MARGIN) * padded_width + x + _MARGIN
                for x, y in points
                if 0 <= x < width and 0 <= y < height
            ],
        )
        for room_id, points in rooms
    )
    return b"".join(
        bytes(cells[start : start + width])
        for start in range(
            _MARGIN * padded_width + _MARGIN, (_MARGIN + height) * padded_width, padded_width
        )
    )
