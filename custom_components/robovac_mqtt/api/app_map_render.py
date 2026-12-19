"""Draw a map the way the Eufy app does in dark mode.

Only Tuya Cloud maps (T2278) use this. Like :func:`.map_render.render_map`, the
image spans exactly the map grid, Y-flipped and uniformly scaled, so positions
on it convert back to the grid the same way.
"""

from __future__ import annotations

import io
import math
from collections.abc import Iterable, Iterator
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter

from ..proto.cloud.p2pdata_pb2 import CompletePath
from .map_render import (
    _PATH_NEW,
    MAX_MAP_PIXELS,
    MAX_ROOM_ID,
    MapOverlay,
    _font,
    _room_label_anchors,
)
from .map_stream import MapData

_Point = tuple[float, float]
_Rgb = tuple[int, int, int]

_SUPERSAMPLE = 2
# Lines and text keep their size on the phone's screen, which is about this
# many pixels wide where the map is drawn.
_SCREEN_PX = 950

_BACKGROUND = (0, 0, 0)
_WALL = (192, 196, 204)
_FLOOR = (74, 75, 77)  # explored floor not assigned to any room
# Fill and name colour of a room, by colour number.
_ROOM_STYLES: tuple[tuple[_Rgb, _Rgb], ...] = (
    ((255, 138, 138), (162, 69, 69)),
    ((117, 235, 117), (37, 140, 37)),
    ((255, 189, 94), (146, 108, 54)),
    ((89, 202, 254), (57, 120, 149)),
)
_PATH = (255, 255, 255, 255)
_NO_GO = ((255, 76, 76, 255), (255, 76, 76, 102))
_NO_MOP = ((255, 138, 0, 255), (255, 171, 51, 102))
_LABEL_SHADOW = (0, 0, 0, 51)

_ROBOT_RADIUS_CM = 26
_DOCK_SIZE_CM = (44, 58)  # front to back, side to side
_DOCK_SETBACK_CM = 11  # from the reported position to the middle of the dock

_MAX_COLOR_STEPS = 20_000


@lru_cache(maxsize=4)
def room_color_numbers(room_pixels: bytes, width: int) -> dict[int, int]:
    """Number the rooms' colours 0-3 so that adjoining rooms differ.

    Like the app, take the first assignment (rooms in order of id) that uses
    all colours equally often, or else the most even one found.
    """
    touching = set(zip(room_pixels, room_pixels[1:])) | set(
        zip(room_pixels, room_pixels[width:])
    )
    pairs = {(a >> 2, b >> 2) for a, b in touching if a & 3 == b & 3 == 2}
    rooms = sorted(
        value >> 2 for value in set(room_pixels) if value & 3 == 2 and value >> 2 <= MAX_ROOM_ID
    )
    count = len(_ROOM_STYLES)
    if len(rooms) <= count:
        return {room: number for number, room in enumerate(rooms)}

    neighbours = [
        [j for j, other in enumerate(rooms) if j != i and ((room, other) in pairs or (other, room) in pairs)]
        for i, room in enumerate(rooms)
    ]
    share, rest = divmod(len(rooms), count)
    best = [i % count for i in range(len(rooms))]
    best_score = (len(rooms), 0)
    colors = [-1] * len(rooms)
    steps = 0

    def assign(index: int) -> bool:
        """Colour the rooms from ``index`` on; return True to stop looking."""
        nonlocal best, best_score, steps
        if index == len(rooms):
            spread = [abs(colors.count(number) - share) for number in range(count)]
            score = (max(spread), sum(spread))
            if score < best_score:
                best, best_score = colors.copy(), score
            return score <= (1, rest)
        for number in range(count):
            steps += 1
            if steps > _MAX_COLOR_STEPS:
                return True
            if all(colors[other] != number for other in neighbours[index] if other < index):
                colors[index] = number
                if assign(index + 1):
                    return True
        return False

    assign(0)
    return dict(zip(rooms, best, strict=True))


def _floor_image(md: MapData, colors: dict[int, int]) -> Image.Image:
    """Return the static map, one pixel per grid cell, north up."""
    palette: list[int] = []
    for value in range(256):
        room, kind = value >> 2, value & 3
        if kind == 1:
            palette += _WALL
        elif kind == 2:
            palette += _ROOM_STYLES[colors[room]][0] if room in colors else _FLOOR
        else:
            palette += _BACKGROUND
    image = Image.frombytes("P", (md.width, md.height), md.room_pixels or b"")
    image.putpalette(palette)
    return image.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def _path_runs(
    path: Iterable[tuple[float, float, int]],
) -> Iterator[tuple[bool, list[_Point]]]:
    """Split the path into ``(in_transit, points)`` runs of one kind.

    Like the app, join points however far apart; the flags mark the real gaps.
    """
    run: list[_Point] = []
    run_transit = False
    for x, y, flags in path:
        transit = flags & 0x0F in (CompletePath.GOHOME, CompletePath.NAVI)
        gap = flags & _PATH_NEW
        if gap or transit != run_transit:
            if len(run) > 1:
                yield run_transit, run
            run = [] if gap else run[-1:]
        run.append((x, y))
        run_transit = transit
    if len(run) > 1:
        yield run_transit, run


def _dashes(points: list[_Point], on: float, off: float) -> Iterator[list[_Point]]:
    """Cut a polyline into dashes of length ``on``, ``off`` apart."""
    dash = [points[0]]
    drawing, left = True, on
    for start, end in zip(points, points[1:]):
        length = math.dist(start, end)
        done = 0.0
        while length - done > left:
            done += left
            part = done / length
            cut = (start[0] + (end[0] - start[0]) * part, start[1] + (end[1] - start[1]) * part)
            if drawing:
                yield [*dash, cut]
            dash = [cut]
            drawing = not drawing
            left = on if drawing else off
        left -= length - done
        dash.append(end)
    if drawing and len(dash) > 1:
        yield dash


def _line(
    draw: ImageDraw.ImageDraw, points: list[_Point], color: tuple[int, int, int, int], width: float
) -> None:
    """Draw a polyline with round joins and ends."""
    draw.line(points, fill=color, width=max(1, round(width)), joint="curve")
    r = width / 2
    for x, y in (points[0], points[-1]):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _paste_marker(image: Image.Image, marker: Image.Image, center: _Point, heading: float) -> None:
    """Paste a marker drawn facing up, turned to ``heading`` and with a soft shadow."""
    turned = marker.rotate(math.degrees(heading) - 90, Image.Resampling.BICUBIC, expand=True)
    blur = marker.width / 40
    shadow = Image.new("RGBA", turned.size)
    shadow.putalpha(
        turned.getchannel("A").filter(ImageFilter.GaussianBlur(blur)).point(lambda a: a // 4)
    )
    left = round(center[0] - turned.width / 2)
    top = round(center[1] - turned.height / 2)
    for layer, offset in ((shadow, round(blur)), (turned, 0)):
        placed = Image.new("RGBA", image.size)
        placed.paste(layer, (left + offset, top + offset))
        image.alpha_composite(placed)


def _robot_marker(radius: float) -> Image.Image:
    """White disc with a bumper seam and the LiDAR turret towards the front."""
    size = round(radius * 2.4)
    c = size / 2
    thin = max(1, round(radius * 0.03))
    image = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(image)
    draw.ellipse((c - radius, c - radius, c + radius, c + radius), fill=(236, 236, 236, 255), outline=(176, 178, 180, 255), width=thin)
    seam = [
        (c + radius * i / 10, c - radius * (0.05 + 0.25 * math.cos(math.pi * i / 20)))
        for i in range(-9, 10)
    ]
    draw.line(seam, fill=(205, 207, 208, 255), width=thin)
    x, y, r = c, c - radius * 0.27, radius * 0.24
    draw.ellipse((x - r, y - r, x + r, y + r), fill=(242, 242, 242, 255), outline=(170, 172, 174, 255), width=thin)
    return image


def _dock_marker(px_per_cm: float) -> Image.Image:
    """White block with rounded corners."""
    depth, across = (side * px_per_cm for side in _DOCK_SIZE_CM)
    size = round(across * 1.2)
    c = size / 2
    image = Image.new("RGBA", (size, size))
    ImageDraw.Draw(image).rounded_rectangle(
        (c - across / 2, c - depth / 2, c + across / 2, c + depth / 2),
        radius=across * 0.08,
        fill=(236, 236, 236, 255),
        outline=(214, 215, 216, 255),
        width=max(1, round(across * 0.03)),
    )
    return image


def render_app_map(
    md: MapData,
    overlay: MapOverlay,
    *,
    dock_heading: float | None = None,
    max_px: int = 1024,
) -> bytes:
    """Render ``md`` and ``overlay`` to PNG bytes whose long side is ``max_px``.

    The app has one look for the robot, so ``overlay.robot_style`` and its
    status badge are not drawn.
    """
    w, h = md.width, md.height
    if w <= 0 or h <= 0 or w * h > MAX_MAP_PIXELS:
        raise ValueError(f"unusable map size {w}x{h}")
    res = md.resolution or 5
    out_size = (max(1, round(w * max_px / max(w, h))), max(1, round(h * max_px / max(w, h))))
    scale = _SUPERSAMPLE * max_px / max(w, h)  # supersampled pixels per grid cell
    screen = _SUPERSAMPLE * max_px / _SCREEN_PX  # ... per pixel on the phone

    def at(gx: float, gy: float) -> _Point:
        return (gx + 0.5) * scale, (h - 0.5 - gy) * scale

    def at_cm(point: tuple[int, int]) -> _Point:
        return at((point[0] - md.origin_x) / res, (point[1] - md.origin_y) / res)

    colors = room_color_numbers(md.room_pixels or b"", w)
    image = (
        _floor_image(md, colors)
        .resize((out_size[0] * _SUPERSAMPLE, out_size[1] * _SUPERSAMPLE), Image.Resampling.NEAREST)
        .convert("RGBA")
    )

    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    for zones, (edge, fill) in ((md.ban_mop_zones, _NO_MOP), (md.forbidden_zones, _NO_GO)):
        for zone in zones:
            corners = [at_cm(point) for point in zone]
            draw.polygon(corners, fill=fill)
            for dash in _dashes([*corners, corners[0]], 25 * screen, 12.5 * screen):
                _line(draw, dash, edge, 3 * screen)
    for wall in md.virtual_walls:
        for dash in _dashes([at_cm(point) for point in wall], 25 * screen, 12.5 * screen):
            _line(draw, dash, _NO_GO[0], 3 * screen)
    for in_transit, run in _path_runs(overlay.path):
        points = [at(*point) for point in run]
        for part in _dashes(points, 7 * screen, 7 * screen) if in_transit else [points]:
            _line(draw, part, _PATH, 2.4 * screen)
    image.alpha_composite(layer)

    if overlay.show_labels:
        names, shadows = Image.new("RGBA", image.size), Image.new("RGBA", image.size)
        draw = ImageDraw.Draw(names)
        font = _font(round(29 * screen))
        for room, anchor in _room_label_anchors(md).items():
            if room not in colors:
                continue
            x, y = at(*anchor)
            name = md.room_names.get(room, "").strip()
            left, top, right, bottom = draw.textbbox((0, 0), name, font=font)
            x, y = x - (left + right) / 2, y - (top + bottom) / 2
            ImageDraw.Draw(shadows).text(
                (x + 2 * screen, y + 2 * screen), name, fill=_LABEL_SHADOW, font=font
            )
            draw.text((x, y), name, fill=_ROOM_STYLES[colors[room]][1], font=font)
        image.alpha_composite(shadows.filter(ImageFilter.GaussianBlur(1.5 * screen)))
        image.alpha_composite(names)

    facing = dock_heading or 0.0
    if overlay.dock is not None:
        back = _DOCK_SETBACK_CM / res
        middle = at(
            overlay.dock[0] - back * math.cos(facing), overlay.dock[1] - back * math.sin(facing)
        )
        _paste_marker(image, _dock_marker(scale / res), middle, facing)
    if overlay.robot is not None:
        heading = facing if overlay.robot_heading is None else overlay.robot_heading
        _paste_marker(image, _robot_marker(_ROBOT_RADIUS_CM * scale / res), at(*overlay.robot), heading)

    buf = io.BytesIO()
    image.convert("RGB").resize(out_size, Image.Resampling.BOX).save(buf, format="PNG")
    return buf.getvalue()
