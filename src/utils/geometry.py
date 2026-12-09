"""Placing stops along a pattern's line, shared by the converter and the maps.

Everything here works in metres, in ``PROJECTED_CRS`` (California Albers).
"""

from __future__ import annotations

from collections.abc import Iterable

import shapely
import shapely.ops

# metres, for projecting stops onto a line: California Albers
PROJECTED_CRS = "EPSG:3310"


def places_along(line: shapely.LineString, points: Iterable[shapely.Point | None]) -> list[float]:
    """How far along ``line`` each point sits, taking the points in order.

    Each point is projected onto the line ahead of the previous one, never
    behind it, so a line that passes near a stop twice (a terminal loop) does
    not send a later stop back to the earlier pass. A missing point has no
    place (NaN) and does not move the search on.
    """
    places = []
    travelled = 0.0
    for point in points:
        if point is None or point.is_empty:
            places.append(float("nan"))
            continue
        ahead = shapely.ops.substring(line, travelled, line.length)
        travelled += ahead.project(point)
        places.append(travelled)
    return places
