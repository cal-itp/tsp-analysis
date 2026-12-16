"""Placing stops along a pattern's line, shared by the converter and the maps.

Everything here works in metres, in ``PROJECTED_CRS`` (California Albers).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import shapely

# metres, for projecting stops onto a line: California Albers
PROJECTED_CRS = "EPSG:3310"

# metres a point may fall behind the one before without a warning (float noise)
BACKWARDS_TOLERANCE = 1.0


def places_along(
    line: shapely.LineString,
    points: Iterable[shapely.Point | None],
    label: str = "line",
) -> list[float]:
    """How far along ``line`` each point sits: its plain projection onto it.

    A missing point has no place (NaN). Points are expected in travel order,
    and a point placed more than ``BACKWARDS_TOLERANCE`` behind an
    earlier one raises a warning naming ``label``.

    NOTE: loops are not handled. Each point goes to the nearest spot on the
    whole line, so where a line passes near a stop twice (a terminal loop, an
    out-and-back over the same street) a stop can land on the wrong pass and
    the places run backwards. That shows up as the warning and as negative
    distances. ECR has no loops, so plain projection matches every stop there.
    A route with loops needs a complete method: for each stop, collect the
    nearest point on each pass of the line, then pick the non-decreasing
    sequence of those with the least total stop-to-line distance (a small
    dynamic program). Greedily projecting each stop onto the line ahead of the
    previous one is not enough: one early stop placed on a later pass drags
    every stop after it to the end of the line.
    """
    places = [
        float("nan") if point is None or point.is_empty else line.project(point)
        for point in points
    ]
    furthest = float("-inf")
    for index, place in enumerate(places):
        if place < furthest - BACKWARDS_TOLERANCE:
            warnings.warn(
                f"{label}: point {index} projects {furthest - place:.0f} m behind an "
                "earlier one; the line may loop, which places_along does not handle "
                "(see its docstring)",
                stacklevel=2,
            )
            break
        furthest = max(furthest, place)
    return places
