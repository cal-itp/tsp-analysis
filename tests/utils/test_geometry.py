"""Placing points along a line, on hand-drawn geometry in metres."""

from __future__ import annotations

import math
import warnings

import pytest
import shapely

from utils.geometry import places_along

OUT_AND_BACK = shapely.LineString([(0, 0), (1000, 0), (0, 0)])


def test_places_are_plain_projections():
    """A missing point has no place, and points in order raise no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        places = places_along(
            shapely.LineString([(0, 0), (1000, 0)]),
            [shapely.Point(0, 5), None, shapely.Point(300, -5), shapely.Point()],
        )
    assert places[0] == 0 and places[2] == 300
    assert math.isnan(places[1]) and math.isnan(places[3])


def test_a_loop_is_not_handled_but_warns():
    """Served out at 200 and 800, back at 800 and 200. Each projects to the
    way out, so the last falls 600 m behind the furthest so far; the loop is
    left wrong (1200 and 1800 would be right) and reported once."""
    points = [shapely.Point(x, 0) for x in (200, 800, 800, 200)]
    with pytest.warns(UserWarning, match="^ECR: point 3 projects 600 m behind") as caught:
        places = places_along(OUT_AND_BACK, points, "ECR")
    assert places == [200, 800, 800, 200]
    assert len(caught) == 1
