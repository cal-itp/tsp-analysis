"""The map geometry helpers, on hand-drawn geometry in metres (EPSG:3310)."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
import shapely

from utils.maps import PROJECTED_CRS, line_segments


def frames(line, stops):
    shapes = gpd.GeoDataFrame(
        {"pattern_id": ["P"]}, geometry=[line], crs=PROJECTED_CRS
    ).to_crs(4326)
    points = gpd.GeoDataFrame(
        {
            "pattern_id": ["P"] * len(stops),
            "scheduled_stop_sequence": pd.array(range(1, len(stops) + 1), dtype="Int64"),
            "stop_id": pd.array([f"s{i}" for i in range(1, len(stops) + 1)], dtype="string"),
            "timepoint": [timepoint for _, timepoint in stops],
        },
        geometry=[shapely.Point(xy) for xy, _ in stops],
        crs=PROJECTED_CRS,
    ).to_crs(4326)
    return shapes, points


def lengths(segments):
    return segments.to_crs(PROJECTED_CRS).length.round().to_list()


def test_one_segment_per_timepoint_after_the_first():
    """Timepoints at 0, 300 and 1000 m along a straight line; a plain stop at 500."""
    shapes, points = frames(
        shapely.LineString([(0, 0), (1000, 0)]),
        [((0, 0), True), ((300, 0), True), ((500, 0), False), ((1000, 0), True)],
    )

    segments = line_segments(shapes, points)

    assert segments["scheduled_stop_sequence"].to_list() == [2, 4]
    assert segments["stop_id"].to_list() == ["s2", "s4"]
    assert lengths(segments) == [300, 700]


def test_a_line_passing_a_stop_twice_does_not_double_back():
    """The line runs 0 -> 1000 m east, then back west to 100 m.

    The last stop, at x = 150, lies on both the outbound and return legs.
    Projected onto the whole line it would land on the outbound leg, before
    the second stop, and its segment would run backwards. Projected onto the
    line ahead of the second stop it lands on the return leg: 1000 - 800 = 200 m
    out and 850 m back.
    """
    line = shapely.LineString([(0, 0), (1000, 0), (1000, 10), (100, 10)])
    shapes, points = frames(
        line, [((0, 0), True), ((800, 0), True), ((150, 10), True)]
    )

    segments = line_segments(shapes, points)

    assert lengths(segments) == [800, pytest.approx(200 + 10 + 850, abs=1)]


def test_between_stops_takes_every_stop():
    """The same line as the first test: the plain stop at 500 m now ends one too."""
    shapes, points = frames(
        shapely.LineString([(0, 0), (1000, 0)]),
        [((0, 0), True), ((300, 0), True), ((500, 0), False), ((1000, 0), True)],
    )

    segments = line_segments(shapes, points, between="stops")

    assert segments["stop_id"].to_list() == ["s2", "s3", "s4"]
    assert lengths(segments) == [300, 200, 500]
