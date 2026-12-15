"""Geometry for mapping the metrics: stop points, timepoint segments, a basemap.

The converter writes ``shapes.parquet`` (a pattern's line) and ``stops.parquet``
(a stop's point) next to the TIDES tables, one row per GTFS feed version a
pattern or stop appeared in. A map needs one of each, so the first is kept.

Needs the ``runbook`` dependency group only for :func:`layered_map` and
:func:`basemap_parameters`.
"""

# This is minimally checked LLM code, but it's low risk
# and we plan to replace with the Caltrans maps app in #61


from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import pandas as pd
import shapely
import shapely.ops

if TYPE_CHECKING:
    import folium

from utils.geometry import PROJECTED_CRS, places_along
from utils.storage import open_file

MAP_CRS = "EPSG:4326"

# a pattern's line under its metric, and a metric resting on too few
# observations to colour (:func:`layered_map`); neither is in plasma
ROUTE_COLOUR = "#cccccc"
SPARSE_COLOUR = "#8c8c8c"

GCP_PROJECT = "cal-itp-data-infra"
CARTO_BASEMAPS_SECRET = "CARTO_BASEMAPS_KEY"
# the tiles geopandas' "CartoDB positron" shorthand draws, as a URL so the API
# key can ride along
CARTO_POSITRON_URL = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
CARTO_ATTRIBUTION = (
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> '
    'contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
)


def read_geometry(directory: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """One line per pattern and one point per stop, from a converter output.

    Returns:
        ``shapes`` (``pattern_id``, ``geometry``) and ``stops`` (``stop_id``,
        ``stop_name``, ``geometry``), both in EPSG:4326.
    """
    directory = directory.rstrip("/")
    with open_file(f"{directory}/shapes.parquet") as file:
        shapes = gpd.read_parquet(file).to_crs(MAP_CRS)
    with open_file(f"{directory}/stops.parquet") as file:
        stops = gpd.read_parquet(file).to_crs(MAP_CRS)
    shapes = shapes.drop_duplicates("pattern_id")[["pattern_id", "geometry"]]
    stops = stops.drop_duplicates("stop_id")[["stop_id", "stop_name", "geometry"]]
    return shapes.reset_index(drop=True), stops.reset_index(drop=True)


def pattern_stops(visits: pd.DataFrame, stops: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Each stop on each pattern in ``visits``, with its point.

    One row per ``pattern_id`` and ``scheduled_stop_sequence``, carrying
    ``stop_id``, ``timepoint`` (true if any visit there is one) and the stop's
    ``stop_name`` and point. Stops with no point are left out.
    """
    placed = visits.dropna(subset=["pattern_id", "scheduled_stop_sequence"])
    on_pattern = (
        placed.assign(timepoint=placed["timepoint"].fillna(False).astype(bool))
        .groupby(["pattern_id", "scheduled_stop_sequence", "stop_id"], as_index=False)[
            "timepoint"
        ]
        .any()
    )
    located = stops.merge(on_pattern, on="stop_id")
    return located.sort_values(
        ["pattern_id", "scheduled_stop_sequence"], ignore_index=True
    )


def line_segments(
    shapes: gpd.GeoDataFrame,
    points: gpd.GeoDataFrame,
    between: Literal["timepoints", "stops"] = "timepoints",
) -> gpd.GeoDataFrame:
    """The stretch of each pattern's line between consecutive timepoints.

    ``points`` is :func:`pattern_stops`. Each segment is keyed by the timepoint
    it ends at, as travel time variability reports it. The pattern's first
    timepoint ends no segment. With ``between="stops"``, every stop is taken
    as a timepoint, matching the metric's stop-to-stop segments.

    Stops are placed by plain projection onto the line, which does not handle
    loops: a pattern whose stops project out of order warns, and its segments
    run backwards (see :func:`utils.geometry.places_along`).
    """
    chosen = points if between == "stops" else points.loc[points["timepoint"]]
    timepoints = chosen.to_crs(PROJECTED_CRS)
    lines = shapes.to_crs(PROJECTED_CRS).set_index("pattern_id")["geometry"]
    rows = []
    for pattern, on_pattern in timepoints.groupby("pattern_id", sort=True):
        if pattern not in lines.index:
            continue
        line = lines[pattern]
        ordered = on_pattern.sort_values("scheduled_stop_sequence")
        previous = None
        for timepoint, distance in zip(
            ordered.itertuples(), places_along(line, ordered.geometry, str(pattern))
        ):
            if previous is not None:
                rows.append(
                    {
                        "pattern_id": pattern,
                        "scheduled_stop_sequence": timepoint.scheduled_stop_sequence,
                        "stop_id": timepoint.stop_id,
                        "geometry": shapely.ops.substring(line, previous, distance),
                    }
                )
            previous = distance
    segments = gpd.GeoDataFrame(
        rows,
        columns=["pattern_id", "scheduled_stop_sequence", "stop_id", "geometry"],
        geometry="geometry",
        crs=PROJECTED_CRS,
    )
    return segments.astype(
        {
            "pattern_id": points["pattern_id"].dtype,
            "scheduled_stop_sequence": points["scheduled_stop_sequence"].dtype,
            "stop_id": points["stop_id"].dtype,
        }
    ).to_crs(MAP_CRS)


def layered_map(
    frame: gpd.GeoDataFrame,
    column: str,
    labels: dict[str, str],
    *,
    layer_by: str = "pattern_id",
    show: str | None = None,
    caption: str,
    shapes: gpd.GeoDataFrame | None = None,
    cmap: str = "plasma",
    count_column: str | None = None,
    min_count: int = 0,
    count_label: str = "entries",
    **explore_kwds,
) -> folium.Map:
    """A map of ``frame`` coloured by ``column``, one layer per ``layer_by`` value.

    ``labels`` maps each value of ``layer_by`` to draw (a pattern, a day part)
    to its layer's name, in the order the layer selector lists them. With more
    than one, the selector picks one layer at a time (radio buttons), opening
    on ``show`` (by default the first layer). Every layer shares one colour
    scale, the range of ``column`` over the layers drawn, so the colours
    compare across layers. With ``shapes``, each layer draws the lines of the
    patterns in it in light grey under ``frame``. Values with no rows in
    ``frame`` are left out.

    With ``count_column``, rows counting fewer than ``min_count`` (the
    ``count_label`` the metric rests on, such as headways) are drawn in
    :data:`SPARSE_COLOUR`, dashed if lines, and left out of the colour scale:
    a few observations give outliers that would wash out the rest.

    ``style_kwds`` may carry a ``style_function`` (a feature's GeoJSON to
    style overrides), applied on top of the colour, as to outline some rows.

    ``explore_kwds`` go to ``GeoDataFrame.explore`` (``tooltip``,
    ``marker_kwds``, ``style_kwds``, ...). The basemap is
    :func:`basemap_parameters`.
    """
    import branca.colormap
    import folium
    import matplotlib
    import matplotlib.colors

    drawn = frame.loc[frame[layer_by].isin(list(labels))]
    present = set(drawn[layer_by])
    labels = {value: name for value, name in labels.items() if value in present}
    if not labels:
        raise ValueError(f"none of the {layer_by} values have rows to draw")
    if show not in labels:
        show = next(iter(labels))
    if count_column is None:
        sparse = pd.Series(False, index=drawn.index)
    else:
        sparse = drawn[count_column] < min_count
    scaled = drawn.loc[~sparse] if (~sparse).any() else drawn
    vmin, vmax = scaled[column].min(), scaled[column].max()
    if sparse.any():
        caption = f"{caption} (grey: fewer than {min_count} {count_label})"

    basemap = basemap_parameters()
    period_map = folium.Map(tiles=None, control_scale=True)
    folium.TileLayer(
        basemap["tiles"], attr=basemap.get("attr"), overlay=True, control=False
    ).add_to(period_map)

    for value, name in labels.items():
        layer = folium.FeatureGroup(name=name, overlay=False, show=value == show)
        in_layer = drawn.loc[drawn[layer_by] == value]
        if shapes is not None:
            lines = shapes.loc[shapes["pattern_id"].isin(set(in_layer["pattern_id"]))]
            if not lines.empty:
                lines.explore(m=layer, color=ROUTE_COLOUR, tooltip=["pattern_id"])
        thin = sparse.loc[in_layer.index]
        if thin.any():
            style = {
                **explore_kwds.get("style_kwds", {}),
                "color": SPARSE_COLOUR,
                "fillColor": SPARSE_COLOUR,
            }
            if in_layer.geom_type.str.contains("Line").any():
                style["dashArray"] = "6 6"
            in_layer.loc[thin].explore(
                m=layer, legend=False, **{**explore_kwds, "style_kwds": style}
            )
        if (~thin).any():
            # explore pops style_function out of style_kwds, so each call gets
            # its own copy
            style = dict(explore_kwds.get("style_kwds", {}))
            in_layer.loc[~thin].explore(
                m=layer,
                column=column,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                legend=False,
                **{**explore_kwds, "style_kwds": style},
            )
        layer.add_to(period_map)

    colours = matplotlib.colormaps[cmap]
    branca.colormap.LinearColormap(
        [matplotlib.colors.to_hex(colours(x / 255)) for x in range(256)],
        vmin=vmin,
        vmax=vmax,
        caption=caption,
    ).add_to(period_map)
    if len(labels) > 1:
        folium.LayerControl(collapsed=False).add_to(period_map)

    west, south, east, north = drawn.total_bounds
    period_map.fit_bounds([[south, west], [north, east]])
    return period_map


@functools.cache
def basemap_parameters(project: str = GCP_PROJECT) -> dict[str, str]:
    """The basemap arguments for ``GeoDataFrame.explore``.

    CARTO's positron tiles with the project's API key, read from GCP Secret
    Manager (run ``glogin`` first). Without credentials, OpenStreetMap's tiles,
    which need no key (CARTO's no longer load without one), and a warning.
    Spread into the call:
    ``gdf.explore(..., **basemap_parameters())``.
    """
    try:
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        path = client.secret_version_path(project, CARTO_BASEMAPS_SECRET, "latest")
        key = client.access_secret_version(name=path).payload.data.decode().strip()
    except Exception as error:  # no credentials, no access, or no package
        warnings.warn(
            f"could not read the CARTO key ({type(error).__name__}); "
            "using OpenStreetMap tiles instead",
            stacklevel=2,
        )
        return {"tiles": "OpenStreetMap"}
    return {"tiles": f"{CARTO_POSITRON_URL}?key={key}", "attr": CARTO_ATTRIBUTION}
