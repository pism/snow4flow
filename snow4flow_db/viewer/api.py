"""
Web service behind the viewer.

The whole-Arctic map is drawn in CARRA2's own projection, where an image is a
crop of the native grid; regional maps are drawn in the projection the
simulations of that region use, and the field is warped into it per image. Only the storage chunks a view touches
are read, and they are kept in memory, so panning, zooming and stepping to a
neighbouring day mostly re-crop what is already there.

Notes
-----
The endpoints:

``/api/catalog``
    Layers (CARRA2 variable x frequency; planning rasters per region and product; ITS_LIVE speeds),
    their levels and time span, the grid.
``/api/field``
    The time step actually shown for a date, and its value range.
``/api/render``
    PNG of a field for a bounding box (accepts OpenLayers' WMS-style parameters). With
    ``hillshade=<vertical exaggeration>``, heights (surface, bed, glacier surface) are drawn as a shaded relief;
    with ``relief=<vertical exaggeration>``, only their shading is drawn, in greys, to be multiplied over other layers.
``/api/point``
    Time series at a point.
``/api/outlines``
    Glacier complex or glacier outlines in a bounding box, as GeoJSON in the map projection.
``/api/flow``
    ITS_LIVE velocity vectors over a bounding box, along the map's axes, for flow lines.
``/api/heights``
    A static raster over a bounding box as numbers: the terrain of the 3-D view.
``/api/colorbar``
    PNG strip of a colour map, for the legend.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import warnings
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, cast

import numpy as np
import pandas as pd
import xarray as xr
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers import carra2, s4f_planning
from snow4flow_db.outlines import Outlines, outlines_dir
from snow4flow_db.viewer import rasters
from snow4flow_db.viewer.rasters import NotAvailable, Rasters

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"

#: Storage chunks kept in memory. One is about forty days of a 319 x 319 cell tile, 17 MB; the
#: whole grid at one time is 81 of them.
CACHE_SIZE = int(os.environ.get("S4F_VIEWER_CACHE", "160"))

#: Lazily opened variables kept.
OPEN_SIZE = 12

#: How far the shown time step may be from the requested date.
TOLERANCE = {"daily": pd.Timedelta(hours=36), "monthly": pd.Timedelta(days=20)}

#: Largest image side served, pixels.
MAX_PIXELS = 4096

#: Where the light of a shaded relief comes from: the north-west, 45 degrees up, as on most maps.
SUN_AZIMUTH = 315.0
SUN_ALTITUDE = 45.0

#: Brightness kept by a slope in full shadow, as a fraction of its colour.
SHADE_FLOOR = 0.4

#: Static rasters of heights, which ``hillshade`` in ``/api/render`` shades.
ELEVATIONS = ("surface", "bed", "surface_clipped")

#: Largest side of a velocity field sent for the flow lines, pixels.
MAX_FLOW_PIXELS = 512

#: Projections a map may be drawn in besides CARRA2's own: the ones the regional simulations
#: use. Fields stay on the CARRA2 grid and are warped into these when drawn.
VIEW_CRS = ("EPSG:5936", "EPSG:3413")

#: Name of CARRA2's own projection in requests.
NATIVE = "CARRA2"

#: Default colour map per variable; anything else gets ``viridis``.
COLORMAPS = {
    "t": "RdYlBu_r",
    "t2m": "RdYlBu_r",
    "z": "viridis",
    "orog": "terrain",
    "tp": "Blues",
    "tsnowp": "Blues",
    "sd": "PuBu",
    "sde": "PuBu",
    "sitd": "PuBu",
    "ssr": "inferno",
    "ssrd": "inferno",
}


def _proj4(crs: str) -> str:
    """
    Return the PROJ string of a projection, for the map page.

    Parameters
    ----------
    crs : str
        Anything pyproj understands.

    Returns
    -------
    str
        The PROJ string.
    """
    from pyproj import CRS  # pylint: disable=import-outside-toplevel

    with warnings.catch_warnings():  # pyproj warns that a PROJ string says less than the full definition
        warnings.simplefilter("ignore")
        return CRS.from_user_input(crs).to_proj4()


def _chunk_around(sizes: tuple[int, ...], first: int, last: int) -> tuple[int, int]:
    """
    Widen an index range to the chunk boundaries around it.

    Parameters
    ----------
    sizes : tuple of int
        Chunk sizes along an axis.
    first, last : int
        Indices to cover, inclusive.

    Returns
    -------
    tuple of int
        Start and stop of the chunks covering them.
    """
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return int(edges[edges <= first].max()), int(edges[edges > last].min())


def _tiles(sizes: tuple[int, ...], first: int, last: int) -> list[tuple[int, int]]:
    """
    List the chunks covering an index range.

    Parameters
    ----------
    sizes : tuple of int
        Chunk sizes along an axis.
    first, last : int
        Indices to cover, inclusive.

    Returns
    -------
    list of tuple
        ``(start, stop)`` of each chunk, in order.
    """
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > first and a <= last]


@lru_cache(maxsize=None)
def _to_native(crs: str | None) -> Any:
    """
    Return the transformation from a view projection to the CARRA2 grid's.

    Parameters
    ----------
    crs : str or None
        ``"CARRA2"`` (or None) or one of :data:`VIEW_CRS`.

    Returns
    -------
    pyproj.Transformer or None
        None when the view is in CARRA2's own projection.
    """
    from pyproj import Transformer  # pylint: disable=import-outside-toplevel

    if crs in (None, "", NATIVE):
        return None
    if crs not in VIEW_CRS:
        raise ValueError(f"unknown projection {crs!r}; choose from {', '.join((NATIVE, *VIEW_CRS))}")
    return Transformer.from_crs(crs, carra2.PROJ, always_xy=True)


def native_box(
    bbox: tuple[float, float, float, float] | None, crs: str | None
) -> tuple[float, float, float, float] | None:
    """
    Return the box on the CARRA2 grid that covers a box in a view projection.

    Parameters
    ----------
    bbox : tuple of float or None
        ``xmin, ymin, xmax, ymax`` in ``crs``.
    crs : str or None
        ``"CARRA2"`` (or None) or one of :data:`VIEW_CRS`.

    Returns
    -------
    tuple of float or None
        ``xmin, ymin, xmax, ymax`` in CARRA2's projection; None for no box.
    """
    transformer = _to_native(crs)
    if bbox is None or transformer is None:
        return bbox
    return transformer.transform_bounds(*bbox, densify_pts=21)


def fitted_range(values: np.ndarray, signed: bool = False) -> tuple[float, float]:
    """
    Return the value range to colour a field with.

    Parameters
    ----------
    values : numpy.ndarray
        The values in view.
    signed : bool, default False
        Centre the range on zero, for fields coloured around it.

    Returns
    -------
    tuple of float
        The 2nd and 98th percentile of the finite values.
    """
    finite = values[np.isfinite(values)]
    vmin, vmax = np.percentile(finite, [2, 98]) if finite.size else (0.0, 1.0)
    if signed:
        vmax = max(abs(vmin), abs(vmax))
        vmin = -vmax
    return float(vmin), float(vmax if vmax > vmin else vmin + 1.0)


def named_colormap(name: str) -> Any:
    """
    Look up a colour map by name.

    Parameters
    ----------
    name : str
        A matplotlib name, or one of the glaciology maps of ``cmglaciology``
        (``"cmg.speed"``, ...), which are registered on first use.

    Returns
    -------
    matplotlib.colors.Colormap
        The colour map.

    Raises
    ------
    ValueError
        If there is no colour map of that name.
    """
    import matplotlib  # pylint: disable=import-outside-toplevel

    if name == "white":  # one colour whatever the value: for layers that only mark where something is
        from matplotlib.colors import ListedColormap  # pylint: disable=import-outside-toplevel

        return ListedColormap(["white"], name="white")
    if name.startswith("cmg."):
        import cmglaciology.cm  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    try:
        return matplotlib.colormaps[name]
    except KeyError:
        raise ValueError(f"unknown colour map {name!r}") from None


def _slope(values: np.ndarray, axis: int) -> np.ndarray:
    """
    Differentiate along an axis, one-sided where a neighbour is missing.

    Parameters
    ----------
    values : numpy.ndarray
        Values; NaN where there are none.
    axis : int
        Axis to differentiate along.

    Returns
    -------
    numpy.ndarray
        Change per pixel; NaN where both neighbours are missing.
    """
    padded = np.moveaxis(
        np.pad(values, [(1, 1) if a == axis else (0, 0) for a in range(values.ndim)], constant_values=np.nan), axis, 0
    )
    centre = padded[1:-1]
    forward, backward = padded[2:] - centre, centre - padded[:-2]
    both = (forward + backward) / 2
    slope = np.where(np.isfinite(both), both, np.where(np.isfinite(forward), forward, backward))
    return np.moveaxis(slope, 0, axis)


def hillshade(
    heights: np.ndarray,
    spacing: tuple[float, float],
    z_factor: float = 1.0,
    azimuth: float = SUN_AZIMUTH,
    altitude: float = SUN_ALTITUDE,
) -> np.ndarray:
    """
    Shade a grid of heights as lit by a distant sun, as a shaded relief map does.

    Parameters
    ----------
    heights : numpy.ndarray
        ``(height, width)`` heights, top (northern) row first; NaN where there are none.
    spacing : tuple of float
        Pixel size ``(dx, dy)`` in the units of the heights.
    z_factor : float, optional
        Vertical exaggeration of the heights.
    azimuth : float, optional
        Direction the light comes from, degrees clockwise from north.
    altitude : float, optional
        Height of the sun above the horizon, degrees.

    Returns
    -------
    numpy.ndarray
        Brightness factors, 1 on flat ground: below 1 on slopes turned away from the sun,
        above it on slopes facing it; 1 where the slope is unknown.
    """
    dx, dy = spacing
    rows, columns = (_slope(heights.astype(float) * z_factor, axis) for axis in (0, 1))
    east, north = columns / dx, -rows / dy  # rows run southward
    az, alt = np.radians(azimuth), np.radians(altitude)
    lit = (np.sin(alt) - east * np.sin(az) * np.cos(alt) - north * np.cos(az) * np.cos(alt)) / np.sqrt(
        1.0 + east**2 + north**2
    )
    # Relative to flat ground, with a floor so that slopes in shadow keep some of their colour.
    shade = SHADE_FLOOR + (1.0 - SHADE_FLOOR) * np.clip(lit, 0.0, None) / np.sin(alt)
    return np.where(np.isfinite(shade), shade, 1.0)


def to_png(
    values: np.ndarray,
    visible: np.ndarray,
    vmin: float,
    vmax: float,
    colormap: str,
    shade: np.ndarray | None = None,
) -> bytes:
    """
    Colour an image of values.

    Parameters
    ----------
    values : numpy.ndarray
        ``(height, width)`` values, top row first.
    visible : numpy.ndarray
        Boolean, same shape: the pixels to draw; the rest are transparent.
    vmin, vmax : float
        Values at the ends of the colour map.
    colormap : str
        Matplotlib colour map name.
    shade : numpy.ndarray, optional
        Same shape: brightness factors the colours are multiplied by (see :func:`hillshade`).

    Returns
    -------
    bytes
        A PNG.
    """
    from PIL import Image  # pylint: disable=import-outside-toplevel

    rgba = named_colormap(colormap)((values - vmin) / (vmax - vmin), bytes=True)
    if shade is not None:
        rgba[..., :3] = np.clip(rgba[..., :3] * shade[..., None], 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(visible, 255, 0)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def relief_png(shade: np.ndarray, visible: np.ndarray) -> bytes:
    """
    Draw a shaded relief in greys, to be laid over other layers with a multiply blend.

    Parameters
    ----------
    shade : numpy.ndarray
        ``(height, width)`` brightness factors from :func:`hillshade`, 1 on flat ground.
    visible : numpy.ndarray
        Boolean, same shape: the pixels to draw; the rest are transparent.

    Returns
    -------
    bytes
        A PNG: white on flat ground and slopes facing the sun, which multiply leaves unchanged;
        darker grey on slopes turned away from it.
    """
    from PIL import Image  # pylint: disable=import-outside-toplevel

    grey = np.rint(np.clip(shade, 0.0, 1.0) * 255).astype(np.uint8)  # rounded: flat ground is exactly white
    rgba = np.empty(shade.shape + (4,), np.uint8)
    rgba[..., :3] = grey[..., None]
    rgba[..., 3] = np.where(visible, 255, 0)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


class Viewer:
    """
    Reads and renders catalogued fields.

    Parameters
    ----------
    db : str or pathlib.Path, optional
        Catalog file; the default location if omitted.
    """

    def __init__(self, db: str | Path | None = None):
        """
        Set up the readers and the caches; no file is opened yet.

        Parameters
        ----------
        db : str or pathlib.Path, optional
            Catalog file; the default location if omitted.
        """
        self.db = db
        self.outlines = Outlines(outlines_dir(db))
        self.rasters = Rasters(db)
        self._tiles: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._opened: OrderedDict[tuple, xr.DataArray] = OrderedDict()
        self._lock = threading.Lock()
        self._reading = threading.Lock()

    # -- catalog -------------------------------------------------------------

    def _assets(self, **filters: Any) -> list[dict[str, Any]]:
        """
        Query the catalog for CARRA2 files that are not tied to a region.

        Parameters
        ----------
        **filters
            Passed to :meth:`Catalog.select_assets`.

        Returns
        -------
        list of dict
            Asset records. With a ``variable`` filter, only those on the grid
            most of that variable's files share.
        """
        # A connection per call: sqlite connections must not cross threads.
        with Catalog(self.db, readonly=True) as catalog:
            assets = catalog.select_assets(dataset=carra2.NAME, **filters)
        if not assets or "variable" not in filters:
            # Without a variable this is the list of everything on offer. The snow and
            # runoff fields come on a slightly larger grid than the rest and belong in it.
            return assets
        shapes = [a["grid_shape"] for a in assets]
        common = max(set(shapes), key=shapes.count)
        return [a for a in assets if a["grid_shape"] == common]

    def catalog(self) -> dict[str, Any]:
        """
        Describe what can be shown.

        Returns
        -------
        dict
            ``layers`` (one per frequency and variable), the grid's ``proj`` string
            and ``extent`` (outer cell edges), the imported ``outlines`` and the regional
            ``views`` (projection name to PROJ string).
        """
        with Catalog(self.db, readonly=True) as catalog:
            described = {(v["name"], v["level_type"]): v for v in catalog.variables(carra2.NAME)}
        layers: dict[tuple, dict[str, Any]] = {}
        assets = self._assets()
        for asset in assets:
            for name in asset["variables"]:
                key = (asset["frequency"], name, asset["level_type"])
                info = described.get((name, asset["level_type"]), {})
                layer = layers.setdefault(
                    key,
                    {
                        "id": ":".join(key),
                        "dataset": carra2.NAME,
                        "frequency": asset["frequency"],
                        "variable": name,
                        "level_type": asset["level_type"],
                        "source_name": info.get("source_name"),
                        "long_name": info.get("long_name") or name,
                        "units": info.get("units"),
                        "colormap": COLORMAPS.get(name, "viridis"),
                        "levels": set(),
                        "years": set(),
                        "time_start": asset["time_start"],
                        "time_end": asset["time_end"],
                    },
                )
                layer["levels"].update(asset["levels"] or [])
                if asset["year"] is not None:
                    layer["years"].add(asset["year"])
                layer["time_start"] = min(layer["time_start"] or "", asset["time_start"] or "") or None
                layer["time_end"] = max(layer["time_end"] or "", asset["time_end"] or "") or None
        order = {"daily": 0, "monthly": 1, "static": 2}
        out = []
        for key in sorted(layers, key=lambda k: (order.get(k[0], 3), k[2], k[1])):
            layer = layers[key]
            layer["levels"] = sorted(layer["levels"], reverse=True)
            layer["years"] = sorted(layer["years"])
            out.append(layer)
        extent = None
        if assets:
            full = f"{carra2.GRID_SIZE}x{carra2.GRID_SIZE}"
            x, y = self._axes(next((a for a in assets if a["grid_shape"] == full), assets[0]))
            half = carra2.GRID_SPACING / 2
            extent = [float(x[0] - half), float(y[0] - half), float(x[-1] + half), float(y[-1] + half)]
        return {
            "layers": out + self.rasters.layers(),
            "proj": carra2.PROJ,
            "extent": extent,
            "spacing": carra2.GRID_SPACING,
            "outlines": self.outlines.available(),
            "views": {crs: _proj4(crs) for crs in VIEW_CRS},
        }

    @staticmethod
    def _axes(asset: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the projected axes of a file's grid.

        Parameters
        ----------
        asset : dict
            An asset record.

        Returns
        -------
        tuple of numpy.ndarray
            ``x`` and ``y``, metres.
        """
        if asset["grid_shape"] == f"{carra2.GRID_SIZE}x{carra2.GRID_SIZE}":
            # The full grid is known; opening a file on a busy share just for its axes costs seconds.
            axis = carra2.GRID_ORIGIN + carra2.GRID_SPACING * np.arange(carra2.GRID_SIZE)
            return axis, axis
        ds = carra2.open_assets([asset])
        return ds["x"].values, ds["y"].values

    # -- fields --------------------------------------------------------------

    def _dataarray(self, frequency: str, variable: str, start: pd.Timestamp, end: pd.Timestamp) -> xr.DataArray:
        """
        Open a variable lazily over a time window.

        Opening a multi-gigabyte file on a network share takes seconds, so
        opened variables are kept and reused.

        Parameters
        ----------
        frequency : str
            ``"daily"``, ``"monthly"`` or ``"static"``.
        variable : str
            Variable name as in the files.
        start, end : pandas.Timestamp
            Window; ignored for static fields.

        Returns
        -------
        xarray.DataArray
            Dask-backed.
        """
        window = None if frequency == "static" else (start.isoformat(), end.isoformat())
        assets = self._assets(variable=variable, frequency=frequency, time=window)
        assets = [a for a in assets if variable in a["variables"]]
        if not assets:
            raise NotAvailable(f"no {frequency} {variable} files cover {start.date()} to {end.date()}")
        key = (variable, *sorted(a["path"] for a in assets))
        with self._lock:
            if key in self._opened:
                self._opened.move_to_end(key)
                return self._opened[key]
        da = carra2.open_assets(assets, [variable])[variable]
        with self._lock:
            self._opened[key] = da
            while len(self._opened) > OPEN_SIZE:
                self._opened.popitem(last=False)
        return da

    def field(
        self,
        frequency: str,
        variable: str,
        date: str | None,
        level: float | None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        """
        Read the part of one field that covers a bounding box.

        The files are read a storage chunk at a time, and only the chunks the
        box touches. A chunk holds some forty days (or three months) of a
        319 x 319 cell tile; all of it is kept, so neighbouring time steps of
        an area already seen cost nothing.

        Parameters
        ----------
        frequency : str
            ``"daily"``, ``"monthly"`` or ``"static"``.
        variable : str
            Variable name as in the files.
        date : str or None
            ISO date; the nearest time step within the frequency's tolerance is used.
        level : float or None
            Pressure level, hPa, for pressure-level variables.
        bbox : tuple of float, optional
            ``xmin, ymin, xmax, ymax`` in the map projection; the whole grid by default.

        Returns
        -------
        dict
            ``values`` (2-D, ``y`` ascending) over the chunks touched, their ``x`` and ``y``,
            ``time`` (ISO, of the step shown; None for a static field) and ``units``.
        """
        wanted = pd.Timestamp(date) if date else pd.Timestamp("2000-01-01")
        tolerance = TOLERANCE.get(frequency, pd.Timedelta(0))
        da = self._dataarray(frequency, variable, wanted - tolerance, wanted + tolerance)
        if "pressure_level" in da.dims:
            if level is None or level not in da["pressure_level"].values:
                have = ", ".join(f"{p:g}" for p in da["pressure_level"].values)
                raise NotAvailable(f"{variable} has no level {level}; levels on {wanted.date()}: {have}")
            da = da.sel(pressure_level=level)

        shown, steps, offset = None, slice(None), None
        if "time" in da.dims:
            times = da.indexes["time"]
            index = int(times.get_indexer([wanted], method="nearest")[0])
            shown = times[index]
            if abs(shown - wanted) > tolerance:
                raise NotAvailable(f"no {frequency} {variable} within {tolerance} of {wanted.date()}")
            first, last = _chunk_around(da.chunks[da.get_axis_num("time")], index, index)
            steps, offset = slice(first, last), index - first

        x, y = da["x"].values, da["y"].values
        xmin, ymin, xmax, ymax = bbox or (x[0], y[0], x[-1], y[-1])
        half = abs(x[1] - x[0]) / 2
        columns = np.flatnonzero((x >= xmin - half) & (x <= xmax + half))
        rows = np.flatnonzero((y >= ymin - half) & (y <= ymax + half))
        if not columns.size or not rows.size:  # the box misses the grid: nothing to draw
            return {"values": np.full((1, 1), np.nan, "float32"), "x": x[:1], "y": y[:1], "time": None, "units": None}
        y_tiles = _tiles(da.chunks[da.get_axis_num("y")], rows[0], rows[-1])
        x_tiles = _tiles(da.chunks[da.get_axis_num("x")], columns[0], columns[-1])

        # A chunk is named by what it holds, not by the step asked for: every day in it finds it again.
        begins = times[steps.start].isoformat() if shown is not None else None
        stamp = (frequency, variable, level, begins, (steps.stop - steps.start) if shown is not None else None)
        with (
            self._reading
        ):  # HDF5 reads one thing at a time anyway; this also keeps two requests from reading the same tile
            keys = {(ty, tx): (*stamp, *ty, *tx) for ty in y_tiles for tx in x_tiles}
            missing = [(ty, tx) for (ty, tx), key in keys.items() if key not in self._tiles]
            if missing:
                parts = [
                    da.isel({"time": steps} if offset is not None else {}).isel(y=slice(*ty), x=slice(*tx)).data
                    for ty, tx in missing
                ]
                import dask  # pylint: disable=import-outside-toplevel

                for (ty, tx), block in zip(missing, dask.compute(*parts)):
                    self._tiles[keys[(ty, tx)]] = np.asarray(block, dtype="float32")
            for key in keys.values():
                self._tiles.move_to_end(key)
            pick = (lambda block: block[offset]) if offset is not None else (lambda block: block)
            values = np.block([[pick(self._tiles[keys[(ty, tx)]]) for tx in x_tiles] for ty in y_tiles])
            while len(self._tiles) > CACHE_SIZE:
                self._tiles.popitem(last=False)
        return {
            "values": values,
            "x": x[x_tiles[0][0] : x_tiles[-1][1]],
            "y": y[y_tiles[0][0] : y_tiles[-1][1]],
            "time": shown.isoformat() if shown is not None else None,
            "units": da.attrs.get("units"),
        }

    @staticmethod
    def value_range(
        field: dict[str, Any], bbox: tuple[float, float, float, float] | None = None
    ) -> tuple[float, float]:
        """
        Return the value range to colour a field with.

        Parameters
        ----------
        field : dict
            Output of :meth:`field`.
        bbox : tuple of float, optional
            Only consider the cells inside this box.

        Returns
        -------
        tuple of float
            The 2nd and 98th percentile of the values.
        """
        values = field["values"]
        if bbox is not None:
            inside_x = (field["x"] >= bbox[0]) & (field["x"] <= bbox[2])
            inside_y = (field["y"] >= bbox[1]) & (field["y"] <= bbox[3])
            if inside_x.any() and inside_y.any():
                values = values[np.ix_(inside_y, inside_x)]
        return fitted_range(values)

    def render(
        self,
        field: dict[str, Any],
        bbox: tuple[float, float, float, float],
        width: int,
        height: int,
        vmin: float,
        vmax: float,
        colormap: str,
        crs: str | None = None,
    ) -> bytes:
        """
        Draw a field over a bounding box.

        Parameters
        ----------
        field : dict
            Output of :meth:`field`.
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` in ``crs``.
        width, height : int
            Image size, pixels.
        vmin, vmax : float
            Values at the ends of the colour map.
        colormap : str
            Matplotlib colour map name.
        crs : str, optional
            Projection of the image: CARRA2's own by default, or one of :data:`VIEW_CRS`,
            into which the field is warped by nearest neighbour.

        Returns
        -------
        bytes
            A PNG; transparent outside the grid and where the field has no value.
        """
        x, y, values = field["x"], field["y"], field["values"]
        xmin, ymin, xmax, ymax = bbox
        dx = dy = carra2.GRID_SPACING
        # Coordinates of the pixel centres, top row first.
        px = xmin + (np.arange(width) + 0.5) * (xmax - xmin) / width
        py = ymax - (np.arange(height) + 0.5) * (ymax - ymin) / height
        transformer = _to_native(crs)
        if transformer is None:  # the image is a crop of the grid
            ix = np.rint((px - x[0]) / dx).astype(int)[None, :]
            iy = np.rint((py - y[0]) / dy).astype(int)[:, None]
        else:  # each pixel looks up the cell it falls in
            gx, gy = transformer.transform(*np.meshgrid(px, py))
            ix = np.rint((gx - x[0]) / dx).astype(int)
            iy = np.rint((gy - y[0]) / dy).astype(int)
        inside = (ix >= 0) & (ix < x.size) & (iy >= 0) & (iy < y.size)
        crop = values[np.clip(iy, 0, y.size - 1), np.clip(ix, 0, x.size - 1)]
        return to_png(crop, np.isfinite(crop) & inside, vmin, vmax, colormap)

    def point(
        self,
        frequency: str,
        variable: str,
        x: float,
        y: float,
        level: float | None,
        start: str,
        end: str,
        crs: str | None = None,
    ) -> dict[str, Any]:
        """
        Read the time series of the cell nearest a point.

        Parameters
        ----------
        frequency : str
            ``"daily"`` or ``"monthly"``.
        variable : str
            Variable name as in the files.
        x, y : float
            Point in the map projection, metres.
        level : float or None
            Pressure level, hPa.
        start, end : str
            ISO dates bounding the series.
        crs : str, optional
            Projection ``x`` and ``y`` are in: CARRA2's own by default, or one of :data:`VIEW_CRS`.

        Returns
        -------
        dict
            ``times`` (ISO), ``values``, the cell's ``x``/``y``/``latitude``/``longitude``, and ``units``.
        """
        transformer = _to_native(crs)
        if transformer is not None:
            x, y = transformer.transform(x, y)
        first, last = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59)
        da = self._dataarray(frequency, variable, first, last)
        # The cell's position comes from the projection: the files' 2-D coordinate arrays would be read whole.
        da = da.drop_vars(["latitude", "longitude"], errors="ignore").sel(x=x, y=y, method="nearest")
        if "pressure_level" in da.dims:
            da = da.sel(pressure_level=level)
        if "time" in da.dims:
            da = da.sel(time=slice(first, last))
        da = da.load()
        values = np.atleast_1d(da.values).astype(float)
        times = pd.DatetimeIndex(np.atleast_1d(da["time"].values)) if "time" in da.coords else pd.DatetimeIndex([])
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        longitude, latitude = Transformer.from_crs(carra2.PROJ, "EPSG:4326", always_xy=True).transform(
            float(da["x"]), float(da["y"])
        )
        return {
            "times": [t.isoformat() for t in times],
            "values": [None if not np.isfinite(v) else round(float(v), 4) for v in values],
            "x": float(da["x"]),
            "y": float(da["y"]),
            "latitude": latitude,
            "longitude": longitude,
            "units": da.attrs.get("units"),
        }


def create_app(db: str | Path | None = None) -> Starlette:
    """
    Build the web application.

    Parameters
    ----------
    db : str or pathlib.Path, optional
        Catalog file; the default location if omitted.

    Returns
    -------
    starlette.applications.Starlette
        The application: the API under ``/api`` and the map page at ``/``.
    """
    viewer = Viewer(db)

    def param(request: Request, name: str, default: str | None = None) -> str | None:
        """
        Read a query parameter.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.
        name : str
            Parameter name, lower case; OpenLayers sends its WMS parameters in upper case, so that is tried too.
        default : str, optional
            Value if the parameter is absent.

        Returns
        -------
        str or None
            The value; None if absent and there is no default.
        """
        query = request.query_params
        return query.get(name, query.get(name.upper(), default))

    def required(request: Request, name: str, default: str | None = None) -> str:
        """
        Read a query parameter that must have a value.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.
        name : str
            Parameter name.
        default : str, optional
            Value if the parameter is absent.

        Returns
        -------
        str
            The value.

        Raises
        ------
        ValueError
            If the parameter is absent and there is no default.
        """
        value = param(request, name, default)
        if value is None:
            raise ValueError(f"{name} is required")
        return value

    def selection(request: Request) -> tuple[str, str, str | None, float | None]:
        """
        Read which CARRA2 field a request is about.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        tuple
            Frequency (daily unless given), variable, date and pressure level.
        """
        level = param(request, "level")
        return (
            required(request, "frequency", "daily"),
            # No file holds a variable that was not named: the lookup answers that with a 404.
            cast(str, param(request, "variable")),
            param(request, "date"),
            float(level) if level not in (None, "") else None,
        )

    def guarded(handler: Callable[[Request], Response]) -> Callable[[Request], Response]:
        """
        Turn a handler's errors into JSON responses.

        Parameters
        ----------
        handler : callable
            A request handler.

        Returns
        -------
        callable
            The handler, answering 404 for data that is not there, 400 for a bad request
            and 500 with the message for any other failure.
        """

        def wrapped(request: Request) -> Response:
            """
            Call the handler and report its errors.

            Parameters
            ----------
            request : starlette.requests.Request
                The request.

            Returns
            -------
            starlette.responses.Response
                The handler's response, or the error as JSON.
            """
            try:
                return handler(request)
            except NotAvailable as error:
                return JSONResponse({"error": str(error)}, status_code=404)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                return JSONResponse({"error": f"bad request: {error}"}, status_code=400)
            except Exception as error:  # pylint: disable=broad-exception-caught
                # A file that cannot be read, say: the page shows the message instead of failing to parse the answer.
                logger.exception("%s failed", request.url.path)
                return JSONResponse({"error": f"{type(error).__name__}: {error}"}, status_code=500)

        return wrapped

    def catalog(_: Request) -> Response:
        """
        Serve ``/api/catalog``.

        Parameters
        ----------
        _ : starlette.requests.Request
            The request; not used.

        Returns
        -------
        starlette.responses.Response
            :meth:`Viewer.catalog` as JSON.
        """
        return JSONResponse(viewer.catalog())

    def box(request: Request) -> tuple[float, float, float, float] | None:
        """
        Read the bounding box of a request.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        tuple of float or None
            ``xmin, ymin, xmax, ymax``; None if the request has no ``bbox``.
        """
        text = param(request, "bbox")
        return tuple(float(v) for v in text.split(",")) if text else None  # type: ignore[return-value]

    def view_crs(request: Request) -> str:
        """
        Read the projection of the view.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        str
            The ``crs`` asked for, or CARRA2's PROJ string if none or ``"CARRA2"`` is.
        """
        crs = param(request, "crs")
        _to_native(crs)  # refuses projections that are not on offer
        return carra2.PROJ if crs in (None, "", NATIVE) else crs

    def planning(request: Request) -> dict[str, Any] | None:
        """
        Find the static raster a request is about, if it is about one.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        dict or None
            The asset record; None if the request is about a CARRA2 field.
        """
        dataset = param(request, "dataset")
        if dataset not in (s4f_planning.NAME, rasters.ITS_LIVE, *rasters.MOSAICS):
            return None
        return viewer.rasters.asset(
            param(request, "region"), param(request, "product"), param(request, "variable"), dataset=dataset
        )

    def planning_range(asset: dict[str, Any], bbox: tuple[float, float, float, float], crs: str) -> tuple[float, float]:
        """
        Fit the colour range of a static raster to a view.

        Parameters
        ----------
        asset : dict
            The asset record.
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` in ``crs``.
        crs : str
            Projection of the view.

        Returns
        -------
        tuple of float
            Values at the ends of the colour map.
        """
        # A small image of the view is enough to fit the colours to.
        aspect = (bbox[3] - bbox[1]) / (bbox[2] - bbox[0])
        sample = viewer.rasters.image(asset, bbox, crs, 256, max(1, min(1024, round(256 * aspect))))
        return fitted_range(sample, signed=asset["variables"][0] in rasters.SIGNED)

    def colour_range(request: Request, fit: Callable[[], tuple[float, float]]) -> tuple[float, float]:
        """
        Read the colour range of a request, fitting what it leaves out.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.
        fit : callable
            Returns the range fitted to the view; called unless both ``vmin`` and ``vmax`` are given.

        Returns
        -------
        tuple of float
            Values at the ends of the colour map.
        """
        low, high = param(request, "vmin"), param(request, "vmax")
        if low and high:
            return float(low), float(high)
        fitted = fit()
        return float(low or fitted[0]), float(high or fitted[1])

    def field(request: Request) -> Response:
        """
        Serve ``/api/field``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            The time of the step shown, the fitted colour range and the units, as JSON.
        """
        asset = planning(request)
        if asset is not None:
            bbox = box(request) or tuple(asset["bbox"])
            crs = view_crs(request) if box(request) else asset["crs"]
            vmin, vmax = planning_range(asset, bbox, crs)
            units = next(
                (
                    layer["units"]
                    for layer in viewer.rasters.layers()
                    if (layer["dataset"], layer["variable"])
                    == (asset.get("dataset", s4f_planning.NAME), asset["variables"][0])
                ),
                None,
            )
            return JSONResponse({"time": None, "vmin": vmin, "vmax": vmax, "units": units})
        covered = native_box(box(request), param(request, "crs"))
        entry = viewer.field(*selection(request), covered)
        vmin, vmax = viewer.value_range(entry, covered)
        return JSONResponse({"time": entry["time"], "vmin": vmin, "vmax": vmax, "units": entry["units"]})

    def render(request: Request) -> Response:
        """
        Serve ``/api/render``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            A PNG of the field over the request's bounding box.
        """
        bbox = box(request)
        if bbox is None:
            raise ValueError("bbox is required")
        width = min(int(required(request, "width", "512")), MAX_PIXELS)
        height = min(int(required(request, "height", "512")), MAX_PIXELS)
        asset = planning(request)
        if asset is not None:
            name = asset["variables"][0]
            relief = param(request, "relief")
            if relief:
                if name not in ELEVATIONS:
                    raise ValueError(f"relief needs a layer of heights ({', '.join(ELEVATIONS)}), not {name!r}")
                values = viewer.rasters.image(asset, bbox, view_crs(request), width, height, smooth=True)
                spacing = ((bbox[2] - bbox[0]) / width, (bbox[3] - bbox[1]) / height)
                png = relief_png(hillshade(values, spacing, float(relief)), np.isfinite(values))
                return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})
            z_factor = param(request, "hillshade")
            shaded = bool(z_factor) and name in ELEVATIONS
            # A shaded relief needs smoothly changing slopes where the pixels are finer than the cells.
            values = viewer.rasters.image(asset, bbox, view_crs(request), width, height, smooth=shaded)
            vmin, vmax = colour_range(request, lambda: fitted_range(values, signed=name in rasters.SIGNED))
            colormap = param(request, "colormap") or rasters.COLORMAPS.get(name, "viridis")
            shade = None
            if shaded and z_factor:  # z_factor again, for mypy
                spacing = ((bbox[2] - bbox[0]) / width, (bbox[3] - bbox[1]) / height)
                shade = hillshade(values, spacing, float(z_factor))
            png = to_png(values, np.isfinite(values), vmin, vmax, colormap, shade)
            return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})
        crs = param(request, "crs")
        covered = native_box(bbox, crs)
        entry = viewer.field(*selection(request), covered)
        vmin, vmax = colour_range(request, lambda: viewer.value_range(entry, covered))
        colormap = param(request, "colormap") or COLORMAPS.get(param(request, "variable") or "", "viridis")
        png = viewer.render(entry, bbox, width, height, vmin, vmax, colormap, crs)
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    def point(request: Request) -> Response:
        """
        Serve ``/api/point``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            The time series at the point, or the one value of a static raster, as JSON.
        """
        asset = planning(request)
        if asset is not None:
            found = viewer.rasters.value(
                asset, float(required(request, "x")), float(required(request, "y")), view_crs(request)
            )
            value = None if found["value"] is None else round(found["value"], 4)
            return JSONResponse({"times": [], "values": [value], **{k: found[k] for k in ("latitude", "longitude")}})
        frequency, variable, _, level = selection(request)
        series = viewer.point(
            frequency,
            variable,
            float(required(request, "x")),
            float(required(request, "y")),
            level,
            # A request without ``start`` or ``end`` is answered as before: these go on as they are.
            cast(str, param(request, "start")),
            cast(str, param(request, "end")),
            param(request, "crs"),
        )
        return JSONResponse(series)

    def outlines(request: Request) -> Response:
        """
        Serve ``/api/outlines``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            The outlines in the request's bounding box as GeoJSON; 404 if that set was not imported.
        """
        bbox = tuple(float(v) for v in required(request, "bbox").split(","))
        try:
            crs = param(request, "crs")
            _to_native(crs)  # refuses projections that are not on offer
            view = None if crs in (None, "", NATIVE) else crs
            return JSONResponse(
                viewer.outlines.select(required(request, "kind", "complexes"), bbox, view)  # type: ignore[arg-type]
            )
        except FileNotFoundError as error:
            return JSONResponse({"error": str(error)}, status_code=404)

    def flow(request: Request) -> Response:
        """
        Serve ``/api/flow``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            The ITS_LIVE velocity over a bounding box as JSON: ``width``, ``height``,
            ``bbox``, the components ``u`` and ``v`` along the map's axes (base64 of
            little-endian float32, row by row from the top, NaN off the ice) and
            ``fast``, the speed that only the fastest 2 % of the ice exceeds, m/yr.
        """
        import base64  # pylint: disable=import-outside-toplevel

        bbox = box(request)
        if bbox is None:
            raise ValueError("bbox is required")
        width = min(int(required(request, "width", "256")), MAX_FLOW_PIXELS)
        height = min(int(required(request, "height", "256")), MAX_FLOW_PIXELS)
        u, v = viewer.rasters.flow(bbox, view_crs(request), width, height)
        speed = np.hypot(u, v)
        moving = speed[np.isfinite(speed)]
        return JSONResponse(
            {
                "width": width,
                "height": height,
                "bbox": list(bbox),
                "fast": float(np.percentile(moving, 98)) if moving.size else 0.0,
                "u": base64.b64encode(u.astype("<f4").tobytes()).decode("ascii"),
                "v": base64.b64encode(v.astype("<f4").tobytes()).decode("ascii"),
            },
            headers={"Cache-Control": "max-age=3600"},
        )

    def heights(request: Request) -> Response:
        """
        Serve ``/api/heights``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            A static raster over a bounding box as numbers, for the 3-D view:
            ``width``, ``height``, ``bbox`` and ``values`` (base64 of
            little-endian float32, row by row from the top, NaN where there is
            no value), as JSON.
        """
        import base64  # pylint: disable=import-outside-toplevel

        asset = planning(request)
        bbox = box(request)
        if asset is None or bbox is None:
            raise ValueError("dataset and bbox are required")
        width = min(int(required(request, "width", "256")), MAX_FLOW_PIXELS)
        height = min(int(required(request, "height", "256")), MAX_FLOW_PIXELS)
        values = viewer.rasters.image(asset, bbox, view_crs(request), width, height)
        return JSONResponse(
            {
                "width": width,
                "height": height,
                "bbox": list(bbox),
                "values": base64.b64encode(values.astype("<f4").tobytes()).decode("ascii"),
            },
            headers={"Cache-Control": "max-age=3600"},
        )

    def colorbar(request: Request) -> Response:
        """
        Serve ``/api/colorbar``.

        Parameters
        ----------
        request : starlette.requests.Request
            The request.

        Returns
        -------
        starlette.responses.Response
            A PNG strip of the colour map.
        """
        from PIL import Image  # pylint: disable=import-outside-toplevel

        ramp = named_colormap(required(request, "colormap", "viridis"))(np.linspace(0, 1, 256), bytes=True)
        buffer = io.BytesIO()
        Image.fromarray(np.repeat(ramp[None, :, :], 12, axis=0), "RGBA").save(buffer, "PNG")
        return Response(buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    def index(_: Request) -> Response:
        """
        Serve the map page.

        Parameters
        ----------
        _ : starlette.requests.Request
            The request; not used.

        Returns
        -------
        starlette.responses.Response
            The page.
        """
        return FileResponse(STATIC / "index.html")

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/catalog", guarded(catalog)),
            Route("/api/field", guarded(field)),
            Route("/api/render", guarded(render)),
            Route("/api/point", guarded(point)),
            Route("/api/outlines", guarded(outlines)),
            Route("/api/flow", guarded(flow)),
            Route("/api/heights", guarded(heights)),
            Route("/api/colorbar", guarded(colorbar)),
            Mount("/static", StaticFiles(directory=STATIC)),
        ]
    )
