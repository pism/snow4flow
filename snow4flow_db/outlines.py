"""
Glacier outlines for the viewer.

The RGI outlines of the Snow4Flow glaciers come as large vector files in
geographic coordinates (hundreds of MB, mostly vertices far finer than a map
needs). :func:`import_outlines` turns one into a small local file in the map
projection, kept beside the catalog; :class:`Outlines` holds those in memory and
answers bounding-box queries in milliseconds.

Two sets are known: ``complexes`` (RGI ``-C-`` glacier complexes) and
``glaciers`` (RGI ``-G-`` individual glaciers).
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from snow4flow_db.catalog import default_db_path
from snow4flow_db.drivers import carra2

logger = logging.getLogger(__name__)

#: Outline sets and what the viewer calls them.
KINDS = {"complexes": "Glacier complexes (-C-)", "glaciers": "Glaciers (-G-)"}

#: Attributes kept on each outline, when the source has them.
COLUMNS = ("rgi_id", "glac_name", "area_km2", "rgi_id_c")

#: Levels of detail written on import: vertices closer than this to the simplified line are
#: dropped, metres. The first is the finest the viewer ever shows.
TOLERANCES = (15.0, 50.0, 150.0, 500.0, 1500.0, 5000.0)

#: A view is drawn with the coarsest level no coarser than its width divided by this.
VIEW_DETAIL = 1000


def outlines_dir(db: str | Path | None = None) -> Path:
    """
    Return the folder that holds the imported outlines.

    Parameters
    ----------
    db : str or pathlib.Path, optional
        Catalog file; the default location if omitted.

    Returns
    -------
    pathlib.Path
        ``outlines`` beside the catalog file.
    """
    return (Path(db).expanduser() if db else default_db_path()).parent / "outlines"


def import_outlines(kind: str, source: str | Path, directory: str | Path) -> dict[str, Any]:
    """
    Convert an outline file for the viewer.

    The outlines are reprojected to the map projection, flattened to two
    dimensions and written with only the attributes in :data:`COLUMNS`, once per
    level of detail in :data:`TOLERANCES`; outlines smaller than a level's
    tolerance are left out of it. The source is not changed. Simplifying the
    full-resolution RGI complexes takes a couple of minutes.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`.
    source : str or pathlib.Path
        Vector file readable by GDAL, with an ``rgi_id`` column.
    directory : str or pathlib.Path
        Folder to write ``<kind>.gpkg`` into; see :func:`outlines_dir`.

    Returns
    -------
    dict
        ``path``, ``features`` (at the finest level) and ``size`` (bytes) of the file written.
    """
    import pyogrio  # pylint: disable=import-outside-toplevel
    import shapely  # pylint: disable=import-outside-toplevel

    if kind not in KINDS:
        raise ValueError(f"unknown outline set {kind!r}; choose from {', '.join(KINDS)}")
    fields = list(pyogrio.read_info(source)["fields"])
    if "rgi_id" not in fields:
        raise ValueError(f"{source} has no rgi_id column")
    frame = pyogrio.read_dataframe(source, columns=[c for c in COLUMNS if c in fields], use_arrow=False)
    frame = frame.to_crs(carra2.PROJ)
    geometry = shapely.force_2d(frame.geometry.values)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{kind}.gpkg"
    part = directory / f"{kind}.part.gpkg"
    part.unlink(missing_ok=True)
    features = None
    for tolerance in TOLERANCES:
        # Each level is simplified from the one before, which is far quicker than from the original.
        # Plain Douglas-Peucker: the topology-preserving variant takes hours on the largest complexes.
        geometry = shapely.simplify(geometry, tolerance, preserve_topology=False)
        bounds = shapely.bounds(geometry)
        keep = ~shapely.is_empty(geometry) & (
            ((bounds[:, 2] - bounds[:, 0]) > tolerance) | ((bounds[:, 3] - bounds[:, 1]) > tolerance)
        )
        level = frame[keep].set_geometry(geometry[keep], crs=frame.crs)
        pyogrio.write_dataframe(level, part, layer=_layer(tolerance), driver="GPKG", append=part.exists())
        features = len(level) if features is None else features
        logger.info("%s at %g m: %d outlines, %d vertices", kind, tolerance, len(level), _vertices(level))
    part.replace(path)
    return {"path": path, "features": features, "size": path.stat().st_size}


def _layer(tolerance: float) -> str:
    """
    Name the layer that holds one level of detail.

    Parameters
    ----------
    tolerance : float
        Simplification tolerance, metres.

    Returns
    -------
    str
        The layer name.
    """
    return f"t{tolerance:g}"


def _vertices(frame: Any) -> int:
    """
    Count the vertices of a frame's geometries.

    Parameters
    ----------
    frame : geopandas.GeoDataFrame
        Any frame.

    Returns
    -------
    int
        The number of vertices.
    """
    import shapely  # pylint: disable=import-outside-toplevel

    return int(shapely.get_num_coordinates(frame.geometry.values).sum())


class Outlines:
    """
    Imported outlines, read once per level of detail and kept in memory.

    Parameters
    ----------
    directory : str or pathlib.Path
        Folder written by :func:`import_outlines`.
    """

    def __init__(self, directory: str | Path):
        """
        Remember where the outlines are; nothing is read yet.

        Parameters
        ----------
        directory : str or pathlib.Path
            Folder written by :func:`import_outlines`.
        """
        self.directory = Path(directory)
        self._frames: dict[tuple[str, float], tuple[int, Any]] = {}
        self._lock = threading.Lock()

    def available(self) -> list[dict[str, str]]:
        """
        List the outline sets that have been imported.

        Returns
        -------
        list of dict
            ``kind`` and ``label`` of each, in the order of :data:`KINDS`.
        """
        return [{"kind": k, "label": label} for k, label in KINDS.items() if (self.directory / f"{k}.gpkg").exists()]

    def _frame(self, kind: str, tolerance: float) -> Any:
        """
        Return one level of an outline set, loading it if it is new or was re-imported.

        Parameters
        ----------
        kind : str
            One of :data:`KINDS`.
        tolerance : float
            One of :data:`TOLERANCES`.

        Returns
        -------
        geopandas.GeoDataFrame
            The outlines in the map projection.
        """
        import pyogrio  # pylint: disable=import-outside-toplevel

        if kind not in KINDS:
            raise ValueError(f"unknown outline set {kind!r}; choose from {', '.join(KINDS)}")
        path = self.directory / f"{kind}.gpkg"
        if not path.exists():
            raise FileNotFoundError(f"no {kind} outlines; import them with `s4f-db outlines {kind} FILE`")
        stamp = path.stat().st_mtime_ns
        with self._lock:
            held = self._frames.get((kind, tolerance))
            if held is None or held[0] != stamp:
                frame = pyogrio.read_dataframe(path, layer=_layer(tolerance), use_arrow=False)
                frame.sindex  # pylint: disable=pointless-statement  # build the spatial index now
                self._frames[kind, tolerance] = held = (stamp, frame)
                logger.info("loaded %d %s outlines at %g m", len(frame), kind, tolerance)
        return held[1]

    def select(self, kind: str, bbox: tuple[float, float, float, float], crs: str | None = None) -> dict[str, Any]:
        """
        Return the outlines that touch a bounding box.

        They come from the level of detail that suits the width of the box, so a
        wide view gets few vertices and a close one gets the detail. Only the part
        of each outline inside the box is returned, as lines: one complex can
        have a million vertices.

        Parameters
        ----------
        kind : str
            One of :data:`KINDS`.
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` in ``crs``.
        crs : str, optional
            Projection of the box and of the result; CARRA2's by default.

        Returns
        -------
        dict
            A GeoJSON feature collection of lines in ``crs``, with
            the ``tolerance`` of the level it was taken from.
        """
        import numpy as np  # pylint: disable=import-outside-toplevel
        import shapely  # pylint: disable=import-outside-toplevel

        if crs is not None:
            from pyproj import Transformer  # pylint: disable=import-outside-toplevel

            bbox = Transformer.from_crs(crs, carra2.PROJ, always_xy=True).transform_bounds(*bbox, densify_pts=21)
            to_view = Transformer.from_crs(carra2.PROJ, crs, always_xy=True)
        wanted = (bbox[2] - bbox[0]) / VIEW_DETAIL
        tolerance = max((t for t in TOLERANCES if t <= wanted), default=TOLERANCES[0])
        frame = self._frame(kind, tolerance)
        chosen = frame.iloc[frame.sindex.query(_box(bbox))]
        lines = shapely.clip_by_rect(shapely.boundary(chosen.geometry.values), *bbox)
        if crs is not None:
            lines = shapely.transform(lines, lambda xy: np.column_stack(to_view.transform(xy[:, 0], xy[:, 1])))
        lines = shapely.transform(lines, np.round)  # whole metres
        features = []
        columns = [c for c in COLUMNS if c in chosen.columns]
        for line, row in zip(lines, chosen[columns].itertuples(index=False)):
            if line is None or line.is_empty:
                continue
            # NaN is not JSON, and is the one value that differs from itself.
            properties = {
                c: (None if v != v else v) for c, v in zip(columns, row)  # pylint: disable=comparison-with-itself
            }
            features.append(
                {"type": "Feature", "properties": properties, "geometry": json.loads(shapely.to_geojson(line))}
            )
        return {"type": "FeatureCollection", "features": features, "tolerance": tolerance}


def _box(bbox: tuple[float, float, float, float]) -> Any:
    """
    Make a rectangle from its bounds.

    Parameters
    ----------
    bbox : tuple of float
        ``xmin, ymin, xmax, ymax``.

    Returns
    -------
    shapely.Polygon
        The rectangle.
    """
    import shapely  # pylint: disable=import-outside-toplevel

    return shapely.box(*bbox)
