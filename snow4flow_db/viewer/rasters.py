"""
Static rasters for the viewer: catalogued planning rasters and ITS_LIVE speeds.

Each product is one cloud-optimised GeoTIFF with overviews; the ITS_LIVE ones
are read where they are published, over HTTP, and are not in the catalog. A map image is read
through a warped view of the file laid exactly over the image asked for, so GDAL
picks the overview that suits the zoom and reads only the blocks in view; where
the map is in the file's own projection that is a plain resampled window.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers import s4f_planning

logger = logging.getLogger(__name__)

#: Dataset name of the ITS_LIVE layers.
ITS_LIVE = "its_live"


class Remote(TypedDict):
    """
    Where a set of remote mosaics is and what it holds.

    Attributes
    ----------
    url : str
        Address of a file, with ``{region}`` and ``{field}`` to fill in.
    field : str
        Field shown.
    mask : str
        Field that is 1 where the shown field counts.
    product : str
        Version of the mosaics.
    regions : dict
        RGI region number to the region's name; empty turns the layers off.
    """

    url: str
    field: str
    mask: str
    product: str
    regions: dict[str, str]


#: ITS_LIVE regional mosaics of ice speed (120 m, v2.1), read from AWS: where they are,
#: which version, the land-ice mask that goes with them, and the RGI regions on offer. Empty ``regions`` turns the layers off.
REMOTE: Remote = {
    "url": (
        "https://its-live-data.s3.amazonaws.com/velocity_mosaic/v2.1/static/cog/"
        "ITS_LIVE_velocity_120m_RGI{region}A_0000_V02.1_{field}.tif"
    ),
    "field": "v",  # ice speed
    "mask": "landice",  # 1 over glacier ice; speeds elsewhere are not shown
    "product": "v2.1",
    "regions": {"01": "Alaska", "03": "Arctic Canada North", "07": "Svalbard and Jan Mayen"},
}

#: GDAL settings for reading a COG over HTTP: do not list the bucket, and fetch neighbouring blocks together.
REMOTE_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "VSI_CACHE": "TRUE",
    "GDAL_HTTP_TIMEOUT": "30",
}

#: A remote file that could not be opened is tried again after this long, seconds.
RETRY_AFTER = 300.0

#: Colour map per variable; anything else gets viridis.
COLORMAPS = {
    "surface": "terrain",
    "surface_clipped": "terrain",
    "bed": "terrain",
    "thickness": "viridis",
    "dh": "RdBu",
    "dh_err": "magma",
    "v": "cmg.speed",
    "its_live_v": "cmg.speed",
    "its_live_vx": "RdBu_r",
    "its_live_vy": "RdBu_r",
    "its_live_vx_error": "magma",
    "its_live_vy_error": "magma",
    "land_ice_area_fraction_retreat": "Greys",
    "ftt_mask": "Greys",
    "tillwat": "Blues",
    "carra2_snowfall_1990_2019": "Blues",
    "carra2_precipitation_1990_2019": "Blues",
}

#: Colour range a variable starts with, in its units; anything else is fitted to the view.
RANGES = {"v": (10.0, 1000.0), "its_live_v": (10.0, 1000.0)}

#: Variables coloured around zero.
SIGNED = ("dh", "its_live_vx", "its_live_vy")

#: Variables that are classes, not quantities: never interpolated.
CATEGORICAL = ("land_ice_area_fraction_retreat", "ftt_mask")

#: Variables that are 0 wherever there is nothing to show (no ice): zeros are left clear.
ZERO_IS_EMPTY = ("thickness",)

#: Files kept open, counting each overview level of a file.
OPEN_SIZE = 48


class NotAvailable(LookupError):
    """Raised when the catalog holds nothing for what was asked."""


class Rasters:
    """
    Reads catalogued planning rasters for the map.

    Parameters
    ----------
    db : str or pathlib.Path, optional
        Catalog file; the default location if omitted.
    """

    def __init__(self, db: str | Path | None = None):
        """
        Remember the catalog; no file is opened yet.

        Parameters
        ----------
        db : str or pathlib.Path, optional
            Catalog file; the default location if omitted.
        """
        self.db = db
        self._open: OrderedDict[tuple[str, int | None], Any] = OrderedDict()
        self._remote: dict[str, dict[str, Any]] = {}
        self._failed: dict[str, float] = {}
        self._lock = threading.Lock()  # a GDAL dataset must not be read from two threads at once

    def _assets(self, **filters: Any) -> list[dict[str, Any]]:
        """
        Query the catalog for planning rasters.

        Parameters
        ----------
        **filters
            Passed to :meth:`Catalog.select_assets`.

        Returns
        -------
        list of dict
            Asset records.
        """
        with Catalog(self.db, readonly=True) as catalog:
            return catalog.select_assets(dataset=s4f_planning.NAME, **{"region": "*", **filters})

    def remote_assets(self) -> list[dict[str, Any]]:
        """
        Describe the ITS_LIVE speed mosaics, reading each file's header once.

        Returns
        -------
        list of dict
            Records shaped like catalog assets (``path`` is the URL). A file
            that cannot be reached is left out and tried again later.
        """
        import rasterio  # pylint: disable=import-outside-toplevel

        for region in REMOTE["regions"]:
            if region in self._remote or time.monotonic() - self._failed.get(region, -RETRY_AFTER) < RETRY_AFTER:
                continue
            url = REMOTE["url"].format(region=region, field=REMOTE["field"])
            try:
                with self._lock, rasterio.Env(**REMOTE_OPTIONS):
                    source = self._source({"path": url})
                    left, bottom, right, top = source.bounds
                    self._remote[region] = {
                        "dataset": ITS_LIVE,
                        "path": url,
                        "mask": REMOTE["url"].format(region=region, field=REMOTE["mask"]),
                        "variables": ["v"],
                        "region_key": region,
                        "product": REMOTE["product"],
                        "crs": source.crs.to_string(),
                        "bbox": [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
                    }
            except Exception as error:  # pylint: disable=broad-exception-caught
                self._failed[region] = time.monotonic()
                logger.warning("ITS_LIVE region %s is not available: %s", region, error)
        return [self._remote[region] for region in REMOTE["regions"] if region in self._remote]

    def layers(self) -> list[dict[str, Any]]:
        """
        Describe the planning rasters that can be shown.

        Returns
        -------
        list of dict
            One layer per region, ice-thickness product and variable, shaped
            like the CARRA2 layers of the viewer's catalog, with ``region``,
            ``product``, the file's ``crs``, its ``center`` (longitude, latitude) and the
            colour ``range`` it starts with, if it has one.
        """
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        with Catalog(self.db, readonly=True) as catalog:
            described = {v["name"]: v for v in catalog.variables(s4f_planning.NAME)}
        layers = []
        for asset in self._assets():
            (name,) = asset["variables"]
            info = described.get(name, {})
            xmin, ymin, xmax, ymax = asset["bbox"]
            to_geographic = Transformer.from_crs(asset["crs"], "EPSG:4326", always_xy=True)
            layers.append(
                {
                    "id": ":".join(("planning", asset["region_key"], str(asset["product"]), name)),
                    "dataset": s4f_planning.NAME,
                    "frequency": "static",
                    "variable": name,
                    "level_type": "single",
                    "region": asset["region_key"],
                    "product": asset["product"],
                    "source_name": name,
                    "long_name": info.get("long_name") or name,
                    "units": info.get("units"),
                    "colormap": COLORMAPS.get(name, "viridis"),
                    "range": RANGES.get(name),
                    "levels": [],
                    "years": [],
                    "time_start": None,
                    "time_end": None,
                    "crs": asset["crs"],
                    "center": list(to_geographic.transform((xmin + xmax) / 2, (ymin + ymax) / 2)),
                }
            )
        layers = sorted(layers, key=lambda layer: (layer["region"], layer["product"] or "", layer["variable"]))
        for asset in self.remote_assets():
            xmin, ymin, xmax, ymax = asset["bbox"]
            to_geographic = Transformer.from_crs(asset["crs"], "EPSG:4326", always_xy=True)
            place = REMOTE["regions"][asset["region_key"]]
            layers.append(
                {
                    "id": ":".join((ITS_LIVE, asset["region_key"], "v")),
                    "dataset": ITS_LIVE,
                    "frequency": "static",
                    "variable": "v",
                    "level_type": "single",
                    "region": asset["region_key"],
                    "product": asset["product"],
                    "source_name": "v",
                    "long_name": f"ITS_LIVE ice speed, {place} (RGI {asset['region_key']})",
                    "units": "m year^-1",
                    "colormap": COLORMAPS["v"],
                    "range": RANGES["v"],
                    "levels": [],
                    "years": [],
                    "time_start": None,
                    "time_end": None,
                    "crs": asset["crs"],
                    "center": list(to_geographic.transform((xmin + xmax) / 2, (ymin + ymax) / 2)),
                }
            )
        return layers

    def asset(
        self, region: str | None, product: str | None, variable: str | None, dataset: str = s4f_planning.NAME
    ) -> dict[str, Any]:
        """
        Find the file of one static layer.

        Parameters
        ----------
        region : str
            Region id.
        product : str
            Ice-thickness product of the run.
        variable : str
            Variable name.
        dataset : str
            ``s4f_planning`` or :data:`ITS_LIVE`.

        Returns
        -------
        dict
            The asset record.

        Raises
        ------
        NotAvailable
            If there is no such file.
        """
        if dataset == ITS_LIVE:
            found = [a for a in self.remote_assets() if a["region_key"] == region and variable == "v"]
        else:
            found = self._assets(region=region or "*", product=product, variable=variable) if variable else []
        if len(found) != 1:
            raise NotAvailable(f"no {dataset} raster {variable} for {region} ({product})")
        return found[0]

    def _source(self, asset: dict[str, Any], level: int | None = None) -> Any:
        """
        Return the open file of an asset. Call with the lock held.

        Parameters
        ----------
        asset : dict
            An asset record.
        level : int, optional
            Index of the overview to open instead of the full resolution.

        Returns
        -------
        rasterio.DatasetReader
            The file, kept open for later requests.
        """
        import rasterio  # pylint: disable=import-outside-toplevel

        key = (asset["path"], level)
        if key not in self._open:
            self._open[key] = (
                rasterio.open(asset["path"]) if level is None else rasterio.open(asset["path"], overview_level=level)
            )
        self._open.move_to_end(key)
        while len(self._open) > OPEN_SIZE:
            self._open.popitem(last=False)[1].close()
        return self._open[key]

    def _overview(self, asset: dict[str, Any], bbox: tuple[float, float, float, float], crs: str, width: int) -> Any:
        """
        Return the file opened at the overview that suits a map image. Call with the lock held.

        Left to itself the warper can settle on a level far finer than the image
        needs, which over HTTP turns a whole-region view into thousands of reads.

        Parameters
        ----------
        asset : dict
            An asset record.
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` of the image in ``crs``.
        crs : str
            Projection of the image.
        width : int
            Image width, pixels.

        Returns
        -------
        rasterio.DatasetReader
            The coarsest level still at least as fine as the image, or the full resolution.
        """
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        full = self._source(asset)
        factors = full.overviews(1)
        if not factors:
            return full
        try:
            left, _, right, _ = Transformer.from_crs(crs, full.crs, always_xy=True).transform_bounds(*bbox)
        except Exception:  # pylint: disable=broad-exception-caught  # a view that reaches beyond the projection
            return full
        pixel = (right - left) / width  # of the image, in the file's units
        suitable = [i for i, factor in enumerate(factors) if factor * abs(full.res[0]) <= pixel]
        return self._source(asset, suitable[-1]) if suitable else full

    def image(
        self, asset: dict[str, Any], bbox: tuple[float, float, float, float], crs: str, width: int, height: int
    ) -> np.ndarray:
        """
        Read a raster as it appears in a map image.

        Parameters
        ----------
        asset : dict
            An asset record.
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` of the image in ``crs``.
        crs : str
            Projection of the image, anything GDAL understands.
        width, height : int
            Image size, pixels.

        Returns
        -------
        numpy.ndarray
            ``(height, width)`` float32, top row first; NaN outside the raster,
            where it has no value, where a :data:`ZERO_IS_EMPTY` variable is 0 and
            outside the asset's ``mask`` file, if it has one.
        """
        import rasterio  # pylint: disable=import-outside-toplevel
        from rasterio.enums import Resampling  # pylint: disable=import-outside-toplevel
        from rasterio.transform import from_bounds  # pylint: disable=import-outside-toplevel
        from rasterio.vrt import WarpedVRT  # pylint: disable=import-outside-toplevel

        def read(what: dict[str, Any], resampling: Any) -> tuple[np.ndarray, np.ndarray]:
            """
            Read a file warped onto the image.

            Parameters
            ----------
            what : dict
                An asset record; only its ``path`` is needed.
            resampling : rasterio.enums.Resampling
                How to resample.

            Returns
            -------
            tuple of numpy.ndarray
                The values, and where the file has a value.
            """
            source = self._overview(what, bbox, crs, width)
            with WarpedVRT(
                source,
                crs=crs,
                transform=from_bounds(*bbox, width, height),
                width=width,
                height=height,
                resampling=resampling,
                add_alpha=True,
            ) as vrt:
                # The alpha band says where the raster has a value.
                return vrt.read(1, out_dtype="float32"), vrt.read(vrt.count) > 0

        categorical = asset["variables"][0] in CATEGORICAL
        with self._lock, rasterio.Env(**REMOTE_OPTIONS):
            values, covered = read(asset, Resampling.nearest if categorical else Resampling.bilinear)
            if asset.get("mask"):
                mask, known = read({"path": asset["mask"]}, Resampling.nearest)
                covered &= known & (mask == 1)
        values[~covered] = np.nan
        if asset["variables"][0] in ZERO_IS_EMPTY:
            values[values <= 0.0] = np.nan
        return values

    def value(self, asset: dict[str, Any], x: float, y: float, crs: str) -> dict[str, Any]:
        """
        Read a raster at one point.

        Parameters
        ----------
        asset : dict
            An asset record.
        x, y : float
            The point in ``crs``.
        crs : str
            Projection of the point.

        Returns
        -------
        dict
            ``value`` (None outside the raster, where it has no value or outside its mask) and the
            point's ``latitude`` and ``longitude``.
        """
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        fx, fy = Transformer.from_crs(crs, asset["crs"], always_xy=True).transform(x, y)
        longitude, latitude = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
        import rasterio  # pylint: disable=import-outside-toplevel

        with self._lock, rasterio.Env(**REMOTE_OPTIONS):
            source = self._source(asset)
            (sample,) = source.sample([(fx, fy)], masked=True)
            if asset.get("mask"):
                (ice,) = self._source({"path": asset["mask"]}).sample([(fx, fy)], masked=True)
                if np.ma.is_masked(ice[0]) or ice[0] != 1:
                    sample = np.ma.masked_all(1)
        value = None if np.ma.is_masked(sample[0]) or not np.isfinite(float(sample[0])) else float(sample[0])
        return {"value": value, "latitude": latitude, "longitude": longitude}
