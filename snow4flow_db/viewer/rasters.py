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
from typing import Any, Callable, TypedDict, TypeVar

import numpy as np

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers import s4f_planning

#: What a read returns, for :meth:`Rasters._reopening`.
T = TypeVar("T")

logger = logging.getLogger(__name__)

#: Dataset name of the ITS_LIVE layers.
ITS_LIVE = "its_live"

#: Name of the surface elevation layer: the planning rasters' ``surface`` of every region, as one layer.
SURFACE = "surface"

#: Name of the basal topography layer: the planning rasters' ``bed`` of every region, as one
#: layer per ice-thickness product.
BED = "bed"

#: Name of the glacier surface layer: the planning rasters' ``surface_clipped`` (the surface
#: inside the glacier outlines) of every region, as one layer drawn in one colour.
GLACIERS = "surface_clipped"

#: The layers that are one raster per region, shown as one layer: bottom to top.
MOSAICS = (SURFACE, BED, GLACIERS)

#: Ice-thickness product the basal topography starts with, where it has been catalogued.
BED_PRODUCT = "maffezzoli"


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
    "surface": "cmg.aktopo",
    "surface_clipped": "white",  # one colour: the glaciers stand out against the terrain
    "bed": "cmg.akbathtopo",
    "thickness": "viridis",
    "dh": "RdBu",
    "dh_err": "magma",
    "v": "cmg.speed",
    "v_error": "magma",
    "vx": "RdBu_r",
    "vy": "RdBu_r",
    "vx_error": "magma",
    "vy_error": "magma",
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

#: ITS_LIVE fields on offer and what they are called. The components are along the axes of the
#: mosaics' own grid (EPSG:3413), not along the map's.
ITS_LIVE_VARIABLES = {
    "v": "Ice speed",
    "v_error": "Ice speed error",
    "vx": "Ice velocity, x component",
    "vy": "Ice velocity, y component",
    "vx_error": "Ice velocity error, x component",
    "vy_error": "Ice velocity error, y component",
}

#: Colour range a variable starts with, in its units; anything else is fitted to the view.
RANGES = {
    "v": (10.0, 1000.0),
    "its_live_v": (10.0, 1000.0),
    "surface": (0.0, 3500.0),
    "bed": (-2000.0, 3500.0),
    "surface_clipped": (0.0, 3500.0),
    "dh": (-100.0, 100.0),
    "dh_err": (0.0, 50.0),
}

#: Variables coloured around zero.
SIGNED = ("dh", "its_live_vx", "its_live_vy", "vx", "vy")

#: Variables that are classes, not quantities: never interpolated.
CATEGORICAL = ("land_ice_area_fraction_retreat", "ftt_mask")

#: Variables that are 0 wherever there is nothing to show (no ice): zeros are left clear.
ZERO_IS_EMPTY = ("thickness",)

#: Variables that hold values in scattered patches (glaciers) among cells without a value. The
#: overviews of the planning files lose such patches, since a cell without a value empties the
#: coarser cell it falls in, so these are not read through the overviews. The elevation change
#: and its uncertainty are given on the glaciers alone.
PATCHY = ("surface_clipped", "dh", "dh_err")

#: How much coarser than the file the grid kept for wide views of a :data:`PATCHY` variable is.
COARSE = 8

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
        self._coarse: dict[str, tuple[Any, Any]] = {}  # path -> (memory file, its open dataset)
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

    def mosaic(self, variable: str, region: str | None = None, product: str | None = None) -> list[dict[str, Any]]:
        """
        Find the rasters of one variable that together cover the regions, one per region.

        Parameters
        ----------
        variable : str
            Variable name.
        region : str, optional
            Region id, to keep that region alone.
        product : str, optional
            Ice-thickness product, to keep its runs alone. Without it, where
            several runs of a region hold the variable, the first product by
            name is taken: right for the surface, which does not depend on it.

        Returns
        -------
        list of dict
            Asset records, sorted by region.
        """
        found: dict[str, dict[str, Any]] = {}
        for asset in sorted(self._assets(variable=variable), key=lambda a: (a["region_key"], str(a["product"]))):
            if region in (None, "", asset["region_key"]) and product in (None, "", asset["product"]):
                found.setdefault(asset["region_key"], asset)
        return list(found.values())

    def bed_products(self) -> list[str]:
        """
        List the ice-thickness products a basal topography has been catalogued for.

        Returns
        -------
        list of str
            Product names, :data:`BED_PRODUCT` first if it is among them.
        """
        products = sorted({str(asset["product"]) for asset in self._assets(variable=BED)})
        return sorted(products, key=lambda name: name != BED_PRODUCT)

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
            colour ``range`` it starts with, if it has one. The surface elevation
            and the basal topography are not among them: each is one layer of
            its own (:data:`MOSAICS`; so is the surface inside the glacier outlines) over every region that has it,
            listed under ``regions``; the basal topography also lists the
            ice-thickness ``products`` it can be shown for. The ITS_LIVE fields
            follow, one layer each.
        """
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        with Catalog(self.db, readonly=True) as catalog:
            described = {v["name"]: v for v in catalog.variables(s4f_planning.NAME)}
        layers = []
        for asset in self._assets():
            (name,) = asset["variables"]
            if name in MOSAICS:
                continue  # shown as one layer over all regions, below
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
        products = self.bed_products()
        for name in MOSAICS:
            parts = self.mosaic(name)
            if not parts:
                continue
            info = described.get(name, {})
            layers.append(
                {
                    "id": name,
                    "dataset": name,
                    "frequency": "static",
                    "variable": name,
                    "level_type": "single",
                    "region": None,  # every region that has it, as one layer
                    "product": None,
                    "source_name": name,
                    "long_name": info.get("long_name") or name,
                    "units": info.get("units"),
                    "colormap": COLORMAPS[name],
                    "range": RANGES.get(name),
                    "levels": [],
                    "years": [],
                    "time_start": None,
                    "time_end": None,
                    "crs": parts[0]["crs"],
                    "regions": {a["region_key"]: a["region_key"] for a in parts},
                    "products": products if name == BED else [],
                }
            )
        remote = self.remote_assets()
        for name, long_name in ITS_LIVE_VARIABLES.items() if remote else ():
            layers.append(
                {
                    "id": ":".join((ITS_LIVE, name)),
                    "dataset": ITS_LIVE,
                    "frequency": "static",
                    "variable": name,
                    "level_type": "single",
                    "region": None,  # every region on offer, as one layer
                    "product": remote[0]["product"],
                    "source_name": name,
                    "long_name": long_name,
                    "units": "m year^-1",
                    "colormap": COLORMAPS.get(name, "viridis"),
                    "range": RANGES.get(name),
                    "levels": [],
                    "years": [],
                    "time_start": None,
                    "time_end": None,
                    "crs": remote[0]["crs"],
                    "regions": {a["region_key"]: REMOTE["regions"][a["region_key"]] for a in remote},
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
            Region id. It may be left out, which gives every region as one layer
            (for a planning raster, the first product of each region unless
            ``product`` is given).
        product : str
            Ice-thickness product of the run. The basal topography takes the first of
            :meth:`bed_products` if it is left out; the surface elevation does not use it.
        variable : str
            Variable name.
        dataset : str
            ``s4f_planning``, :data:`ITS_LIVE` or one of :data:`MOSAICS`.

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
            parts = [
                {**a, "path": REMOTE["url"].format(region=a["region_key"], field=variable), "variables": [variable]}
                for a in self.remote_assets()
                if variable in ITS_LIVE_VARIABLES and region in (None, "", a["region_key"])
            ]
            # Several regions are one layer: each is read where the view reaches it.
            found = [{**parts[0], "parts": parts}] if parts else []
        elif dataset in MOSAICS:
            if dataset == BED:
                product = product or next(iter(self.bed_products()), None)
            parts = self.mosaic(dataset, region, product if dataset == BED else None)
            found = [{**parts[0], "dataset": dataset, "parts": parts}] if parts else []
        else:
            found = self._assets(region=region or "*", product=product, variable=variable) if variable else []
            if not region and len(found) > 1:
                # Every region as one layer, each read where the view reaches it.
                parts = self.mosaic(variable, None, product)  # type: ignore[arg-type]
                found = [{**parts[0], "parts": parts}]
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

    def _reopening(self, read: Callable[[], T]) -> T:
        """
        Read through the open files, opening them again if a read fails.

        A file kept open can stop giving data while the file itself is fine: on an external
        exFAT drive, reads through a file open for a while have come back empty ("got 0 bytes")
        and kept failing until the server was restarted. Call with the lock held.

        Parameters
        ----------
        read : callable
            Does the reading; called again, once, with every file freshly opened if it fails.

        Returns
        -------
        object
            What ``read`` returns.
        """
        from rasterio.errors import RasterioIOError  # pylint: disable=import-outside-toplevel

        try:
            return read()
        except RasterioIOError as error:
            logger.warning("a read failed (%s); opening the files again", error)
            while self._open:
                try:
                    self._open.popitem()[1].close()
                except Exception:  # pylint: disable=broad-exception-caught  # closing a broken file
                    pass
            return read()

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

    def _patches(self, asset: dict[str, Any], bbox: tuple[float, float, float, float], crs: str, width: int) -> Any:
        """
        Return a :data:`PATCHY` file opened so that its patches survive. Call with the lock held.

        A close view reads the file itself. A wide one reads a grid :data:`COARSE`
        times coarser, each cell the mean of the values it covers, however few.
        That grid is worked out from the whole file the first time it is needed,
        which takes some seconds for a large region, and kept in memory.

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
            The file, or the coarse grid made from it.
        """
        from affine import Affine  # pylint: disable=import-outside-toplevel
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel
        from rasterio.enums import Resampling  # pylint: disable=import-outside-toplevel
        from rasterio.io import MemoryFile  # pylint: disable=import-outside-toplevel
        from rasterio.vrt import WarpedVRT  # pylint: disable=import-outside-toplevel

        full = self._source(asset)
        try:
            left, _, right, _ = Transformer.from_crs(crs, full.crs, always_xy=True).transform_bounds(*bbox)
        except Exception:  # pylint: disable=broad-exception-caught  # a view that reaches beyond the projection
            left, right = full.bounds.left, full.bounds.right
        if (right - left) / width <= COARSE / 2 * abs(full.res[0]):
            return full
        if asset["path"] not in self._coarse:
            logger.info("reducing %s for wide views", asset["path"])
            rows, columns = -(-full.height // COARSE), -(-full.width // COARSE)
            transform = full.transform * Affine.scale(COARSE)
            with WarpedVRT(
                full, crs=full.crs, transform=transform, width=columns, height=rows, resampling=Resampling.average
            ) as reduced:
                values = reduced.read(1, out_dtype="float32", masked=True).filled(np.nan)
            memory = MemoryFile()
            with memory.open(
                driver="GTiff",
                width=columns,
                height=rows,
                count=1,
                dtype="float32",
                crs=full.crs,
                transform=transform,
                nodata=np.nan,
            ) as target:
                target.write(values, 1)
            self._coarse[asset["path"]] = (memory, memory.open())
        return self._coarse[asset["path"]][1]

    @staticmethod
    def _reaches(asset: dict[str, Any], bbox: tuple[float, float, float, float], crs: str) -> bool:
        """
        Tell whether a view reaches a raster.

        Parameters
        ----------
        asset : dict
            An asset record.
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` of the view in ``crs``.
        crs : str
            Projection of the view.

        Returns
        -------
        bool
            False only when the view certainly lies outside the raster.
        """
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        try:
            left, bottom, right, top = Transformer.from_crs(crs, asset["crs"], always_xy=True).transform_bounds(*bbox)
        except Exception:  # pylint: disable=broad-exception-caught  # a view that reaches beyond the projection
            return True
        xmin, ymin, xmax, ymax = asset["bbox"]
        return right >= xmin and left <= xmax and top >= ymin and bottom <= ymax

    def image(
        self,
        asset: dict[str, Any],
        bbox: tuple[float, float, float, float],
        crs: str,
        width: int,
        height: int,
        smooth: bool = False,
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
        smooth : bool, optional
            Interpolate with a cubic spline instead of bilinearly (categorical rasters are always
            read by nearest neighbour): slopes then change smoothly from cell to cell, which a
            shaded relief of pixels finer than the raster's cells needs.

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

        if "parts" in asset:
            merged = np.full((height, width), np.nan, dtype="float32")
            for part in asset["parts"]:
                if self._reaches(part, bbox, crs):
                    values = self.image(part, bbox, crs, width, height, smooth)
                    merged = np.where(np.isnan(merged), values, merged)
            return merged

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
            patchy = what.get("variables", [None])[0] in PATCHY
            source = (self._patches if patchy else self._overview)(what, bbox, crs, width)
            # The mean keeps a cell with any value, for patchy rasters seen from afar; where pixels
            # are finer than the cells it only repeats each cell, which a smooth read must not.
            finer = (bbox[2] - bbox[0]) / width < abs(source.res[0])
            with WarpedVRT(
                source,
                crs=crs,
                transform=from_bounds(*bbox, width, height),
                width=width,
                height=height,
                resampling=Resampling.average if patchy and not (smooth and finer) else resampling,
                add_alpha=True,
                # The alpha band, not a NoData value, says what is covered: start from zeros, as GDAL
                # warns about (and will refuse) starting from a NoData value the output does not have.
                init_dest=0,
            ) as vrt:
                # The alpha band says where the raster has a value.
                return vrt.read(1, out_dtype="float32"), vrt.read(vrt.count) > 0

        categorical = asset["variables"][0] in CATEGORICAL

        def read_all() -> tuple[np.ndarray, np.ndarray]:
            """
            Read the values, and where they are covered, inside the mask if the asset has one.

            Returns
            -------
            tuple of numpy.ndarray
                The values, and where they count.
            """
            continuous = Resampling.cubic_spline if smooth else Resampling.bilinear
            values, covered = read(asset, Resampling.nearest if categorical else continuous)
            if asset.get("mask"):
                mask, known = read({"path": asset["mask"]}, Resampling.nearest)
                covered &= known & (mask == 1)
            return values, covered

        with self._lock, rasterio.Env(**REMOTE_OPTIONS):
            values, covered = self._reopening(read_all)
        values[~covered] = np.nan
        if asset["variables"][0] in ZERO_IS_EMPTY:
            values[values <= 0.0] = np.nan
        return values

    def flow(
        self, bbox: tuple[float, float, float, float], crs: str, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Read the ITS_LIVE velocity as it appears in a map image, as vectors along the map's axes.

        The mosaics hold components along the axes of their own grid. Each
        vector is turned into the map's projection by moving its cell centre
        along it in the mosaics' projection and seeing where that lands on the
        map, as pism-terra does for its velocity observations.

        Parameters
        ----------
        bbox : tuple of float
            ``xmin, ymin, xmax, ymax`` of the image in ``crs``.
        crs : str
            Projection of the image.
        width, height : int
            Image size, pixels.

        Returns
        -------
        tuple of numpy.ndarray
            ``u`` and ``v``: ``(height, width)`` float32 components along the
            image's x and y axes, in map metres per year, top row first; NaN off the ice.

        Raises
        ------
        NotAvailable
            If the mosaics cannot be reached.
        """
        from pyproj import Transformer  # pylint: disable=import-outside-toplevel

        vx_asset = self.asset(None, None, "vx", dataset=ITS_LIVE)
        vx = self.image(vx_asset, bbox, crs, width, height)
        vy = self.image(self.asset(None, None, "vy", dataset=ITS_LIVE), bbox, crs, width, height)
        to_source = Transformer.from_crs(crs, vx_asset["crs"], always_xy=True)
        if to_source.source_crs == to_source.target_crs:
            return vx, vy
        xmin, ymin, xmax, ymax = bbox
        x = xmin + (np.arange(width) + 0.5) * (xmax - xmin) / width
        y = ymax - (np.arange(height) + 0.5) * (ymax - ymin) / height
        map_x, map_y = np.meshgrid(x, y)
        source_x, source_y = to_source.transform(map_x, map_y)
        ice = np.isfinite(vx) & np.isfinite(vy)
        years = 1.0  # short against any curvature of the projections
        ahead_x, ahead_y = Transformer.from_crs(vx_asset["crs"], crs, always_xy=True).transform(
            source_x + years * np.where(ice, vx, 0.0), source_y + years * np.where(ice, vy, 0.0)
        )
        u = np.where(ice, (ahead_x - map_x) / years, np.nan).astype("float32")
        v = np.where(ice, (ahead_y - map_y) / years, np.nan).astype("float32")
        return u, v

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

        if "parts" in asset:
            found: dict[str, Any] = {}
            for part in asset["parts"]:
                if self._reaches(part, (x, y, x, y), crs):
                    found = self.value(part, x, y, crs)
                    if found["value"] is not None:
                        break
            if not found:
                longitude, latitude = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
                found = {"value": None, "latitude": latitude, "longitude": longitude}
            return found
        fx, fy = Transformer.from_crs(crs, asset["crs"], always_xy=True).transform(x, y)
        longitude, latitude = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
        import rasterio  # pylint: disable=import-outside-toplevel

        def sample_at() -> Any:
            """
            Read the value at the point, masked outside the asset's mask if it has one.

            Returns
            -------
            numpy.ma.MaskedArray
                One value.
            """
            (found,) = self._source(asset).sample([(fx, fy)], masked=True)
            if asset.get("mask"):
                (ice,) = self._source({"path": asset["mask"]}).sample([(fx, fy)], masked=True)
                if np.ma.is_masked(ice[0]) or ice[0] != 1:
                    return np.ma.masked_all(1)
            return found

        with self._lock, rasterio.Env(**REMOTE_OPTIONS):
            sample = self._reopening(sample_at)
        value = None if np.ma.is_masked(sample[0]) or not np.isfinite(float(sample[0])) else float(sample[0])
        return {"value": value, "latitude": latitude, "longitude": longitude}
