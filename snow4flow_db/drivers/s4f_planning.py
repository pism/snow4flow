"""
Snow4Flow planning products: the rasters written by pism-terra's ``pism-s4f-planning``.

One run writes, for one region (an RGI complex or a region-wide aggregate such as
``S4F_target_01``), one cloud-optimised GeoTIFF per variable on a common grid in
the region's projection (EPSG:5936 for Alaska, EPSG:3413 for Arctic Canada and
Svalbard)::

    <output>/<region>/input/<region>_<variable>.tif

A run is configured with one ice-thickness product, and thickness and bed differ
between products, so runs are kept in one folder per product and the catalog
records which product each file came from. The files are catalogued in place and
never modified.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import xarray as xr

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers.carra2 import REGION_PATTERN

logger = logging.getLogger(__name__)

#: Data set name in the catalog.
NAME = "s4f_planning"

DESCRIPTION = {
    "title": "Snow4Flow planning products (surface, ice thickness, bed and observations on a common grid)",
    "citation": "Written by pism-terra's pism-s4f-planning from Copernicus GLO-90, the configured "
    "ice-thickness product, Hugonnet et al. (2021), ITS_LIVE and CARRA2.",
    "kind": "raster",
}

#: Folder of a region that holds its products.
INPUT = "input"

#: What the variables are. ``depends`` marks those that differ between ice-thickness products.
VARIABLES: dict[str, dict[str, Any]] = {
    "surface": {
        "long_name": "Surface elevation (Copernicus GLO-90, EGM2008, 0 over water and gaps)",
        "units": "m",
    },
    "surface_clipped": {"long_name": "Surface elevation inside the glacier outlines", "units": "m"},
    "thickness": {"long_name": "Ice thickness", "units": "m", "depends": True},
    "bed": {
        "long_name": "Bed elevation (surface minus thickness; bathymetry below sea level)",
        "units": "m",
        "depends": True,
    },
    "land_ice_area_fraction_retreat": {"long_name": "Maximum ice extent mask", "units": "1"},
    "ftt_mask": {"long_name": "Mask of cells relaxed towards the observed thickness", "units": "1"},
    "tillwat": {"long_name": "Till water thickness", "units": "m"},
    "v": {"long_name": "Surface speed used for bootstrapping", "units": "m year-1"},
    "dh": {"long_name": "Surface elevation change rate 2000-2020 (Hugonnet et al.)", "units": "m year-1"},
    "dh_err": {"long_name": "Uncertainty of the surface elevation change rate", "units": "m year-1"},
    "its_live_v": {"long_name": "ITS_LIVE surface speed", "units": "m year-1"},
    "its_live_vx": {"long_name": "ITS_LIVE surface velocity, x component", "units": "m year-1"},
    "its_live_vy": {"long_name": "ITS_LIVE surface velocity, y component", "units": "m year-1"},
    "its_live_vx_error": {"long_name": "ITS_LIVE surface velocity error, x component", "units": "m year-1"},
    "its_live_vy_error": {"long_name": "ITS_LIVE surface velocity error, y component", "units": "m year-1"},
    "carra2_snowfall_1990_2019": {"long_name": "CARRA2 mean annual snowfall 1990-2019", "units": "m year-1"},
    "carra2_precipitation_1990_2019": {
        "long_name": "CARRA2 mean annual precipitation 1990-2019",
        "units": "m year-1",
    },
}


def parse_relpath(relpath: str) -> tuple[str, str, str | None] | None:
    """
    Read region, variable and run folder from a product's relative path.

    Parameters
    ----------
    relpath : str
        Path below the scanned directory, with forward slashes.

    Returns
    -------
    tuple or None
        ``(region, variable, folder)``, where ``folder`` is the name of the
        folder that holds the region folder (None if the region folder is at
        the top); None if the path is not a planning product.
    """
    parts = relpath.split("/")
    if len(parts) < 3 or parts[-2] != INPUT or not parts[-1].endswith(".tif"):
        return None
    region = parts[-3]
    stem = parts[-1][: -len(".tif")]
    if not REGION_PATTERN.match(region) or not stem.startswith(region + "_"):
        return None
    return region, stem[len(region) + 1 :], parts[-4] if len(parts) > 3 else None


def scan_header(path: Path) -> dict[str, Any]:
    """
    Read a GeoTIFF's grid and metadata without reading its values.

    Parameters
    ----------
    path : pathlib.Path
        The file.

    Returns
    -------
    dict
        ``crs`` (``"EPSG:<code>"`` where there is one, else WKT), ``bounds``
        (``xmin, ymin, xmax, ymax``), ``shape`` (rows, columns), ``resolution``
        (metres), ``south_up`` (first row is the southernmost), ``overviews``
        (decimation factors), ``units`` and ``dtype``.
    """
    import rasterio  # pylint: disable=import-outside-toplevel

    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError("no projection")
        code = src.crs.to_epsg()
        tags = {**src.tags(), **src.tags(1)}
        return {
            "crs": f"EPSG:{code}" if code else src.crs.to_wkt(),
            # A file stored south-up reports its top below its bottom.
            "bounds": [
                float(min(src.bounds.left, src.bounds.right)),
                float(min(src.bounds.bottom, src.bounds.top)),
                float(max(src.bounds.left, src.bounds.right)),
                float(max(src.bounds.bottom, src.bounds.top)),
            ],
            "shape": (src.height, src.width),
            "resolution": abs(float(src.transform.a)),
            "south_up": src.transform.e > 0,
            "overviews": src.overviews(1),
            "units": tags.get("units"),
            "dtype": src.dtypes[0],
        }


def describe(path: Path, relpath: str, product: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Build the catalog record of one planning product.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    relpath : str
        Its path below the storage root, with forward slashes.
    product : str, optional
        Ice-thickness product of the run; by default the name of the folder
        that holds the region folder.

    Returns
    -------
    tuple
        The asset record and the list of variables (one) the file holds.
    """
    region, name, folder = parse_relpath(relpath)  # type: ignore[misc]
    header = scan_header(path)
    stat = path.stat()
    known = VARIABLES.get(name, {})
    notes = []
    if not known:
        notes.append("variable not described by the planning driver")
    if not header["overviews"]:
        notes.append("no overviews")
    record = {
        "format": "GTiff",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "frequency": "static",
        "level_type": "single",
        "grid_shape": f"{header['shape'][0]}x{header['shape'][1]}",
        "region_key": region,
        "bbox": header["bounds"],
        "crs": header["crs"],
        "product": product or folder,
        "complete": 1,
        "notes": "; ".join(notes) or None,
    }
    variable = {
        "name": name,
        "source_name": name,
        "long_name": known.get("long_name", name),
        "units": header["units"] or known.get("units"),
        "level_type": "single",
    }
    return record, [variable]


def ingest(
    catalog: Catalog,
    directory: str | Path,
    root: str | None = None,
    prune: bool = True,
    product: str | None = None,
) -> dict[str, int]:
    """
    Catalogue the planning products under a directory, in place.

    Only files that are new or whose size or modification time changed are
    opened. Nothing is copied, moved or modified.

    Parameters
    ----------
    catalog : Catalog
        Catalog to write to.
    directory : str or pathlib.Path
        Directory to search, recursively, for ``<region>/input/<region>_<variable>.tif``:
        a run's output folder, or a folder of such folders named after their
        ice-thickness product.
    root : str, optional
        Name of the storage root for ``directory``. By default the root already
        pointing there is reused, or one is named after the directory.
    prune : bool, default True
        Remove catalog rows of this data set and root whose files no longer exist.
    product : str, optional
        Ice-thickness product of the run(s). By default each file takes the
        name of the folder that holds its region folder; for a region folder
        directly under ``directory``, the name of ``directory``.

    Returns
    -------
    dict
        Counts under ``added``, ``unchanged``, ``failed`` and ``removed``.
    """
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    root = root or catalog.root_for(directory) or "-".join(directory.parts[-2:])
    existing = catalog.roots().get(root)
    if existing is not None and existing != str(directory):
        raise ValueError(f"root {root!r} already points at {existing}; pass a different --root name")
    catalog.set_root(root, directory)
    dataset_id = catalog.upsert_dataset(NAME, **DESCRIPTION)

    counts = {"added": 0, "unchanged": 0, "failed": 0, "removed": 0}
    present = []
    for path in sorted(directory.rglob(f"{INPUT}/*.tif")):
        relpath = path.relative_to(directory).as_posix()
        if parse_relpath(relpath) is None:
            continue
        present.append(relpath)
        stat = path.stat()
        if catalog.is_current(root, relpath, stat.st_size, stat.st_mtime_ns):
            counts["unchanged"] += 1
            continue
        try:
            record, variables = describe(path, relpath, product)
        except Exception as error:  # pylint: disable=broad-exception-caught
            # A file still being written must not stop the scan; it is reported and skipped.
            logger.error("cannot read %s: %s", path, error)
            counts["failed"] += 1
            present.pop()
            continue
        record["product"] = record["product"] or directory.name
        catalog.upsert_asset(dataset_id, root, relpath, record, variables)
        catalog.commit()
        counts["added"] += 1
        logger.info("catalogued %s", relpath)
    if prune:
        counts["removed"] = catalog.remove_missing(root, present, dataset_id=dataset_id)
    catalog.commit()
    return counts


def common_relpath(asset: dict[str, Any]) -> str:
    """
    Return where a product belongs in a common storage root.

    Parameters
    ----------
    asset : dict
        An asset record.

    Returns
    -------
    str
        ``s4f_planning/<product>/<region>/input/<file name>``.
    """
    name = asset["relpath"].rsplit("/", 1)[-1]
    return f"{NAME}/{asset['product']}/{asset['region_key']}/{INPUT}/{name}"


def coverage(catalog: Catalog) -> list[dict[str, Any]]:
    """
    Summarise what has been catalogued, per region and product.

    Parameters
    ----------
    catalog : Catalog
        The catalog.

    Returns
    -------
    list of dict
        ``region``, ``product``, ``crs``, ``grid_shape``, ``variables`` (sorted)
        and ``size`` (bytes) of each run.
    """
    runs: dict[tuple, dict[str, Any]] = {}
    for asset in catalog.select_assets(dataset=NAME, region="*"):
        key = (asset["region_key"], asset["product"])
        run = runs.setdefault(
            key,
            {
                "region": key[0],
                "product": key[1],
                "crs": asset["crs"],
                "grid_shape": asset["grid_shape"],
                "variables": [],
                "size": 0,
            },
        )
        run["variables"] += asset["variables"]
        run["size"] += asset["size"] or 0
    for run in runs.values():
        run["variables"] = sorted(set(run["variables"]))
    return [runs[key] for key in sorted(runs, key=lambda k: (k[0], k[1] or ""))]


def open_assets(assets: Sequence[dict[str, Any]], variables: Sequence[str] | None = None) -> xr.Dataset:
    """
    Open planning products of one run as one lazy data set.

    Parameters
    ----------
    assets : sequence of dict
        Asset records of one region; of one product wherever a variable differs
        between products.
    variables : sequence of str, optional
        Keep only these variables.

    Returns
    -------
    xarray.Dataset
        One dask-backed variable per file on the common grid, with ``x`` and
        ``y`` (ascending) in the projection named by its ``crs`` attribute and
        recorded for rioxarray; ``region`` and ``product`` are attributes.

    Raises
    ------
    ValueError
        If the files span regions or grids, or hold one variable from several products.
    """
    import rioxarray  # pylint: disable=import-outside-toplevel

    wanted = [a for a in assets if not variables or set(a["variables"]) & set(variables)]
    for field in ("region_key", "grid_shape", "crs"):
        values = sorted({str(a[field]) for a in wanted})
        if len(values) > 1:
            raise ValueError(f"the files differ in {field}: {', '.join(values)}; narrow the query")
    chosen: dict[str, dict[str, Any]] = {}
    for asset in wanted:
        for name in asset["variables"]:
            if variables and name not in variables:
                continue
            other = chosen.get(name)
            if other is not None and other["product"] != asset["product"]:
                if not VARIABLES.get(name, {}).get("depends"):
                    continue  # the same field in every run: the first will do
                both = sorted({str(other["product"]), str(asset["product"])})
                raise ValueError(f"{name} differs between products {' and '.join(both)}; query one with product=")
            chosen.setdefault(name, asset)
    if not chosen:
        raise ValueError("no files to open")
    arrays = {}
    for name, asset in chosen.items():
        da = rioxarray.open_rasterio(asset["path"], chunks={"x": 2048, "y": 2048}, masked=True)
        da = da.squeeze("band", drop=True)
        if da["y"].values[0] > da["y"].values[-1]:  # stored north-up; planning products usually are not
            da = da.isel(y=slice(None, None, -1))
        known = VARIABLES.get(name, {})
        da.attrs = {
            "long_name": known.get("long_name", name),
            "units": da.attrs.get("units") or known.get("units"),
            "product": asset["product"],
        }
        arrays[name] = da
    first = next(iter(chosen.values()))
    ds = xr.Dataset(arrays)
    products = sorted({str(a["product"]) for n, a in chosen.items() if VARIABLES.get(n, {}).get("depends")})
    ds.attrs = {"region": first["region_key"], "crs": first["crs"], "product": ", ".join(products) or None}
    return ds.rio.write_crs(first["crs"])
