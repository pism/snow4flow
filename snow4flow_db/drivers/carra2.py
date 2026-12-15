"""
CARRA2 (Copernicus Arctic Regional Reanalysis 2) as downloaded from the CDS.

The files are catalogued exactly as the CDS delivered them: NetCDF-4, one
file per request and year, on the full 2869 x 2869 pan-Arctic grid. They
carry no ``x``/``y`` coordinate values and their ``time`` is the forecast
reference time; :func:`open_assets` fixes both when reading, never on disk.
"""

from __future__ import annotations

import calendar
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from snow4flow_db.catalog import Catalog

logger = logging.getLogger(__name__)

#: Data set name in the catalog.
NAME = "carra2"

#: Description stored in the catalog's ``datasets`` table.
DESCRIPTION = {
    "title": "Copernicus Arctic Regional Reanalysis 2 (pan-Arctic), daily and monthly means",
    "citation": "Copernicus Climate Change Service (C3S), Climate Data Store: "
    "Pan-Arctic regional reanalysis (CARRA2), datasets reanalysis-pan-carra and reanalysis-pan-carra-means",
    "kind": "gridded time series",
    "grid": "2869 x 2869 cells, 2500 m, polar stereographic",
}

#: Grid spacing and origin of the CARRA2 lattice, metres, and cells per axis.
#: The same numbers as in ``pism_terra.glacier.s4f_carra2``; a test keeps them in step.
GRID_SPACING = 2500.0
GRID_ORIGIN = -3585000.0
GRID_SIZE = 2869

#: CARRA2's projection (``pism_terra.glacier.climate.CARRA2_PROJ``).
PROJ = "+proj=stere +lat_0=90 +lat_ts=90 +lon_0=-30 +x_0=172840.374543307 +y_0=645049.059394855 +R=6371229 +units=m +no_defs"

#: Years the data set spans, per its CDS form.
FIRST_YEAR = 1985

#: Cache file names written by ``pism_terra.download``: data set, variables,
#: request digest (absent in files from before the digest was introduced), year.
FILE_PATTERN = re.compile(
    r"^_cds_(?P<dataset>reanalysis-pan-carra(?:-means)?)_(?P<variables>.+?)(?:_(?P<hash>[0-9a-f]{8}))?_(?P<year>\d{4})\.nc$"
)

#: Directory inside a root where refreshed files are downloaded before they replace the old ones.
STAGING = ".staging"

#: Names the CDS has used for the pressure axis.
VERTICAL_NAMES = ("isobaricInhPa", "pressure_level", "level", "plev")

#: Variable name in the file to variable name on the CDS form.
SOURCE_NAMES = {
    "t": "temperature",
    "z": "geopotential",
    "t2m": "2m_temperature",
    "tp": "total_precipitation",
    "ssr": "surface_net_solar_radiation",
    "ssrd": "surface_solar_radiation_downwards",
    "orog": "orography",
}

#: Path components that mark a file as belonging to one glacier or target.
REGION_PATTERN = re.compile(r"^(RGI2000-v7\.0-[CG]-\d{2}-\d{5}|S4F_\w+)$")


#: Dataset the monthly (and daily) means come from.
MEANS_DATASET = "reanalysis-pan-carra-means"

#: Variable on the CDS form of the solid part of the precipitation.
SNOWFALL = "time_integral_of_total_solid_precipitation_flux"


def request_sets() -> dict[str, dict[str, tuple[str, dict[str, Any]]]]:
    """
    Return the CDS requests the database is built from.

    The daily and static requests are the ones pism-terra makes, unchanged,
    so files it already downloaded are recognised. The monthly requests are
    the same fields as monthly means, plus the snowfall; each pressure-level
    field is one request for all levels.

    Returns
    -------
    dict
        ``"daily"``, ``"monthly"`` and ``"static"``, each mapping a request
        name to ``(CDS dataset, request without its year)``.
    """
    from pism_terra.glacier import s4f_carra2 as terra  # pylint: disable=import-outside-toplevel

    sets: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {"daily": {}, "monthly": {}, "static": {}}
    for name, request in terra.build_requests([FIRST_YEAR]).items():
        dataset = terra.REQUEST_DATASETS.get(name, terra.DATASET)
        body = {k: v for k, v in request.items() if k != "year"}
        if "time_aggregation" in body:
            sets["daily"][name] = (dataset, body)
        else:
            sets["static"][name] = (dataset, {**body, "year": request["year"]})

    base = {"time_aggregation": "monthly", "month": list(terra.MONTHS), "data_format": "netcdf"}
    analysis = {**base, "level_type": "single_levels", "product_type": "analysis_based"}
    forecast = {**base, "level_type": "single_levels", "product_type": "forecast_based"}
    levels = [str(p) for p in terra.PRESSURE_LEVELS]
    for variable in ("temperature", "geopotential"):
        sets["monthly"][variable] = (
            MEANS_DATASET,
            {
                **base,
                "level_type": "pressure_levels",
                "product_type": "analysis_based",
                "variable": [variable],
                "level_location": levels,
            },
        )
    sets["monthly"].update(
        {
            "surface_temperature": (MEANS_DATASET, {**analysis, "variable": ["2m_temperature"]}),
            "snow": (MEANS_DATASET, {**analysis, "variable": ["snow_depth"]}),
            "snow_water_equivalent": (MEANS_DATASET, {**analysis, "variable": ["snow_depth_water_equivalent"]}),
            "snow_on_ice": (MEANS_DATASET, {**analysis, "variable": ["snow_on_ice_total_depth"]}),
            "forecast": (
                MEANS_DATASET,
                {
                    **forecast,
                    "variable": [
                        "total_precipitation",
                        "surface_net_solar_radiation",
                        "surface_solar_radiation_downwards",
                    ],
                },
            ),
            "snowfall": (MEANS_DATASET, {**forecast, "variable": [SNOWFALL]}),
        }
    )
    return sets


def request_digest(request: dict[str, Any]) -> str:
    """
    Return the digest pism-terra puts in a request's cache file names.

    Parameters
    ----------
    request : dict
        A CDS request; its ``year`` is ignored.

    Returns
    -------
    str
        Eight hex characters.
    """
    from pism_terra.download import _request_key  # pylint: disable=import-outside-toplevel

    return _request_key(request)


def known_requests() -> dict[str, tuple[str, dict[str, Any]]]:
    """
    Map request digests to the requests of :func:`request_sets`.

    Returns
    -------
    dict
        Eight-character digest to ``(request name, request without its year)``.
        Empty if pism-terra cannot be imported.
    """
    try:
        sets = request_sets()
    except ImportError:  # the catalog still works, it just cannot name the requests
        logger.warning("pism-terra is not importable; requests will not be identified")
        return {}
    found = {}
    for requests in sets.values():
        for name, (_, request) in requests.items():
            found[request_digest(request)] = (name, {k: v for k, v in request.items() if k != "year"})
    return found


def _text(value: Any) -> str | None:
    """
    Turn an attribute value into text.

    Parameters
    ----------
    value : Any
        An attribute as read; some files carry array-valued attributes.

    Returns
    -------
    str or None
        The value as a string, array elements joined by commas.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return ", ".join(str(v) for v in np.asarray(value).ravel())
    return str(value)


def month_starts(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Move the time stamps of monthly means to the start of the month they cover.

    The CDS stamps the monthly means of analysed fields at the start of the
    month, but those of forecast fields (precipitation, snowfall, radiation)
    twelve hours before it: the January mean is at 12:00 on 31 December.

    Parameters
    ----------
    times : pandas.DatetimeIndex
        Valid times as stored in a monthly file.

    Returns
    -------
    pandas.DatetimeIndex
        Midnight on the first day of each month.
    """
    return (times + pd.Timedelta(days=1)).to_period("M").to_timestamp()


def scan_header(path: Path) -> dict[str, Any]:
    """
    Read what a CDS CARRA2 file holds, without reading its fields.

    Parameters
    ----------
    path : pathlib.Path
        A NetCDF file as downloaded.

    Returns
    -------
    dict
        ``variables`` (list of dicts with name, long_name, units, step_type),
        ``levels`` (hPa, as stored, or None), ``times`` (valid times, possibly empty)
        and ``grid_shape`` (``"<ny>x<nx>"``).
    """
    with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=False) as ds:
        vertical = next((n for n in VERTICAL_NAMES if n in ds.dims), None)
        levels = [float(p) for p in ds[vertical].values] if vertical else None
        times = np.atleast_1d(ds["valid_time"].values) if "valid_time" in ds.variables else np.array([])
        if "time" not in ds.dims:
            times = times[:0] if times.size != 1 else times
        variables = [
            {
                "name": name,
                "long_name": _text(var.attrs.get("long_name")),
                "units": _text(var.attrs.get("units")),
                "step_type": _text(var.attrs.get("GRIB_stepType")),
            }
            for name, var in ds.data_vars.items()
            if {"y", "x"} <= set(var.dims)
        ]
        return {
            "variables": variables,
            "levels": levels,
            "times": pd.DatetimeIndex(times),
            "has_time_dim": "time" in ds.dims,
            "grid_shape": f"{ds.sizes['y']}x{ds.sizes['x']}",
        }


def describe(path: Path, relpath: str, requests: dict[str, tuple[str, dict[str, Any]]]) -> tuple[dict, list[dict]]:
    """
    Build the catalog record of one file.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    relpath : str
        Its path relative to the storage root.
    requests : dict
        Output of :func:`known_requests`.

    Returns
    -------
    tuple
        The asset record and the list of variable records.
    """
    match = FILE_PATTERN.match(path.name)
    if match is None:
        raise ValueError(f"{path.name} is not a CDS CARRA2 cache file")
    header = scan_header(path)
    stat = path.stat()
    year = int(match["year"])
    times = header["times"]
    level_type = "pressure" if header["levels"] else "single"
    request_name, request = requests.get(match["hash"] or "", (None, None))

    if not header["has_time_dim"]:
        frequency = "static"
    elif request and request.get("time_aggregation"):
        frequency = request["time_aggregation"]
    elif len(times) > 1:
        frequency = "monthly" if np.median(np.diff(times.values)) > np.timedelta64(20, "D") else "daily"
    else:
        frequency = "unknown"
    if frequency == "monthly":
        times = month_starts(times)

    expected = {"static": None, "daily": 366 if calendar.isleap(year) else 365, "monthly": 12}.get(frequency)
    complete = frequency == "static" or (expected is not None and len(times) == expected)

    notes = []
    if match["hash"] is None:
        notes.append("legacy file name without request digest")
    elif request is None:
        notes.append("request digest not among the requests pism-terra makes now")
    region = next((p for p in Path(relpath).parts[:-1] if REGION_PATTERN.match(p)), None)

    record = {
        "format": "netcdf4",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "time_start": times.min().isoformat() if len(times) else None,
        "time_end": times.max().isoformat() if len(times) else None,
        "n_times": len(times) if header["has_time_dim"] else None,
        "year": None if frequency == "static" else year,
        "frequency": frequency,
        "level_type": level_type,
        "levels": header["levels"],
        "product_type": request.get("product_type") if request else None,
        "grid_shape": header["grid_shape"],
        "region_key": region,
        "request_name": request_name,
        "request_hash": match["hash"],
        "request": {"dataset": match["dataset"], **request} if request else {"dataset": match["dataset"]},
        "complete": int(complete),
        "notes": "; ".join(notes) or None,
    }
    requested = match["variables"]
    variables = []
    for var in header["variables"]:
        source = SOURCE_NAMES.get(var["name"])
        if source is None and len(header["variables"]) == 1:
            source = requested  # a single-variable request names its variable in the file name
        variables.append({**var, "source_name": source, "level_type": level_type})
    return record, variables


def ingest(catalog: Catalog, directory: str | Path, root: str | None = None, prune: bool = True) -> dict[str, int]:
    """
    Catalogue the CARRA2 files under a directory, in place.

    Only files that are new or whose size or modification time changed are
    opened, and monthly files catalogued before their times were moved to the
    start of the month. Nothing is copied, moved or modified.

    Parameters
    ----------
    catalog : Catalog
        Catalog to write to.
    directory : str or pathlib.Path
        Directory to search, recursively, for ``_cds_reanalysis-pan-carra*.nc``.
    root : str, optional
        Name of the storage root for ``directory``. By default the root already
        pointing there is reused, or one is named after the directory.
    prune : bool, default True
        Remove catalog rows of this root whose files no longer exist.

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
    dataset_id = catalog.upsert_dataset(NAME, crs=PROJ, **DESCRIPTION)
    requests = known_requests()

    # Rows from before ``month_starts`` hold the time stamps of the file.
    outdated = {
        a["relpath"]
        for a in catalog.select_assets(dataset=NAME, frequency="monthly", region="*")
        if a["root"] == root and a["time_start"] and not a["time_start"].endswith("-01T00:00:00")
    }

    counts = {"added": 0, "unchanged": 0, "failed": 0, "removed": 0}
    present = []
    for path in sorted(directory.rglob("_cds_reanalysis-pan-carra*.nc")):
        if not FILE_PATTERN.match(path.name) or STAGING in path.relative_to(directory).parts:
            continue  # e.g. ``.part.nc`` files of a download in progress
        relpath = path.relative_to(directory).as_posix()
        present.append(relpath)
        stat = path.stat()
        if relpath not in outdated and catalog.is_current(root, relpath, stat.st_size, stat.st_mtime_ns):
            counts["unchanged"] += 1
            continue
        try:
            record, variables = describe(path, relpath, requests)
        except Exception as error:  # pylint: disable=broad-exception-caught
            # A truncated download must not stop the scan; it is reported and skipped.
            logger.error("cannot read %s: %s", path, error)
            counts["failed"] += 1
            present.pop()
            continue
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
    Place a file in the common layout, ``carra2/<frequency>/<variables>/<file>``.

    Parameters
    ----------
    asset : dict
        An asset record.

    Returns
    -------
    str
        Path relative to the common root. A file already laid out that way keeps its path.
    """
    if asset["relpath"].startswith(f"{NAME}/"):
        return asset["relpath"]
    return f"{NAME}/{asset['frequency']}/{asset['relpath']}"


def coverage(catalog: Catalog, last_year: int | None = None) -> pd.DataFrame:
    """
    Tabulate which years each kind of CARRA2 file covers.

    Parameters
    ----------
    catalog : Catalog
        Catalog to read.
    last_year : int, optional
        Last column; the latest catalogued year by default.

    Returns
    -------
    pandas.DataFrame
        One row per (frequency, level type, variables, levels) on the full grid, one column
        per year from :data:`FIRST_YEAR`: ``"#"`` complete, ``"+"`` partial, ``"."`` missing.
    """
    assets = [a for a in catalog.select_assets(dataset=NAME) if a["frequency"] != "static"]
    years = range(FIRST_YEAR, (last_year or max((a["year"] for a in assets), default=FIRST_YEAR)) + 1)
    rows: dict[tuple, dict[int, str]] = {}
    for asset in assets:
        levels = ",".join(f"{p:g}" for p in sorted(asset["levels"], reverse=True)) if asset["levels"] else "-"
        key = (asset["frequency"], asset["level_type"], " ".join(asset["variables"]), levels)
        marks = rows.setdefault(key, {})
        mark = "#" if asset["complete"] else "+"
        if marks.get(asset["year"]) != "#":
            marks[asset["year"]] = mark
    index = pd.MultiIndex.from_tuples(sorted(rows), names=["frequency", "level_type", "variables", "levels"])
    return pd.DataFrame([[rows[key].get(y, ".") for y in years] for key in sorted(rows)], index=index, columns=years)


def _normalize(ds: xr.Dataset, frequency: str | None = None) -> xr.Dataset:
    """
    Give a CDS CARRA2 data set usable coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        A file as opened.
    frequency : str, optional
        Frequency of the file; ``"monthly"`` puts every step at the start of
        its month (see :func:`month_starts`).

    Returns
    -------
    xarray.Dataset
        The same fields with ``time`` holding the valid time, the pressure axis
        named ``pressure_level``, and projected ``x``/``y`` in metres.
    """
    if "time" in ds.dims and "valid_time" in ds.variables:
        valid = ds["valid_time"].values
        ds = ds.drop_vars(["time", "valid_time"]).assign_coords(time=("time", valid))
    if "time" in ds.dims and frequency == "monthly":
        ds = ds.assign_coords(time=("time", month_starts(pd.DatetimeIndex(ds["time"].values))))
    ds = ds.drop_vars([n for n in ("step", "surface", "valid_time", "time") if n in ds.variables and n not in ds.dims])
    vertical = next((n for n in VERTICAL_NAMES if n in ds.dims), None)
    if vertical and vertical != "pressure_level":
        ds = ds.rename({vertical: "pressure_level"})
    if ds.sizes["x"] == GRID_SIZE and ds.sizes["y"] == GRID_SIZE:
        x = GRID_ORIGIN + GRID_SPACING * np.arange(GRID_SIZE)
        y = x.copy()
    else:  # a subset: recover the axes from the cell centres
        from pism_terra.glacier.s4f_carra2 import projected_axes  # pylint: disable=import-outside-toplevel

        x, y = projected_axes(ds["latitude"].values, ds["longitude"].values)
    ds = ds.assign_coords(x=("x", x, {"units": "m"}), y=("y", y, {"units": "m"}))
    ds.attrs["crs"] = PROJ
    return ds


def _newest_first(assets: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Order duplicate files so the preferred one comes first.

    Parameters
    ----------
    assets : iterable of dict
        Asset records covering the same request and year.

    Returns
    -------
    list of dict
        Complete files before partial ones, files with a request digest before legacy ones.
    """
    return sorted(assets, key=lambda a: (not a["complete"], a["request_hash"] is None, a["path"]))


def open_assets(assets: Sequence[dict[str, Any]], variables: Sequence[str] | None = None) -> xr.Dataset:
    """
    Open catalogued CARRA2 files as one lazy data set.

    Files of the same fields are joined along time, the level splits of a
    pressure-level field are joined into one ``pressure_level`` axis, and the
    resulting groups are merged. Where two files hold the same fields, levels
    and year, one is used.

    Parameters
    ----------
    assets : sequence of dict
        Records from :meth:`Catalog.select_assets`, all of one frequency
        (static files may be mixed in) and one grid.
    variables : sequence of str, optional
        Keep only these variables (file or source names).

    Returns
    -------
    xarray.Dataset
        Dask-backed, in the files' own chunking.
    """
    if not assets:
        raise ValueError("no files match")
    frequencies = {a["frequency"] for a in assets} - {"static"}
    if len(frequencies) > 1:
        raise ValueError(f"files of several frequencies match ({sorted(frequencies)}); pass frequency=")
    shapes = {a["grid_shape"] for a in assets}
    if len(shapes) > 1:
        raise ValueError(f"files on several grids match ({sorted(shapes)}); pass grid_shape= or region=")

    wanted = set(variables) if variables else None
    # fields -> levels -> year -> candidate files
    groups: dict[tuple, dict[tuple, dict[Any, list]]] = {}
    for asset in assets:
        fields = tuple(asset["variables"])
        levels = tuple(asset["levels"] or ())
        groups.setdefault(fields, {}).setdefault(levels, {}).setdefault(asset["year"], []).append(asset)

    merged = []
    for fields, by_levels in groups.items():
        columns = []
        for levels, by_year in by_levels.items():
            parts = []
            for year in sorted(by_year, key=lambda y: (y is None, y)):
                chosen = _newest_first(by_year[year])[0]
                parts.append(
                    _normalize(
                        xr.open_dataset(chosen["path"], engine="h5netcdf", chunks={}, decode_timedelta=False),
                        chosen["frequency"],
                    )
                )
            if "time" in parts[0].dims:
                columns.append(xr.concat(parts, dim="time", data_vars="minimal", coords="minimal", compat="override"))
            else:
                columns.append(parts[0])
        if len(columns) > 1:
            columns = xr.align(*columns, join="inner", exclude=["pressure_level"])
            group = xr.concat(columns, dim="pressure_level", data_vars="minimal", coords="minimal", compat="override")
            group = group.sortby("pressure_level", ascending=False)
        else:
            group = columns[0]
        merged.append(group)
    ds = xr.merge(merged, join="outer", compat="override", combine_attrs="override")
    if wanted:
        keep = [n for n in ds.data_vars if n in wanted or SOURCE_NAMES.get(n) in wanted]
        ds = ds[keep or list(ds.data_vars)]
    return ds
