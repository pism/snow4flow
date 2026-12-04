"""Synthetic files that mimic what the CDS delivers for CARRA2."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Transformer

from snow4flow_db.drivers import carra2

NY, NX = 4, 5


def write_cds_file(
    path: Path,
    names: list[str],
    times: pd.DatetimeIndex | None,
    levels: list[float] | None = None,
    value: float = 1.0,
    extra: int = 0,
) -> Path:
    """
    Write a small file laid out like a CDS CARRA2 download.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    names : list of str
        Field names.
    times : pandas.DatetimeIndex or None
        Valid times; None for a static field.
    levels : list of float, optional
        Pressure levels, hPa.
    value : float, default 1.0
        Base value of the fields; the level (if any) is added to it.
    extra : int, default 0
        Cells added to each side length of the grid, as for CARRA2's snow fields,
        which come on a slightly larger grid than the rest.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    nx, ny = NX + extra, NY + extra
    x = carra2.GRID_ORIGIN + carra2.GRID_SPACING * (100 + np.arange(nx))
    y = carra2.GRID_ORIGIN + carra2.GRID_SPACING * (200 + np.arange(ny))
    lon, lat = Transformer.from_crs(carra2.PROJ, "EPSG:4326", always_xy=True).transform(*np.meshgrid(x, y))
    coords: dict = {"latitude": (("y", "x"), lat), "longitude": (("y", "x"), lon), "step": 0.0}
    dims, shape = ["y", "x"], [ny, nx]
    if levels:
        coords["isobaricInhPa"] = ("isobaricInhPa", levels)
        dims, shape = ["isobaricInhPa", *dims], [len(levels), *shape]
    else:
        coords["surface"] = 0.0
    if times is not None:
        # ``time`` is the forecast reference time, a few hours before the valid time.
        coords["time"] = ("time", times - pd.Timedelta(hours=6))
        coords["valid_time"] = ("time", times)
        dims, shape = ["time", *dims], [len(times), *shape]
    else:
        coords["time"] = pd.Timestamp("2000-01-01")
        coords["valid_time"] = pd.Timestamp("2000-01-01")
    data = np.full(shape, value, dtype="float32")
    if levels:
        data += np.asarray(levels, dtype="float32").reshape([-1 if d == "isobaricInhPa" else 1 for d in dims])
    ds = xr.Dataset({n: (dims, data, {"units": "K", "long_name": n, "GRIB_stepType": "avgd"}) for n in names}, coords)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="h5netcdf")
    return path


def days(year: int, n: int | None = None) -> pd.DatetimeIndex:
    """
    Daily valid times of a year.

    Parameters
    ----------
    year : int
        The year.
    n : int, optional
        Keep only the first ``n`` days.

    Returns
    -------
    pandas.DatetimeIndex
        The days.
    """
    return pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")[:n]


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    """
    Build a CDS cache directory.

    It holds temperature on two level splits for 2000 and 2001 (2001 partial
    in one split), monthly precipitation under a legacy name, and orography.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.

    Returns
    -------
    pathlib.Path
        The cache directory.
    """
    root = tmp_path / "cds"
    stem = "_cds_reanalysis-pan-carra-means"
    for year in (2000, 2001):
        write_cds_file(
            root / "temperature" / f"{stem}_temperature_c16dd222_{year}.nc", ["t"], days(year), [1000.0, 500.0]
        )
    write_cds_file(root / "temperature" / f"{stem}_temperature_e5882db8_2000.nc", ["t"], days(2000), [950.0, 700.0])
    write_cds_file(root / "temperature" / f"{stem}_temperature_e5882db8_2001.nc", ["t"], days(2001, 40), [950.0, 700.0])
    months = pd.date_range("1986-01-01", periods=12, freq="MS")
    write_cds_file(root / "total_precipitation" / f"{stem}_total_precipitation_1986.nc", ["tp"], months)
    write_cds_file(root / "orography" / "_cds_reanalysis-pan-carra_orography_bd562f60_2000.nc", ["orog"], None)
    (root / "temperature" / f"{stem}_temperature_c16dd222_2002.part.nc").write_bytes(b"incomplete")
    return root


@pytest.fixture(autouse=True)
def no_remote_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep the viewer from reaching for ITS_LIVE on AWS during tests.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest's patching fixture.
    """
    from snow4flow_db.viewer import rasters  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(rasters, "REMOTE", {**rasters.REMOTE, "regions": {}})
