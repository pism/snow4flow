"""Cataloguing and opening CARRA2 files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snow4flow_db import Catalog, Database
from snow4flow_db.drivers import carra2

from .conftest import NX, NY, days, write_cds_file


@pytest.mark.parametrize(
    "name, variables, digest, year",
    [
        ("_cds_reanalysis-pan-carra-means_temperature_c16dd222_2000.nc", "temperature", "c16dd222", "2000"),
        ("_cds_reanalysis-pan-carra-means_2m_temperature_1986.nc", "2m_temperature", None, "1986"),
        ("_cds_reanalysis-pan-carra_orography_bd562f60_2005.nc", "orography", "bd562f60", "2005"),
        (
            "_cds_reanalysis-pan-carra-means_surface_net_solar_radiation_total_precipitation_d778ac42_2000.nc",
            "surface_net_solar_radiation_total_precipitation",
            "d778ac42",
            "2000",
        ),
    ],
)
def test_file_pattern(name, variables, digest, year):
    """
    Check that file names are taken apart into variables, request digest and year.

    Parameters
    ----------
    name : str
        File name.
    variables : str
        Variable part of the name.
    digest : str or None
        Request digest in the name; None for a legacy name without one.
    year : str
        Year in the name.
    """
    match = carra2.FILE_PATTERN.match(name)
    assert match is not None
    assert (match["variables"], match["hash"], match["year"]) == (variables, digest, year)


def test_file_pattern_rejects_partial_downloads():
    """Check that the name of a partial download is not taken for a file."""
    assert carra2.FILE_PATTERN.match("_cds_reanalysis-pan-carra-means_temperature_c16dd222_2002.part.nc") is None


def test_grid_constants_match_pism_terra():
    """Check that the grid constants are those of pism-terra."""
    s4f = pytest.importorskip("pism_terra.glacier.s4f_carra2")
    climate = pytest.importorskip("pism_terra.glacier.climate")
    assert (carra2.GRID_SPACING, carra2.GRID_ORIGIN, carra2.GRID_SIZE) == (
        s4f.GRID_SPACING,
        s4f.GRID_ORIGIN,
        s4f.GRID_SIZE,
    )
    assert carra2.PROJ.split() == climate.CARRA2_PROJ.split()
    assert carra2.FIRST_YEAR == s4f.FIRST_YEAR


def test_ingest_is_incremental(cache: Path, tmp_path: Path):
    """
    Check that ingesting again only records what was added, replaced or removed.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        assert carra2.ingest(catalog, cache) == {"added": 6, "unchanged": 0, "failed": 0, "removed": 0}
        assert carra2.ingest(catalog, cache) == {"added": 0, "unchanged": 6, "failed": 0, "removed": 0}

        # A new year arrives, one file is replaced, one disappears.
        stem = "_cds_reanalysis-pan-carra-means_temperature"
        write_cds_file(cache / "temperature" / f"{stem}_c16dd222_2002.nc", ["t"], days(2002), [1000.0, 500.0])
        write_cds_file(cache / "temperature" / f"{stem}_e5882db8_2001.nc", ["t"], days(2001), [950.0, 700.0])
        (cache / "orography" / "_cds_reanalysis-pan-carra_orography_bd562f60_2000.nc").unlink()
        assert carra2.ingest(catalog, cache) == {"added": 2, "unchanged": 4, "failed": 0, "removed": 1}
        assert all(a["complete"] for a in catalog.select_assets(variable="temperature"))


def test_records(cache: Path, tmp_path: Path):
    """
    Check what is recorded of complete, partial, legacy and static files.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    with Catalog(tmp_path / "snow4flow.db") as catalog:
        carra2.ingest(catalog, cache, root="test")
        assets = {Path(a["relpath"]).name: a for a in catalog.select_assets(dataset="carra2")}
    full = assets["_cds_reanalysis-pan-carra-means_temperature_c16dd222_2000.nc"]
    assert (full["frequency"], full["level_type"], full["levels"]) == ("daily", "pressure", [1000.0, 500.0])
    assert (full["time_start"], full["time_end"], full["n_times"]) == (
        "2000-01-01T00:00:00",
        "2000-12-31T00:00:00",
        366,
    )
    assert full["complete"] == 1 and full["grid_shape"] == f"{NY}x{NX}" and full["root"] == "test"
    partial = assets["_cds_reanalysis-pan-carra-means_temperature_e5882db8_2001.nc"]
    assert partial["complete"] == 0 and partial["n_times"] == 40
    legacy = assets["_cds_reanalysis-pan-carra-means_total_precipitation_1986.nc"]
    assert (legacy["frequency"], legacy["complete"], legacy["request_hash"]) == ("monthly", 1, None)
    assert "legacy" in legacy["notes"]
    static = assets["_cds_reanalysis-pan-carra_orography_bd562f60_2000.nc"]
    assert (static["frequency"], static["year"], static["complete"]) == ("static", None, 1)


def test_requests_are_identified(cache: Path, tmp_path: Path):
    """
    Check that a file is matched to the request it came from by its digest.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    pytest.importorskip("pism_terra.glacier.s4f_carra2")
    with Catalog(tmp_path / "snow4flow.db") as catalog:
        carra2.ingest(catalog, cache)
        (asset,) = catalog.select_assets(variable="t", time=("2000", "2000"), level_type="pressure")[1:]
    assert asset["request_name"] == "temperature_extra"
    assert asset["request"]["level_location"] == ["950", "925", "875", "850", "825", "700", "600"]
    assert asset["product_type"] == "analysis_based"


def test_coverage(cache: Path, tmp_path: Path):
    """
    Check the table of years covered per variable and level split.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    with Catalog(tmp_path / "snow4flow.db") as catalog:
        carra2.ingest(catalog, cache)
        table = carra2.coverage(catalog, last_year=2002)
    assert list(table.columns) == list(range(1985, 2003))
    assert "".join(table.loc[("daily", "pressure", "t", "1000,500")])[-3:] == "##."
    assert "".join(table.loc[("daily", "pressure", "t", "950,700")])[-3:] == "#+."
    assert table.loc[("monthly", "single", "tp", "-"), 1986] == "#"


def test_query_and_open(cache: Path, tmp_path: Path):
    """
    Check that a query finds the files and opens them as one lazy data set.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
    database = Database(db)
    result = database.query(dataset="carra2", variable="temperature", frequency="daily", time=("2000", "2000"))
    assert len(result) == 2 and len(result.files()) == 2
    ds = result.to_xarray()
    assert dict(ds.sizes) == {"time": 366, "pressure_level": 4, "y": NY, "x": NX}
    assert list(ds["pressure_level"].values) == [1000.0, 950.0, 700.0, 500.0]
    # ``time`` is the valid time, not the forecast reference time six hours earlier.
    assert str(ds["time"].values[0])[:13] == "2000-01-01T00"
    assert ds["x"].values[0] == carra2.GRID_ORIGIN + 100 * carra2.GRID_SPACING
    assert ds["y"].values[-1] == carra2.GRID_ORIGIN + (200 + NY - 1) * carra2.GRID_SPACING
    # Each level kept its own values through the join of the two level splits.
    np.testing.assert_allclose(ds["t"].isel(time=5, y=1, x=2).values, [1001.0, 951.0, 701.0, 501.0])
    assert ds["t"].chunks is not None

    both = database.query(dataset="carra2", variable="t", level_type="pressure").to_xarray()
    assert both.sizes["time"] == 366 + 40  # the years both level splits cover in common

    assert len(database.query(dataset="carra2", time=("1986-03", "1986-04"), frequency="monthly")) == 1
    assert len(database.query(dataset="carra2", time="1990")) == 1  # only the static orography
    with pytest.raises(ValueError, match="several frequencies"):
        database.query(dataset="carra2").to_xarray()


def test_duplicate_years_use_one_file(cache: Path, tmp_path: Path):
    """
    Check that of two files of the same year the one with a request digest is used.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    stem = "_cds_reanalysis-pan-carra-means_2m_temperature"
    write_cds_file(cache / "old" / f"{stem}_2000.nc", ["t2m"], days(2000), value=5.0)
    write_cds_file(cache / "2m_temperature" / f"{stem}_8924a312_2000.nc", ["t2m"], days(2000), value=7.0)
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
    ds = Database(db).query(dataset="carra2", variable="2m_temperature").to_xarray()
    assert ds.sizes["time"] == 366
    assert float(ds["t2m"].isel(time=0, y=0, x=0)) == 7.0  # the file with a request digest wins


def test_monthly_means_are_at_the_start_of_their_month(tmp_path: Path):
    """
    Check that forecast fields, stamped 12 h before the month, get the month's own date.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    root = tmp_path / "cds"
    stem = "_cds_reanalysis-pan-carra-means"
    for year in (1991, 1992):
        months = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
        write_cds_file(root / "t2m" / f"{stem}_2m_temperature_{year}.nc", ["t2m"], months)
        write_cds_file(
            root / "tp" / f"{stem}_total_precipitation_{year}.nc", ["tp"], months - pd.Timedelta(hours=12), value=year
        )
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        carra2.ingest(catalog, root, root="test")
        # A catalog from before the dates were moved is corrected by the next ingest, once.
        catalog.con.execute("UPDATE assets SET time_start = '1991-12-31T12:00:00' WHERE relpath LIKE 'tp/%1992.nc'")
        catalog.commit()
        assert carra2.ingest(catalog, root, root="test")["added"] == 1
        assert carra2.ingest(catalog, root, root="test")["added"] == 0
    database = Database(db)

    december = database.query(dataset="carra2", variable="tp", frequency="monthly", time="1992-12")
    assert [a["year"] for a in december.assets] == [1992]
    assert (december.assets[0]["time_start"], december.assets[0]["time_end"]) == (
        "1992-01-01T00:00:00",
        "1992-12-01T00:00:00",
    )

    ds = database.query(dataset="carra2", frequency="monthly").to_xarray()
    assert list(ds.indexes["time"]) == list(pd.date_range("1991-01-01", periods=24, freq="MS"))
    assert int(ds["tp"].isnull().sum()) == 0 and int(ds["t2m"].isnull().sum()) == 0
    assert (ds["tp"].sel(time="1992") == 1992).all() and ds.sel(time="1992").sizes["time"] == 12
