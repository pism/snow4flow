"""Copying catalogued files into one common root."""

from pathlib import Path

import pytest

from snow4flow_db import Catalog, Database
from snow4flow_db.consolidate import consolidate
from snow4flow_db.drivers import carra2, carra2_fetch

from .conftest import days, write_cds_file
from .test_carra2_fetch import FakeDownload, available

STEM = "_cds_reanalysis-pan-carra-means"


@pytest.fixture
def catalog(cache: Path, tmp_path: Path):
    """
    Catalogue the CDS cache as the root ``daily`` and two more files as the root ``other``.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.

    Yields
    ------
    Catalog
        The open catalog.
    """
    other = tmp_path / "other"
    write_cds_file(other / "2m_temperature" / f"{STEM}_2m_temperature_1986.nc", ["t2m"], days(1986))
    write_cds_file(
        other / "RGI2000-v7.0-C-01-04374" / "snow_depth" / f"{STEM}_snow_depth_c95eb53f_1986.nc", ["sde"], days(1986)
    )
    with Catalog(tmp_path / "snow4flow.db") as cat:
        carra2.ingest(cat, cache, root="daily")
        carra2.ingest(cat, other, root="other")
        yield cat


def test_consolidate_copies_into_the_common_layout(catalog, cache: Path, tmp_path: Path):
    """
    Check that files are copied into the common layout, once, and again if cut short.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    common = tmp_path / "s4f-data"
    result = consolidate(catalog, "s4f-data", common)
    assert (result["copied"], result["present"], result["failed"]) == (8, 0, {})
    assert (common / "carra2/daily/temperature" / f"{STEM}_temperature_c16dd222_2000.nc").exists()
    assert (common / "carra2/monthly/total_precipitation" / f"{STEM}_total_precipitation_1986.nc").exists()
    assert (common / "carra2/static/orography/_cds_reanalysis-pan-carra_orography_bd562f60_2000.nc").exists()
    assert (common / "carra2/daily/RGI2000-v7.0-C-01-04374/snow_depth" / f"{STEM}_snow_depth_c95eb53f_1986.nc").exists()
    assert not list(common.rglob("*.part"))
    # The sources are untouched and still catalogued, next to the copies.
    assert len(list(cache.rglob("_cds_*.nc"))) == 7
    copies = [a for a in catalog.select_assets(region="*") if a["root"] == "s4f-data"]
    assert len(copies) == 8 and len(catalog.select_assets(region="*")) == 16
    (regional,) = [a for a in copies if a["region_key"]]
    assert regional["region_key"] == "RGI2000-v7.0-C-01-04374"

    # Running again copies nothing; a file cut short is copied again.
    assert consolidate(catalog, "s4f-data", common)["copied"] == 0
    short = common / "carra2/static/orography/_cds_reanalysis-pan-carra_orography_bd562f60_2000.nc"
    short.write_bytes(b"cut short")
    again = consolidate(catalog, "s4f-data", common)
    assert (again["copied"], again["present"]) == (1, 7)


def test_drop_old_roots_leaves_one_copy_in_the_catalog(catalog, cache: Path, tmp_path: Path):
    """
    Check that dropping the old roots leaves only the copies catalogued, and usable.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    common = tmp_path / "s4f-data"
    result = consolidate(catalog, "s4f-data", common, drop_old_roots=True)
    assert result["dropped"] == ["daily", "other"]
    assert list(catalog.roots()) == ["s4f-data"]
    assert len(catalog.select_assets(region="*")) == 8
    assert len(list(cache.rglob("_cds_*.nc"))) == 7  # still on disk
    ds = Database(catalog.path).query(dataset="carra2", variable="t", time="2000").to_xarray()
    assert ds.sizes["pressure_level"] == 4

    # New downloads now land in the common layout, beside the copies.
    tasks = carra2_fetch.plan(catalog, names=["snow"], years=[2002], available=available(carra2_fetch.ALL_MONTHS))
    carra2_fetch.run(catalog, tasks, download=FakeDownload())
    assert (common / "carra2/daily/snow_depth" / f"{STEM}_snow_depth_0c19ef09_2002.nc").exists()
    assert (common / "carra2/monthly/snow_depth" / f"{STEM}_snow_depth_ce7171d7_2002.nc").exists()


def test_a_failed_copy_keeps_its_root(catalog, tmp_path: Path):
    """
    Check that a root with a file that could not be copied is not dropped.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """

    def copy(source: Path, target: Path) -> None:
        """
        Copy a file, failing for 2 m temperature.

        Parameters
        ----------
        source : pathlib.Path
            File to copy.
        target : pathlib.Path
            Where to.
        """
        if "2m_temperature" in source.name:
            raise OSError("disk went away")
        target.write_bytes(source.read_bytes())

    result = consolidate(catalog, "s4f-data", tmp_path / "s4f-data", drop_old_roots=True, copy=copy)
    assert len(result["failed"]) == 1 and result["dropped"] == ["daily"]
    assert sorted(catalog.roots()) == ["other", "s4f-data"]
