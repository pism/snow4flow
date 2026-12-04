"""The planning raster driver, on small synthetic GeoTIFFs."""

import sqlite3
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from snow4flow_db import Catalog, Database
from snow4flow_db.cli import main
from snow4flow_db.drivers import carra2, s4f_planning

REGION = "S4F_target_01"
NY, NX = 6, 8


def write_product(
    folder: Path, name: str, value: float, region: str = REGION, crs: str = "EPSG:5936", south_up: bool = True
) -> Path:
    """
    Write one planning product the way pism-s4f-planning lays it out.

    Parameters
    ----------
    folder : pathlib.Path
        The run's output folder.
    name : str
        Variable name.
    value : float
        Value of the southernmost row; each row to the north is one larger.
    region : str
        Region id.
    crs : str
        Projection.
    south_up : bool
        Store the southernmost row first, as the planning files do.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    path = folder / region / "input" / f"{region}_{name}.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (value + np.arange(NY, dtype="float32"))[:, None] * np.ones((1, NX), "float32")  # south to north
    if south_up:
        transform = Affine(100.0, 0.0, 1000.0, 0.0, 100.0, 2000.0)
    else:
        data, transform = data[::-1], Affine(100.0, 0.0, 1000.0, 0.0, -100.0, 2000.0 + NY * 100.0)
    profile = {"driver": "GTiff", "height": NY, "width": NX, "count": 1, "dtype": "float32"}
    with rasterio.open(path, "w", crs=crs, transform=transform, nodata=np.nan, **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(units="m")
    return path


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """
    Write two runs of one region, one per ice-thickness product, plus things that are not products.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.

    Returns
    -------
    pathlib.Path
        The folder holding the runs.
    """
    top = tmp_path / "ingest"
    for product, thickness in (("maffezzoli", 100.0), ("frank", 200.0)):
        write_product(top / product, "surface", 1000.0, south_up=product == "maffezzoli")
        write_product(top / product, "thickness", thickness)
        write_product(top / product, "bed", 1000.0 - thickness)
    (top / "maffezzoli" / REGION / "input" / f"{REGION}_bed.nc").write_bytes(b"not a tif")
    staging = top / "maffezzoli" / REGION / "staging"
    staging.mkdir()
    (staging / f"{REGION}_thickness.tif").write_bytes(b"staged")
    write_product(top / "maffezzoli", "odd", 1.0)
    return top


def test_ingest_records_region_product_and_grid(runs, tmp_path):
    """
    Check what is recorded of a planning raster, and that ingesting again changes nothing.

    Parameters
    ----------
    runs : pathlib.Path
        Folder holding the planning runs.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    with Catalog(tmp_path / "snow4flow.db") as catalog:
        counts = s4f_planning.ingest(catalog, runs)
        assert counts == {"added": 7, "unchanged": 0, "failed": 0, "removed": 0}
        assert s4f_planning.ingest(catalog, runs)["unchanged"] == 7
        assets = catalog.select_assets(dataset="s4f_planning", region=REGION, product="frank", variable="bed")
        (bed,) = assets
        assert bed["relpath"] == f"frank/{REGION}/input/{REGION}_bed.tif"
        assert (bed["crs"], bed["grid_shape"], bed["frequency"], bed["format"]) == (
            "EPSG:5936",
            "6x8",
            "static",
            "GTiff",
        )
        assert bed["bbox"] == [1000.0, 2000.0, 1800.0, 2600.0]
        # Region-specific files stay out of queries that do not ask for a region.
        assert catalog.select_assets(dataset="s4f_planning") == []
        odd = catalog.select_assets(region=REGION, variable="odd")[0]
        assert "not described" in odd["notes"] and "no overviews" in odd["notes"]
        units = {v["name"]: v["units"] for v in catalog.variables("s4f_planning")}
        assert units["thickness"] == "m"
        frank, maffezzoli = s4f_planning.coverage(catalog)
        assert (frank["product"], frank["variables"]) == ("frank", ["bed", "surface", "thickness"])
        assert maffezzoli["variables"] == ["bed", "odd", "surface", "thickness"]


def test_product_comes_from_the_folder_or_the_option(runs, tmp_path):
    """
    Check that the product is the run folder's name unless one is given.

    Parameters
    ----------
    runs : pathlib.Path
        Folder holding the planning runs.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    with Catalog(tmp_path / "a.db") as catalog:
        s4f_planning.ingest(catalog, runs / "frank")  # the run folder itself
        assert {a["product"] for a in catalog.select_assets(region="*")} == {"frank"}
    with Catalog(tmp_path / "b.db") as catalog:
        s4f_planning.ingest(catalog, runs / "frank", product="millan")
        assert {a["product"] for a in catalog.select_assets(region="*")} == {"millan"}


def test_open_is_lazy_south_to_north_and_needs_one_product(runs, tmp_path):
    """
    Check that rasters open lazily, south to north, and that products are not mixed.

    Parameters
    ----------
    runs : pathlib.Path
        Folder holding the planning runs.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    database = Database(db)
    ds = database.query(dataset="s4f_planning", region=REGION, product="maffezzoli").to_xarray()
    assert set(ds.data_vars) == {"bed", "odd", "surface", "thickness"} and ds["bed"].chunks is not None
    assert list(ds["y"].values[:2]) == [2050.0, 2150.0] and ds["x"].values[0] == 1050.0
    assert float(ds["surface"][0, 0] - ds["thickness"][0, 0]) == float(ds["bed"][0, 0]) == 900.0
    assert ds["thickness"].values[0, 0] == 100.0 and ds["thickness"].values[-1, 0] == 105.0
    assert ds.attrs["product"] == "maffezzoli" and ds.rio.crs.to_epsg() == 5936 and ds["bed"].attrs["units"] == "m"

    # Frank's surface is stored north-up in the fixture: it reads the same way round.
    frank = database.query(dataset="s4f_planning", region=REGION, product="frank", variable="surface").to_xarray()
    np.testing.assert_array_equal(frank["surface"].values, ds["surface"].values)

    both = database.query(dataset="s4f_planning", region=REGION)
    assert set(both.to_dataframe()["product"]) == {"frank", "maffezzoli"}
    with pytest.raises(ValueError, match="differs between products frank and maffezzoli"):
        both.to_xarray()
    # The surface is the same in every run, so it needs no product.
    assert set(database.query(dataset="s4f_planning", region=REGION, variable="surface").to_xarray().data_vars) == {
        "surface"
    }


def test_regions_do_not_mix(runs, tmp_path):
    """
    Check that rasters of different regions are not opened together.

    Parameters
    ----------
    runs : pathlib.Path
        Folder holding the planning runs.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    write_product(runs / "frank", "bed", 5.0, region="S4F_target_03", crs="EPSG:3413")
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
        assert {r["region"]: r["crs"] for r in s4f_planning.coverage(catalog)} == {
            REGION: "EPSG:5936",
            "S4F_target_03": "EPSG:3413",
        }
    with pytest.raises(ValueError, match="differ in region_key"):
        Database(db).query(dataset="s4f_planning", region="*", product="frank", variable="bed").to_xarray()


def test_shares_a_root_with_carra2_without_pruning_it(runs, cache, tmp_path):
    """
    Check that two data sets under one root leave each other's records alone.

    Parameters
    ----------
    runs : pathlib.Path
        Folder holding the planning runs.
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    # Both data sets under one storage root: scanning one must not drop the other's rows.
    top = tmp_path / "common"
    top.mkdir()
    cache.rename(top / "carra2")
    runs.rename(top / "s4f_planning")
    with Catalog(tmp_path / "snow4flow.db") as catalog:
        first = carra2.ingest(catalog, top, root="common")
        assert s4f_planning.ingest(catalog, top, root="common")["removed"] == 0
        assert carra2.ingest(catalog, top, root="common") == {**first, "added": 0, "unchanged": first["added"]}
        assert len(catalog.select_assets(dataset="s4f_planning", region="*")) == 7
        asset = catalog.select_assets(dataset="s4f_planning", region=REGION, product="frank", variable="bed")[0]
        assert s4f_planning.common_relpath(asset) == f"s4f_planning/frank/{REGION}/input/{REGION}_bed.tif"


def test_older_catalog_is_brought_up_to_date(runs, tmp_path, capsys):
    """
    Check that a catalog of an older schema is refused until ``init`` upgrades it.

    Parameters
    ----------
    runs : pathlib.Path
        Folder holding the planning runs.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    capsys : pytest.CaptureFixture
        Pytest's capture of what is printed.
    """
    db = tmp_path / "snow4flow.db"
    Catalog(db).close()
    con = sqlite3.connect(db)  # back to schema 1: without the two columns
    con.executescript("ALTER TABLE assets DROP COLUMN crs; ALTER TABLE assets DROP COLUMN product;")
    con.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    con.commit()
    con.close()
    with pytest.raises(RuntimeError, match="s4f-db init"):
        Catalog(db, readonly=True)
    assert main(["--db", str(db), "init"]) == 0
    assert main(["--db", str(db), "ingest", "s4f_planning", str(runs)]) == 0
    assert main(["--db", str(db), "ingest", "carra2", str(runs), "--product", "frank"]) == 1
    capsys.readouterr()
    assert main(["--db", str(db), "status"]) == 0
    out = capsys.readouterr().out
    assert f"{REGION}  frank  EPSG:5936  8 x 6" in out and "bed surface thickness" in out
    assert main(["--db", str(db), "list", "--dataset", "s4f_planning", "--product", "frank"]) == 0
    listed = capsys.readouterr().out
    assert "frank" in listed and "maffezzoli" not in listed
