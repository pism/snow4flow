"""The viewer's web service, on the small synthetic grid."""

import base64
import io
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import shapely
from PIL import Image
from pyproj import Transformer
from starlette.testclient import TestClient

from snow4flow_db import Catalog
from snow4flow_db.drivers import carra2, s4f_planning
from snow4flow_db.outlines import import_outlines, outlines_dir
from snow4flow_db.viewer import api, create_app
from snow4flow_db.viewer.api import _chunk_around, _tiles

from .conftest import NX, NY, days, write_cds_file
from .test_s4f_planning import REGION, write_product


@pytest.fixture
def client(cache: Path, tmp_path: Path) -> TestClient:
    """
    Build a client of the viewer over the catalogued CDS cache.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.

    Returns
    -------
    starlette.testclient.TestClient
        The client.
    """
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
    return TestClient(create_app(db))


def test_page_is_served(client):
    """
    Check that the map page is served.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    response = client.get("/")
    assert response.status_code == 200 and "Snow4Flow data" in response.text


def test_catalog_lists_layers(client):
    """
    Check the layers and the grid extent the catalog reports.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    catalog = client.get("/api/catalog").json()
    layers = {layer["id"]: layer for layer in catalog["layers"]}
    assert list(layers) == ["daily:t:pressure", "monthly:tp:single", "static:orog:single"]
    daily = layers["daily:t:pressure"]
    assert daily["levels"] == [1000.0, 950.0, 700.0, 500.0] and daily["years"] == [2000, 2001]
    assert (daily["source_name"], daily["units"], daily["colormap"]) == ("temperature", "K", "RdYlBu_r")
    x0 = carra2.GRID_ORIGIN + 100 * carra2.GRID_SPACING
    y0 = carra2.GRID_ORIGIN + 200 * carra2.GRID_SPACING
    half = carra2.GRID_SPACING / 2
    assert catalog["extent"] == [x0 - half, y0 - half, x0 + (NX - 1) * 2500 + half, y0 + (NY - 1) * 2500 + half]


def test_field_reports_the_step_shown(client):
    """
    Check that a field reports the time step shown and its value range.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    query = {"frequency": "daily", "variable": "t", "date": "2000-07-15", "level": 700}
    info = client.get("/api/field", params=query).json()
    assert info["time"] == "2000-07-15T00:00:00" and info["units"] == "K"
    assert info["vmin"] == pytest.approx(701.0)
    monthly = client.get("/api/field", params={"frequency": "monthly", "variable": "tp", "date": "1986-03-01"}).json()
    assert monthly["time"] == "1986-03-01T00:00:00"
    static = client.get("/api/field", params={"frequency": "static", "variable": "orog"}).json()
    assert static["time"] is None


def test_neighbouring_steps_are_kept(client, monkeypatch):
    """
    Check that the day after one already shown needs no file.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    monkeypatch : pytest.MonkeyPatch
        Pytest's patching fixture.
    """
    query = {"frequency": "daily", "variable": "t", "date": "2000-07-15", "level": 700}
    client.get("/api/field", params=query)
    # The whole chunk of days came with it: the next day needs no file at all.
    monkeypatch.setattr(carra2, "open_assets", lambda *a, **k: pytest.fail("read the files again"))
    following = client.get("/api/field", params={**query, "date": "2000-07-16"}).json()
    assert following["time"] == "2000-07-16T00:00:00"


def test_missing_data_is_a_404_with_a_reason(client):
    """
    Check that data that is not there is a 404 with a reason, and a bad request a 400.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    gone = client.get("/api/field", params={"frequency": "daily", "variable": "t", "date": "1995-01-01", "level": 700})
    assert gone.status_code == 404 and "no daily t files" in gone.json()["error"]
    level = client.get("/api/field", params={"frequency": "daily", "variable": "t", "date": "2000-01-01", "level": 850})
    assert level.status_code == 404 and "no level 850" in level.json()["error"]
    # Only the first 40 days of 2001 exist for the second level split.
    late = client.get("/api/field", params={"frequency": "daily", "variable": "t", "date": "2001-06-01", "level": 950})
    assert late.status_code == 404
    assert client.get("/api/render", params={"variable": "t", "date": "2000-01-01", "level": 700}).status_code == 400


def test_render_draws_the_grid_and_leaves_the_rest_clear(client):
    """
    Check that an image is drawn over the grid and is clear beside it.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    catalog = client.get("/api/catalog").json()
    xmin, ymin, xmax, ymax = catalog["extent"]
    width = xmax - xmin
    # OpenLayers' WMS-style upper-case parameters; the box is the grid plus as much again to its east.
    query = {
        "frequency": "daily",
        "variable": "t",
        "date": "2000-07-15",
        "level": 700,
        "BBOX": f"{xmin},{ymin},{xmax + width},{ymax}",
        "WIDTH": 40,
        "HEIGHT": 16,
        "vmin": 0,
        "vmax": 1000,
    }
    response = client.get("/api/render", params=query)
    assert response.headers["content-type"] == "image/png"
    image = np.asarray(Image.open(io.BytesIO(response.content)))
    assert image.shape == (16, 40, 4)
    assert (image[:, :20, 3] == 255).all() and (image[:, 20:, 3] == 0).all()
    assert len(np.unique(image[:, :20, :3].reshape(-1, 3), axis=0)) == 1  # a uniform field is one colour


def test_views_in_a_regional_projection_are_warped(client, tmp_path):
    """
    Check fields, points and outlines in a regional projection.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    catalog = client.get("/api/catalog").json()
    assert list(catalog["views"]) == ["EPSG:5936", "EPSG:3413"] and "+lon_0=-150" in catalog["views"]["EPSG:5936"]
    xmin, ymin, xmax, ymax = catalog["extent"]
    to_view = Transformer.from_crs(carra2.PROJ, "EPSG:5936", always_xy=True)
    # A box in EPSG:5936 around the grid's centre, three grids wide: the grid is a turned patch in its middle.
    cx, cy = to_view.transform((xmin + xmax) / 2, (ymin + ymax) / 2)
    half = 1.5 * (xmax - xmin)
    query = {
        "frequency": "daily",
        "variable": "t",
        "date": "2000-07-15",
        "level": 700,
        "CRS": "EPSG:5936",
        "BBOX": f"{cx - half},{cy - half},{cx + half},{cy + half}",
        "WIDTH": 60,
        "HEIGHT": 60,
        "vmin": 0,
        "vmax": 1000,
    }
    image = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params=query).content)))
    drawn = image[..., 3] == 255
    assert drawn[30, 30] and not drawn[0].any() and not drawn[-1].any() and not drawn[:, 0].any()
    # 5 x 4 cells of 2.5 km in pixels of 625 m (the two projections differ in scale by under a percent).
    assert abs(drawn.sum() - 20 * 16) < 40
    rows = np.flatnonzero(drawn.any(axis=1))
    assert rows[-1] - rows[0] + 1 > 16  # turned by 120 degrees, so taller than the upright grid

    field = client.get("/api/field", params={**query, "bbox": query["BBOX"], "crs": "EPSG:5936"}).json()
    assert field["vmin"] == 701.0
    series = client.get(
        "/api/point",
        params={"frequency": "daily", "variable": "t", "level": 700, "crs": "EPSG:5936", "x": cx, "y": cy}
        | {"start": "2000-07-15", "end": "2000-07-15"},
    ).json()
    assert series["values"] == [701.0] and xmin < series["x"] < xmax

    assert client.get("/api/render", params={**query, "CRS": "EPSG:3857"}).status_code == 400

    frame = gpd.GeoDataFrame(
        {"rgi_id": ["RGI-C-1"]}, geometry=[shapely.box(-150.0, 62.0, -149.8, 62.1)], crs="EPSG:4326"
    )
    frame.to_file(tmp_path / "c.gpkg", driver="GPKG")
    import_outlines("complexes", tmp_path / "c.gpkg", outlines_dir(tmp_path / "snow4flow.db"))
    gx, gy = Transformer.from_crs("EPSG:4326", "EPSG:5936", always_xy=True).transform(-149.9, 62.05)
    box = f"{gx - 5e4},{gy - 5e4},{gx + 5e4},{gy + 5e4}"
    (feature,) = client.get("/api/outlines", params={"kind": "complexes", "crs": "EPSG:5936", "bbox": box}).json()[
        "features"
    ]
    ring = np.array(feature["geometry"]["coordinates"])
    assert np.abs(ring - [gx, gy]).max() < 1.5e4  # in EPSG:5936, around the point asked for
    assert client.get("/api/outlines", params={"kind": "complexes", "crs": "EPSG:4326", "bbox": box}).status_code == 400


def test_point_series(client):
    """
    Check the time series of the cell at a point.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    catalog = client.get("/api/catalog").json()
    xmin, ymin, _, _ = catalog["extent"]
    query = {
        "frequency": "daily",
        "variable": "t",
        "level": 1000,
        "x": xmin + 2600,  # second cell
        "y": ymin + 100,
        "start": "2000-12-30",
        "end": "2001-01-02",
    }
    series = client.get("/api/point", params=query).json()
    assert series["times"] == [f"{d}T00:00:00" for d in ("2000-12-30", "2000-12-31", "2001-01-01", "2001-01-02")]
    assert series["values"] == [1001.0] * 4
    assert series["x"] == xmin + 1250 + 2500 and 40 < series["latitude"] < 90


def test_outlines_are_imported_and_served_by_view(client, tmp_path):
    """
    Check that outlines are imported, clipped to the view and simplified to suit it.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    assert client.get("/api/catalog").json()["outlines"] == []
    assert client.get("/api/outlines", params={"kind": "glaciers", "bbox": "0,0,1,1"}).status_code == 404
    assert client.get("/api/outlines", params={"kind": "moraines", "bbox": "0,0,1,1"}).status_code == 400

    # Two glaciers in geographic coordinates with a height, as the RGI files have them.
    def square(lon, lat):
        """
        Make a glacier outline with a height.

        Parameters
        ----------
        lon : float
            Longitude of its south-west corner.
        lat : float
            Latitude of its south-west corner.

        Returns
        -------
        shapely.Polygon
            A box of 0.2 by 0.1 degrees.
        """
        return shapely.Polygon(
            [(lon, lat, 9.0), (lon + 0.2, lat, 9.0), (lon + 0.2, lat + 0.1, 9.0), (lon, lat + 0.1, 9.0)]
        )

    frame = gpd.GeoDataFrame(
        {"rgi_id": ["RGI-G-1", "RGI-G-2"], "glac_name": ["Near", None], "area_km2": [5.0, 6.0], "utm_zone": [6, 33]},
        geometry=[square(-150.0, 62.0), square(16.0, 78.0)],
        crs="EPSG:4326",
    )
    source = tmp_path / "g.gpkg"
    frame.to_file(source, driver="GPKG")
    written = import_outlines("glaciers", source, outlines_dir(tmp_path / "snow4flow.db"))
    assert written["features"] == 2 and written["path"].name == "glaciers.gpkg"
    with pytest.raises(ValueError, match="unknown outline set"):
        import_outlines("moraines", source, tmp_path / "elsewhere")

    assert client.get("/api/catalog").json()["outlines"] == [{"kind": "glaciers", "label": "Glaciers (-G-)"}]
    x, y = Transformer.from_crs("EPSG:4326", carra2.PROJ, always_xy=True).transform(-149.9, 62.05)
    near = client.get("/api/outlines", params={"kind": "glaciers", "bbox": f"{x - 5e4},{y - 5e4},{x + 5e4},{y + 5e4}"})
    (feature,) = near.json()["features"]
    assert feature["properties"] == {"rgi_id": "RGI-G-1", "glac_name": "Near", "area_km2": 5.0}
    ring = feature["geometry"]["coordinates"]
    assert feature["geometry"]["type"] == "LineString" and len(ring) == 5
    assert len(ring[0]) == 2 and abs(ring[0][0] - x) < 2e4  # two-dimensional, in the map projection
    assert near.json()["tolerance"] == 50.0
    # A box across the glacier gets only the part of the outline inside it.
    part = client.get("/api/outlines", params={"kind": "glaciers", "bbox": f"{x - 5e4},{y - 5e4},{x},{y}"})
    inside = np.array(part.json()["features"][0]["geometry"]["coordinates"], dtype=float).reshape(-1, 2)
    assert inside[:, 0].max() <= x + 1 and inside[:, 1].max() <= y + 1  # whole metres
    # A wide view takes the coarsest level, which leaves out what is too small to see.
    far = client.get("/api/outlines", params={"kind": "glaciers", "bbox": f"{x - 6e6},{y - 6e6},{x + 6e6},{y + 6e6}"})
    assert far.json()["tolerance"] == 5000.0
    assert [f["properties"]["rgi_id"] for f in far.json()["features"]] == ["RGI-G-1"]


def test_colorbar(client):
    """
    Check the size of the colour bar image.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    """
    response = client.get("/api/colorbar", params={"colormap": "Blues"})
    assert Image.open(io.BytesIO(response.content)).size == (256, 12)


def test_chunk_arithmetic():
    """Check which chunks cover an index range."""
    sizes = (319, 319, 319, 43)
    assert _tiles(sizes, 0, 318) == [(0, 319)]
    assert _tiles(sizes, 300, 640) == [(0, 319), (319, 638), (638, 957)]
    assert _tiles(sizes, 990, 999) == [(957, 1000)]
    assert _chunk_around((41, 41, 41), 41, 41) == (41, 82)


def test_only_the_tiles_in_view_are_read(client, monkeypatch):
    """
    Check that a view reads the tiles it touches, and none if it misses the grid.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        Client of the viewer over the CDS cache.
    monkeypatch : pytest.MonkeyPatch
        Pytest's patching fixture.
    """
    viewer_tiles = []
    original = api.Viewer.field

    def spy(self, *args, **kwargs):
        """
        Read a field and note the shape of what was read.

        Parameters
        ----------
        self : Viewer
            The viewer.
        *args : tuple
            Passed to :meth:`Viewer.field`.
        **kwargs : dict
            Passed to :meth:`Viewer.field`.

        Returns
        -------
        dict
            The field.
        """
        entry = original(self, *args, **kwargs)
        viewer_tiles.append(entry["values"].shape)
        return entry

    monkeypatch.setattr(api.Viewer, "field", spy)
    extent = client.get("/api/catalog").json()["extent"]
    query = {"frequency": "daily", "variable": "t", "date": "2000-07-15", "level": 700}
    inside = client.get("/api/field", params={**query, "bbox": ",".join(map(str, extent))}).json()
    assert inside["vmin"] == pytest.approx(701.0)
    # A view that misses the grid reads nothing and draws nothing.
    away = {**query, "bbox": "3000000,3000000,3100000,3100000", "width": 8, "height": 8}
    image = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params=away).content)))
    assert (image[..., 3] == 0).all()
    assert viewer_tiles == [(NY, NX), (1, 1)]


def test_planning_rasters_are_layers_drawn_north_up(cache, tmp_path):
    """
    Check that planning rasters are layers, drawn north-up whichever way they are stored.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "thickness", 10.0)  # stored south-up: 10 in the south, 15 in the north
    write_product(runs / "frank", "thickness", 110.0, south_up=False)
    write_product(runs / "frank", "dh", -3.0)
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    layers = {layer["id"]: layer for layer in client.get("/api/catalog").json()["layers"]}
    assert "daily:t:pressure" in layers and layers["daily:t:pressure"]["dataset"] == "carra2"
    thickness = layers[f"planning:{REGION}:maffezzoli:thickness"]
    assert (thickness["dataset"], thickness["region"], thickness["product"], thickness["crs"]) == (
        "s4f_planning",
        REGION,
        "maffezzoli",
        "EPSG:5936",
    )
    assert (thickness["frequency"], thickness["units"], thickness["colormap"], thickness["levels"]) == (
        "static",
        "m",
        "viridis",
        [],
    )
    assert -180 <= thickness["center"][0] <= 180 and 40 < thickness["center"][1] < 90

    which = {"dataset": "s4f_planning", "region": REGION, "product": "maffezzoli", "variable": "thickness"}
    # The raster's own box (8 x 6 cells of 100 m) plus as much again to its east, in its own projection.
    view = {"crs": "EPSG:5936", "bbox": "1000,2000,2600,2600"}
    info = client.get("/api/field", params={**which, **view}).json()
    assert info["time"] is None and info["units"] == "m" and 10.0 <= info["vmin"] < info["vmax"] <= 15.0

    query = {**which, **view, "width": 16, "height": 6, "vmin": 10, "vmax": 15, "colormap": "Greys"}
    image = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params=query).content)))
    assert (image[:, :8, 3] == 255).all() and (image[:, 8:, 3] == 0).all()
    # Greys runs white to black: the top (north) row holds the largest values, so it is the darkest.
    assert image[0, 0, 0] < image[2, 0, 0] < image[5, 0, 0]
    # The other product, stored north-up, comes out the same way round.
    other = {**query, "product": "frank", "vmin": 110, "vmax": 115}
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(client.get("/api/render", params=other).content))), image
    )

    # Warped into the whole-Arctic map's projection it still lands somewhere inside its box.
    to_native = Transformer.from_crs("EPSG:5936", carra2.PROJ, always_xy=True)
    x, y = to_native.transform(1400.0, 2300.0)
    arctic = {
        **which,
        "crs": "CARRA2",
        "bbox": f"{x - 1000},{y - 1000},{x + 1000},{y + 1000}",
        "width": 40,
        "height": 40,
    }
    warped = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params=arctic).content)))[..., 3] > 0
    assert warped[20, 20] and not warped[0, 0] and 0.1 < warped.mean() < 0.4

    point = client.get("/api/point", params={**which, "crs": "EPSG:5936", "x": 1050, "y": 2550}).json()
    assert point["values"] == [15.0] and point["times"] == [] and 40 < point["latitude"] < 90
    outside = client.get("/api/point", params={**which, "crs": "EPSG:5936", "x": 5000, "y": 2550}).json()
    assert outside["values"] == [None]

    signed = client.get("/api/field", params={**which, "product": "frank", "variable": "dh", **view}).json()
    assert signed["vmin"] == -signed["vmax"]  # elevation change is coloured around zero
    assert client.get("/api/render", params={**query, "product": "millan"}).status_code == 404
    assert client.get("/api/render", params={**query, "crs": "EPSG:3857"}).status_code == 400


def test_its_live_speeds_are_layers_read_from_their_url(cache, tmp_path, monkeypatch):
    """
    Check that ITS_LIVE speeds are layers without being in the catalog, shown on ice only.

    A region whose file is missing is left out.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest's patching fixture.
    """
    import rasterio  # pylint: disable=import-outside-toplevel
    from rasterio.transform import from_origin  # pylint: disable=import-outside-toplevel

    from snow4flow_db.viewer import rasters  # pylint: disable=import-outside-toplevel

    speed = np.full((40, 60), 250, dtype="int16")
    speed[:, :10] = -32767
    profile = {"driver": "GTiff", "width": 60, "height": 40, "count": 1, "dtype": "int16", "nodata": -32767}
    ice = np.ones((40, 60), dtype="uint8")
    ice[:, 45:] = 0  # the speed has values here, but there is no ice
    where = {"crs": "EPSG:3413", "transform": from_origin(600_000.0, -900_000.0, 120.0, 120.0)}
    with rasterio.open(tmp_path / "its_07_v.tif", "w", **where, **profile) as out:
        out.write(speed, 1)
    with rasterio.open(
        tmp_path / "its_07_landice.tif", "w", **where, **{**profile, "dtype": "uint8", "nodata": 0}
    ) as out:
        out.write(ice, 1)
    for name, component in (("vx", 30), ("vy", -40)):
        with rasterio.open(tmp_path / f"its_07_{name}.tif", "w", **where, **profile) as out:
            out.write(np.where(speed == -32767, speed, component).astype("int16"), 1)
    remote = {
        "url": str(tmp_path / "its_{region}_{field}.tif"),
        "field": "v",
        "mask": "landice",
        "product": "v2.1",
        "regions": {"01": "Alaska", "07": "Svalbard"},
    }
    monkeypatch.setattr(rasters, "REMOTE", remote)

    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
    client = TestClient(create_app(db))

    layers = [layer for layer in client.get("/api/catalog").json()["layers"] if layer["dataset"] == "its_live"]
    assert [layer["id"] for layer in layers] == [f"its_live:{name}" for name in rasters.ITS_LIVE_VARIABLES]
    assert layers[0]["regions"] == {"07": "Svalbard"}  # region 01 has no file
    assert (layers[0]["frequency"], layers[0]["crs"], layers[0]["units"]) == ("static", "EPSG:3413", "m year^-1")

    assert (layers[0]["colormap"], layers[0]["range"]) == ("cmg.speed", [10.0, 1000.0])
    assert client.get("/api/colorbar", params={"colormap": "cmg.speed"}).status_code == 200

    chosen = {"dataset": "its_live", "variable": "v"}  # every region there is, as one layer
    info = client.get("/api/field", params=chosen).json()
    assert info["vmin"] == info["vmax"] == 250.0 or info["vmin"] <= 250.0 <= info["vmax"]

    view = {"bbox": "600000,-904800,607200,-900000", "crs": "EPSG:3413", "width": "60", "height": "40"}
    image = client.get("/api/render", params={**chosen, **view})
    assert image.status_code == 200
    alpha = np.array(Image.open(io.BytesIO(image.content)).convert("RGBA"))[..., 3]
    assert alpha[:, :8].max() == 0 and alpha[:, 12:43].min() == 255  # nodata is clear
    assert alpha[:, 47:].max() == 0  # and so is everything off the ice

    at = client.get("/api/point", params={**chosen, "x": "605000", "y": "-902000", "crs": "EPSG:3413"}).json()
    assert at["values"] == [250.0]
    off = client.get("/api/point", params={**chosen, "x": "606600", "y": "-902000", "crs": "EPSG:3413"}).json()
    assert off["values"] == [None]

    # The velocity for the flow lines: as stored where the map is in the mosaic's projection ...
    def vectors(crs: str, bbox: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Ask for the velocity field of a view.

        Parameters
        ----------
        crs : str
            Projection of the view.
        bbox : str
            Its bounding box.

        Returns
        -------
        tuple of numpy.ndarray
            The components along the view's axes.
        """
        answer = client.get("/api/flow", params={"bbox": bbox, "crs": crs, "width": "60", "height": "40"}).json()
        u, v = (np.frombuffer(base64.b64decode(answer[name]), "<f4").reshape(40, 60) for name in ("u", "v"))
        return u, v

    u, v = vectors("EPSG:3413", view["bbox"])
    assert np.isnan(u[:, :8]).all() and np.isnan(u[:, 47:]).all()  # no value, and off the ice
    assert np.allclose(u[:, 12:43], 30.0) and np.allclose(v[:, 12:43], -40.0)
    # ... and turned where it is in another.
    corners = Transformer.from_crs("EPSG:3413", "EPSG:5936", always_xy=True).transform_bounds(
        600_000.0, -904_800.0, 607_200.0, -900_000.0
    )
    u, v = vectors("EPSG:5936", ",".join(str(c) for c in corners))
    moving = np.isfinite(u)
    assert moving.any() and (v[moving] > 30.0).all()  # the two projections are about 105 degrees apart
    # Map units per year, so the speed changes by the few per cent the two map scales differ.
    assert np.allclose(np.hypot(u[moving], v[moving]), 50.0, rtol=0.05)
    assert client.get("/api/render", params={**chosen, **view, "region": "01"}).status_code == 404


def test_fields_on_another_grid_are_layers_too(cache, tmp_path):
    """
    A variable whose files are on a grid of their own, like CARRA2's snow fields, is listed and drawn.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    stem = "_cds_reanalysis-pan-carra-means"
    write_cds_file(
        cache / "snow_depth" / f"{stem}_snow_depth_0c19ef09_2000.nc", ["sde"], days(2000), value=2.5, extra=3
    )
    db = tmp_path / "snow4flow.db"
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
    client = TestClient(create_app(db))

    described = client.get("/api/catalog").json()
    layers = {layer["id"]: layer for layer in described["layers"]}
    assert layers["daily:sde:single"]["years"] == [2000]
    assert "daily:t:pressure" in layers  # the fields on the main grid are still there

    chosen = {"frequency": "daily", "variable": "sde", "date": "2000-01-10"}
    info = client.get("/api/field", params=chosen).json()
    assert info["vmin"] == 2.5  # a constant field; the upper limit is padded
    left, bottom, right, top = described["extent"]
    view = {"bbox": f"{left},{bottom},{right},{top}", "width": "64", "height": "64"}
    assert client.get("/api/render", params={**chosen, **view}).status_code == 200


def test_a_file_that_cannot_be_read_is_reported_as_json(cache, tmp_path):
    """
    Check that a catalogued raster that has gone missing is reported as a JSON error.

    Parameters
    ----------
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "bed", 10.0)
    with Catalog(db) as catalog:
        carra2.ingest(catalog, cache)
        s4f_planning.ingest(catalog, runs)
    for path in runs.rglob("*.tif"):
        path.unlink()
    client = TestClient(create_app(db))

    which = {"dataset": "s4f_planning", "region": REGION, "product": "maffezzoli", "variable": "bed"}
    response = client.get("/api/field", params={**which, "crs": "EPSG:5936", "bbox": "1000,2000,2600,2600"})
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert "bed" in response.json()["error"]


def test_surface_elevation_is_one_layer_over_the_regions(tmp_path):
    """
    Check that the surface elevation is a layer of its own, drawn for one region or for all.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    other = "S4F_target_03"
    write_product(runs / "frank", "surface", 100.0)
    write_product(runs / "maffezzoli", "surface", 500.0)  # the same region from a later run by name: not used
    write_product(runs / "maffezzoli", "surface", 900.0, region=other, crs="EPSG:3413")
    write_product(runs / "maffezzoli", "dh", -3.0)
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    layers = {layer["id"]: layer for layer in client.get("/api/catalog").json()["layers"]}
    assert f"planning:{REGION}:maffezzoli:dh" in layers
    assert not [name for name in layers if name.startswith("planning:") and name.endswith(":surface")]
    surface = layers["surface"]
    assert (surface["dataset"], surface["variable"], surface["colormap"]) == ("surface", "surface", "cmg.aktopo")
    assert surface["units"] == "m" and sorted(surface["regions"]) == [REGION, other]
    assert surface["range"] == [0.0, 3500.0]

    # Both test rasters fill the same box of coordinates, each in its own projection.
    which = {"dataset": "surface", "variable": "surface"}
    at = {"x": 1400.0, "y": 2300.0}
    first = client.get("/api/point", params={**which, **at, "region": REGION, "crs": "EPSG:5936"}).json()
    assert 100.0 <= first["values"][0] <= 105.0
    second = client.get("/api/point", params={**which, **at, "region": other, "crs": "EPSG:3413"}).json()
    assert 900.0 <= second["values"][0] <= 905.0
    # Without a region every raster is tried: the one the point falls on answers.
    assert client.get("/api/point", params={**which, **at, "crs": "EPSG:3413"}).json()["values"] == second["values"]
    # A region alone shows nothing of the others.
    assert client.get("/api/point", params={**which, **at, "region": REGION, "crs": "EPSG:3413"}).json()["values"] == [
        None
    ]

    view = {"crs": "EPSG:3413", "bbox": "1000,2000,1800,2600"}
    info = client.get("/api/field", params={**which, **view}).json()
    assert info["units"] == "m" and 900.0 <= info["vmin"] < info["vmax"] <= 905.0
    image = client.get("/api/render", params={**which, **view, "width": 8, "height": 6, "vmin": 900, "vmax": 905})
    assert (np.asarray(Image.open(io.BytesIO(image.content)))[..., 3] == 255).all()
    assert client.get("/api/field", params={**which, **view, "region": "S4F_target_07"}).status_code == 404


def test_basal_topography_is_one_layer_per_thickness_product(tmp_path):
    """
    Check that the basal topography is a layer of its own, read for one ice-thickness product.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "frank", "bed", 100.0)
    write_product(runs / "maffezzoli", "bed", 500.0)
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    layers = {layer["id"]: layer for layer in client.get("/api/catalog").json()["layers"]}
    assert not [name for name in layers if name.startswith("planning:")]
    bed = layers["bed"]
    assert (bed["dataset"], bed["colormap"], bed["units"]) == ("bed", "cmg.akbathtopo", "m")
    assert bed["range"] == [-2000.0, 3500.0]
    assert bed["products"] == ["maffezzoli", "frank"] and list(bed["regions"]) == [REGION]

    which = {"dataset": "bed", "variable": "bed", "x": 1400.0, "y": 2300.0, "crs": "EPSG:5936"}
    values = {
        name: client.get("/api/point", params={**which, **more}).json()["values"][0]
        for name, more in {
            "default": {},
            "maffezzoli": {"product": "maffezzoli", "region": REGION},
            "frank": {"product": "frank"},
        }.items()
    }
    assert 500.0 <= values["default"] <= 505.0  # Maffezzoli unless told otherwise
    assert values["maffezzoli"] == values["default"] and 100.0 <= values["frank"] <= 105.0
    assert client.get("/api/point", params={**which, "product": "millan"}).status_code == 404


def test_heights_are_a_grid_of_numbers(tmp_path):
    """
    Check that ``/api/heights`` sends a static raster over a box, with NaN outside it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "surface", 100.0)  # 100 in the south, 105 in the north
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    # The raster's own box (8 x 6 cells of 100 m) plus as much again to its east.
    query = {"dataset": "surface", "variable": "surface", "crs": "EPSG:5936", "bbox": "1000,2000,2600,2600"}
    grid = client.get("/api/heights", params={**query, "width": 16, "height": 6}).json()
    assert (grid["width"], grid["height"], grid["bbox"]) == (16, 6, [1000.0, 2000.0, 2600.0, 2600.0])
    values = np.frombuffer(base64.b64decode(grid["values"]), "<f4").reshape(6, 16)
    assert np.isfinite(values[:, :8]).all() and np.isnan(values[:, 8:]).all()
    assert values[0, 0] > values[5, 0] and 100.0 <= values.min(where=np.isfinite(values), initial=np.inf)  # north first
    assert client.get("/api/heights", params={"dataset": "surface", "variable": "surface"}).status_code == 400


def test_glacier_surface_is_one_layer_in_one_colour(tmp_path):
    """
    Check that the surface inside the glacier outlines is a layer of its own, drawn white.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "surface_clipped", 100.0)
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    layers = {layer["id"]: layer for layer in client.get("/api/catalog").json()["layers"]}
    assert list(layers) == ["surface_clipped"]
    assert (layers["surface_clipped"]["dataset"], layers["surface_clipped"]["colormap"]) == ("surface_clipped", "white")

    # The raster's own box (8 x 6 cells of 100 m) plus as much again to its east.
    query = {"dataset": "surface_clipped", "variable": "surface_clipped", "crs": "EPSG:5936"}
    view = {"bbox": "1000,2000,2600,2600", "width": 16, "height": 6, "colormap": "white"}
    image = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params={**query, **view}).content)))
    assert (image[:, :8] == 255).all() and (image[:, 8:, 3] == 0).all()
    strip = np.asarray(Image.open(io.BytesIO(client.get("/api/colorbar", params={"colormap": "white"}).content)))
    assert (strip == 255).all()


def test_a_small_glacier_survives_a_wide_view(tmp_path):
    """
    Check that one cell with a value among empty ones is still drawn in a view of a wide area.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    import rasterio  # pylint: disable=import-outside-toplevel

    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    path = write_product(runs / "maffezzoli", "surface_clipped", 100.0)
    with rasterio.open(path, "r+") as file:
        values = np.full(file.shape, np.nan, "float32")
        values[2, 3] = 1200.0
        file.nodata = np.nan
        file.write(values, 1)
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    query = {"dataset": "surface_clipped", "variable": "surface_clipped", "crs": "EPSG:5936", "colormap": "white"}
    # The raster is 800 m across; a pixel of this view is about as wide.
    wide = {"bbox": "-20000,-10000,30000,15000", "width": 64, "height": 32}
    image = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params={**query, **wide}).content)))
    assert 1 <= (image[..., 3] > 0).sum() <= 4
    close = {"bbox": "1000,2000,1800,2600", "width": 8, "height": 6}
    image = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params={**query, **close}).content)))
    assert (image[..., 3] > 0).sum() == 1


def test_heights_can_be_drawn_as_a_shaded_relief(tmp_path):
    """
    Check that ``hillshade`` darkens slopes turned away from the north-western sun, and only on heights.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "surface_clipped", 100.0)  # rising to the north: the slope faces south
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    query = {"dataset": "surface_clipped", "variable": "surface_clipped", "crs": "EPSG:5936", "colormap": "white"}
    view = {"bbox": "1000,2000,2600,2600", "width": 16, "height": 6}
    flat = np.asarray(Image.open(io.BytesIO(client.get("/api/render", params={**query, **view}).content)))
    shaded = np.asarray(
        Image.open(io.BytesIO(client.get("/api/render", params={**query, **view, "hillshade": 50}).content))
    )
    assert (flat[:, :8] == 255).all()
    assert (shaded[:, :8, :3] < 255).all() and (shaded[:, :8, 3] == 255).all()  # darker, still opaque
    assert (shaded[..., 3] == flat[..., 3]).all()


def test_hillshade_is_lit_from_the_north_west():
    """Check the direction of the light and that flat ground keeps its colour."""
    rows, columns = np.indices((5, 5), dtype=float)
    spacing = (1.0, 1.0)
    assert np.allclose(api.hillshade(np.zeros((5, 5)), spacing), 1.0)
    facing_west = api.hillshade(columns, spacing)  # rising to the east
    facing_east = api.hillshade(-columns, spacing)
    facing_north = api.hillshade(rows, spacing)  # rows run south: rising to the south
    assert (facing_west > 1.0).all() and (facing_east < 1.0).all() and (facing_north > 1.0).all()
    assert np.allclose(api.hillshade(np.full((3, 3), np.nan), spacing), 1.0)


def test_a_file_that_stops_reading_is_opened_again(tmp_path):
    """
    Check that a raster read through a kept-open file that has gone bad is read again from a fresh one.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "surface", 100.0)
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    rasters = api.Viewer(db).rasters
    asset = rasters.asset(None, None, "surface", dataset="surface")
    bbox = (1000.0, 2000.0, 1800.0, 2600.0)
    first = rasters.image(asset, bbox, "EPSG:5936", 8, 6)
    assert np.isfinite(first).all()

    # Break every file kept open, as a drive that stops answering reads would.
    opened = list(rasters._open.values())  # pylint: disable=protected-access
    assert opened
    for source in opened:
        source.close()

    assert np.array_equal(rasters.image(asset, bbox, "EPSG:5936", 8, 6), first)
    assert 100.0 <= rasters.value(asset, 1400.0, 2300.0, "EPSG:5936")["value"] <= 106.0
    assert all(source.closed for source in opened)  # the broken ones were let go, not reused


def test_relief_is_the_shading_alone_in_greys(tmp_path):
    """
    Check that ``relief`` draws only the shading of heights, in greys, and refuses other layers.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    write_product(runs / "maffezzoli", "surface", 100.0)  # rising to the north: the slope faces south
    write_product(runs / "maffezzoli", "dh", -3.0)
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    view = {"crs": "EPSG:5936", "bbox": "1000,2000,2600,2600", "width": 16, "height": 6}
    surface = {"dataset": "surface", "variable": "surface"}
    image = np.asarray(
        Image.open(io.BytesIO(client.get("/api/render", params={**surface, **view, "relief": 50}).content))
    )
    inside, outside = image[:, :8], image[:, 8:]
    assert (inside[..., 0] == inside[..., 1]).all() and (inside[..., 1] == inside[..., 2]).all()  # grey
    assert (inside[..., :3] < 255).all() and (inside[..., 3] == 255).all()  # darker than flat ground
    assert (outside[..., 3] == 0).all()
    flat = np.asarray(
        Image.open(io.BytesIO(client.get("/api/render", params={**surface, **view, "relief": 0.001}).content))
    )
    assert (flat[:, :8, :3] == 255).all()  # all but flat: white, which a multiply leaves alone

    planning = {"dataset": "s4f_planning", "region": REGION, "product": "maffezzoli", "variable": "dh"}
    assert client.get("/api/render", params={**planning, **view, "relief": 1}).status_code == 400


def test_a_planning_raster_without_a_region_is_read_from_every_region(tmp_path):
    """
    Check that a planning raster asked for without a region covers every region.

    The elevation change is asked for this way on the whole-domain map.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    db = tmp_path / "snow4flow.db"
    runs = tmp_path / "ingest"
    other = "S4F_target_03"
    write_product(runs / "maffezzoli", "dh", -3.0)
    write_product(runs / "maffezzoli", "dh", 2.0, region=other, crs="EPSG:3413")
    with Catalog(db) as catalog:
        s4f_planning.ingest(catalog, runs)
    client = TestClient(create_app(db))

    which = {"dataset": "s4f_planning", "variable": "dh", "product": "maffezzoli"}
    at = {"x": 1400.0, "y": 2300.0}
    # Both test rasters fill the same box of coordinates, each in its own projection.
    # Each row to the north is one larger, so the same point is 5 apart in the two.
    first = client.get("/api/point", params={**which, **at, "region": REGION, "crs": "EPSG:5936"}).json()
    second = client.get("/api/point", params={**which, **at, "crs": "EPSG:3413"}).json()
    assert second["values"][0] == pytest.approx(first["values"][0] + 5.0)
    # Without a region every raster is tried: the one the point falls on answers.
    assert client.get("/api/point", params={**which, **at, "crs": "EPSG:5936"}).json()["values"] == first["values"]
    view = {"crs": "EPSG:3413", "bbox": "1000,2000,1800,2600", "width": 8, "height": 6, "vmin": -5, "vmax": 5}
    image = client.get("/api/render", params={**which, **view})
    assert (np.asarray(Image.open(io.BytesIO(image.content)))[..., 3] == 255).all()
