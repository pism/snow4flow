"""Planning and running CARRA2 downloads, with the CDS and the downloads faked."""

from pathlib import Path

import pandas as pd
import pytest

from snow4flow_db import Catalog
from snow4flow_db.drivers import carra2, carra2_fetch

from .conftest import days, write_cds_file

pytest.importorskip("pism_terra.glacier.s4f_carra2")

STEM = "_cds_reanalysis-pan-carra-means"


def available(last_months):
    """
    Fake the CDS: 2000 to 2002 exist, the last year only for some months.

    Parameters
    ----------
    last_months : list of str
        Complete months of 2002.

    Returns
    -------
    callable
        Stand-in for ``cds_availability``.
    """
    return lambda dataset, request: ([2000, 2001, 2002], last_months)


class FakeDownload:
    """Write files where pism-terra would, and remember what was asked."""

    def __init__(self):
        """Start with no calls recorded."""
        self.calls = []

    def __call__(self, dataset, request, file_path, force_overwrite=False, max_workers=5):
        """
        Write the files a request asks for.

        Parameters
        ----------
        dataset : str
            CDS dataset.
        request : dict
            The request, with its years.
        file_path : pathlib.Path
            A path in the directory the per-variable folders are made in.
        force_overwrite : bool, default False
            Recorded, otherwise not used.
        max_workers : int, default 5
            Not used.

        Returns
        -------
        list of pathlib.Path
            The files written, one per year.
        """
        self.calls.append((request, file_path.parent, force_overwrite))
        folder = file_path.parent / "_".join(request["variable"])
        levels = [float(p) for p in request.get("level_location", [])] or None
        paths = []
        for year in request["year"]:
            digest = carra2.request_digest(request)
            path = folder / f"_cds_{dataset}_{'_'.join(sorted(request['variable']))}_{digest}_{year}.nc"
            if request["time_aggregation"] == "monthly":
                times = pd.DatetimeIndex([f"{year}-{m}-01" for m in request["month"]])
            else:
                times = days(int(year))
                times = times[times.month.isin([int(m) for m in request["month"]])]
            name = {"temperature": "t", "snow_depth": "sde"}[request["variable"][0]]
            paths.append(write_cds_file(path, [name], times, levels))
        return paths


@pytest.fixture
def catalog(cache: Path, tmp_path: Path):
    """
    Catalogue the CDS cache as the root ``daily``.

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
    with Catalog(tmp_path / "snow4flow.db") as cat:
        carra2.ingest(cat, cache, root="daily")
        yield cat


def test_plan_finds_missing_and_partial_years(catalog):
    """
    Check that the plan holds the missing years and the partial one.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    """
    tasks = carra2_fetch.plan(
        catalog, frequency="daily", level_type="pressure", available=available(carra2_fetch.ALL_MONTHS)
    )
    found = {(t.name, t.year): t for t in tasks if t.name.startswith("temperature")}
    # 2000 and 2001 are there for the first level split; the second has only 40 days of 2001.
    assert sorted(found) == [("temperature", 2002), ("temperature_extra", 2001), ("temperature_extra", 2002)]
    partial = found[("temperature_extra", 2001)]
    assert (partial.have, partial.expected, partial.staged) == (40, 365, True)
    assert not found[("temperature", 2002)].staged
    assert found[("temperature", 2002)].size is not None  # estimated from the files already there


def test_plan_filters(catalog):
    """
    Check that the plan can be narrowed by frequency, request name and year.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    """
    every = carra2_fetch.plan(catalog, available=available(carra2_fetch.ALL_MONTHS))
    assert {t.frequency for t in every} == {"daily", "monthly"}  # the orography is already there
    only = carra2_fetch.plan(
        catalog, frequency="monthly", names=["temperature"], years=[2001], available=available(carra2_fetch.ALL_MONTHS)
    )
    assert [(t.name, t.year, t.expected) for t in only] == [("temperature", 2001, 12)]
    assert only[0].request["level_location"][0] == "1000" and len(only[0].request["level_location"]) == 12


def test_incomplete_last_year_asks_for_complete_months_only(catalog):
    """
    Check that only the complete months of the last year are asked for.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    """
    tasks = carra2_fetch.plan(catalog, names=["temperature"], frequency="daily", available=available(["01", "02"]))
    assert len(tasks) == 1
    task = tasks[0]
    assert (task.year, task.months, task.expected, task.staged) == (2002, ["01", "02"], 59, True)
    assert not carra2_fetch.plan(catalog, names=["temperature"], frequency="daily", available=available([]))


def test_run_downloads_ingests_and_is_then_done(catalog, cache: Path):
    """
    Check that a run downloads and catalogues the files, after which nothing is left to do.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    cache : pathlib.Path
        The CDS cache directory.
    """
    download = FakeDownload()
    names = ["temperature", "temperature_extra"]
    tasks = carra2_fetch.plan(catalog, frequency="daily", names=names, available=available(["01", "02"]))
    result = carra2_fetch.run(catalog, tasks, download=download)
    assert not result["failed"] and len(result["downloaded"]) == 3

    # The partial years went through staging and landed under the full request's name.
    assert not list((cache / carra2.STAGING).rglob("*.nc"))
    refreshed = cache / "temperature" / f"{STEM}_temperature_e5882db8_2001.nc"
    growing = cache / "temperature" / f"{STEM}_temperature_c16dd222_2002.nc"
    assert len(carra2.scan_header(refreshed)["times"]) == 365
    assert len(carra2.scan_header(growing)["times"]) == 59
    assert [call[2] for call in download.calls] == [True, True, True]  # staged downloads overwrite

    again = carra2_fetch.plan(catalog, frequency="daily", names=names, available=available(["01", "02"]))
    assert not again
    # A month later the CDS has more of the year: only the growing year is asked for again.
    later = carra2_fetch.plan(catalog, frequency="daily", names=names, available=available(["01", "02", "03"]))
    assert sorted((t.name, t.year, t.have, t.expected) for t in later) == [
        ("temperature", 2002, 59, 90),
        ("temperature_extra", 2002, 59, 90),
    ]


def test_whole_years_are_submitted_together(catalog, cache: Path):
    """
    Check that the whole years of a request go to the CDS in one call.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    cache : pathlib.Path
        The CDS cache directory.
    """
    download = FakeDownload()
    tasks = carra2_fetch.plan(catalog, frequency="daily", names=["snow"], available=available(carra2_fetch.ALL_MONTHS))
    carra2_fetch.run(catalog, tasks, download=download)
    assert len(download.calls) == 1
    request, folder, force = download.calls[0]
    assert (request["year"], folder, force) == (["2000", "2001", "2002"], cache, False)
    assert len(catalog.select_assets(variable="snow_depth", frequency="daily")) == 3


def test_monthly_files_get_their_own_folder(catalog, cache: Path, tmp_path: Path):
    """
    Check where monthly files go, with and without a root that already holds some.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    tasks = carra2_fetch.plan(
        catalog, frequency="monthly", names=["temperature"], years=[2000], available=available(carra2_fetch.ALL_MONTHS)
    )
    # With no monthly files anywhere yet, they go where the other CARRA2 files are, in a folder of their own.
    assert carra2_fetch.resolve_root(catalog, "monthly") == ("daily", cache, cache / "carra2" / "monthly")
    # The daily files of that root stay where they have always been.
    assert carra2_fetch.resolve_root(catalog, "daily") == ("daily", cache, cache)

    monthly = tmp_path / "monthly"
    monthly.mkdir()
    catalog.set_root("monthly", monthly)
    result = carra2_fetch.run(catalog, tasks, root="monthly", download=FakeDownload())
    assert not result["failed"]
    (asset,) = catalog.select_assets(frequency="monthly", level_type="pressure")
    assert (asset["root"], asset["request_name"], asset["complete"], len(asset["levels"])) == (
        "monthly",
        "temperature",
        1,
        12,
    )
    assert asset["relpath"].startswith("carra2/monthly/temperature/")
    # From now on monthly files go there without being told.
    assert carra2_fetch.resolve_root(catalog, "monthly") == ("monthly", monthly, monthly / "carra2" / "monthly")


def test_root_by_name_or_directory(catalog, cache: Path, tmp_path: Path):
    """
    Check that a root can be given by name or by directory, and an unknown one is refused.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    cache : pathlib.Path
        The CDS cache directory.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    assert carra2_fetch.resolve_root(catalog, "daily", "daily")[0] == "daily"
    assert carra2_fetch.resolve_root(catalog, "daily", str(cache))[0] == "daily"
    link = tmp_path / "link"
    link.symlink_to(cache, target_is_directory=True)
    assert carra2_fetch.resolve_root(catalog, "daily", f"{link}/")[:2] == ("daily", cache)
    with pytest.raises(ValueError, match=r"unknown root 'nowhere'; known roots: daily \("):
        carra2_fetch.resolve_root(catalog, "daily", "nowhere")


def test_a_failed_request_does_not_stop_the_others(catalog):
    """
    Check that a request that fails is reported and the others still run.

    Parameters
    ----------
    catalog : Catalog
        Catalog of the files the test starts with.
    """
    good = FakeDownload()

    def download(dataset, request, **kwargs):
        """
        Fail for snow depth and download anything else.

        Parameters
        ----------
        dataset : str
            CDS dataset.
        request : dict
            The request.
        **kwargs : dict
            Passed to the fake download.

        Returns
        -------
        list of pathlib.Path
            The files written.
        """
        if request["variable"] == ["snow_depth"]:
            raise RuntimeError("CDS said no")
        return good(dataset, request, **kwargs)

    tasks = carra2_fetch.plan(
        catalog, frequency="daily", names=["snow", "temperature"], available=available(carra2_fetch.ALL_MONTHS)
    )
    result = carra2_fetch.run(catalog, tasks, download=download)
    assert list(result["failed"]) == ["daily snow"] and len(result["downloaded"]) == 1
