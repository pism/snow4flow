"""
Download the CARRA2 files the catalog lacks, and refresh the year still growing.

What is wanted comes from :func:`snow4flow_db.drivers.carra2.request_sets`,
what exists from the catalog, what the CDS can deliver from its constraints
service. The downloads themselves are pism-terra's
(``pism_terra.download.carra_download_request``): one CDS job and one file per
request and year, a finished year never asked for twice.

A year the CDS holds only in part is requested for its complete months only,
downloaded to a staging directory, and moved over the previous file once it
is known to hold more than that one did.
"""

from __future__ import annotations

import calendar
import logging
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers import carra2

logger = logging.getLogger(__name__)

#: Years available and, for the last of them, its complete months.
Availability = tuple[list[int], list[str]]

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]


@dataclass
class Task:
    """
    One file to download.

    Attributes
    ----------
    frequency : str
        ``"daily"``, ``"monthly"`` or ``"static"``.
    name : str
        Request name.
    dataset : str
        CDS dataset.
    request : dict
        The full request, without its year (the static request keeps its own).
    year : int or None
        Year to download; None for a static field.
    months : list of str
        Months to ask for; all twelve unless the year is incomplete at the CDS.
    expected : int or None
        Time steps the file should hold.
    have : int
        Time steps the catalogued file holds; 0 if there is none.
    size : int or None
        Size to expect, from catalogued files of the same request.
    """

    frequency: str
    name: str
    dataset: str
    request: dict[str, Any]
    year: int | None
    months: list[str] = field(default_factory=lambda: list(ALL_MONTHS))
    expected: int | None = None
    have: int = 0
    size: int | None = None

    @property
    def staged(self) -> bool:
        """
        Tell whether the file goes through staging.

        Returns
        -------
        bool
            True if the file replaces one, or is a partial year.
        """
        return self.have > 0 or self.months != ALL_MONTHS

    @property
    def digest(self) -> str:
        """
        Return the request digest of the file name.

        Returns
        -------
        str
            The digest.
        """
        return carra2.request_digest(self.request)

    def target(self, directory: Path) -> Path:
        """
        Return where the file belongs.

        Parameters
        ----------
        directory : pathlib.Path
            The storage root's directory.

        Returns
        -------
        pathlib.Path
            The path pism-terra's cache gives a full-year download of this request.
        """
        variables = self.request["variable"]
        stem = f"_cds_{self.dataset}_{'_'.join(sorted(variables))}_{self.digest}_{self.year}.nc"
        return directory / "_".join(variables) / stem


def cds_availability(dataset: str, request: dict[str, Any]) -> Availability:
    """
    Ask the CDS which years a request can be made for.

    Parameters
    ----------
    dataset : str
        CDS dataset.
    request : dict
        The request; its aggregation, level type, product type and variables are used.

    Returns
    -------
    tuple
        The available years, and the months of the last one that are complete
        (for daily data a month counts once all its days are there).
    """
    from ecmwf.datastores import Client  # pylint: disable=import-outside-toplevel

    client = Client(progress=False)
    keys = ("time_aggregation", "level_type", "product_type", "variable")
    selection = {k: v if isinstance(v, list) else [v] for k, v in request.items() if k in keys}
    years = sorted(int(y) for y in client.apply_constraints(dataset, selection)["year"])
    last = {**selection, "year": [str(years[-1])]}
    months = sorted(client.apply_constraints(dataset, last)["month"])
    if months and request.get("time_aggregation") == "daily":
        days = client.apply_constraints(dataset, {**last, "month": [months[-1]]})["day"]
        if len(days) < calendar.monthrange(years[-1], int(months[-1]))[1]:
            months = months[:-1]
    return years, months


def _steps(frequency: str, year: int, months: Sequence[str]) -> int:
    """
    Count the time steps of a year's file.

    Parameters
    ----------
    frequency : str
        ``"daily"`` or ``"monthly"``.
    year : int
        The year.
    months : sequence of str
        The months the file covers.

    Returns
    -------
    int
        Days or months.
    """
    if frequency == "monthly":
        return len(months)
    return sum(calendar.monthrange(year, int(m))[1] for m in months)


def plan(
    catalog: Catalog,
    frequency: str | None = None,
    level_type: str | None = None,
    names: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    available: Callable[[str, dict[str, Any]], Availability] = cds_availability,
) -> list[Task]:
    """
    Work out which files to download.

    Parameters
    ----------
    catalog : Catalog
        Catalog to compare against. Only full-grid files whose name carries the
        request's digest count as present.
    frequency : str, optional
        Restrict to ``"daily"``, ``"monthly"`` or ``"static"``.
    level_type : str, optional
        Restrict to ``"single"`` or ``"pressure"``.
    names : sequence of str, optional
        Restrict to these request names.
    years : sequence of int, optional
        Restrict to these years; by default every year the CDS has.
    available : callable, default :func:`cds_availability`
        Returns the available years and the last year's complete months for a request.

    Returns
    -------
    list of Task
        Missing files, and files that can now be replaced by longer ones.
    """
    assets = catalog.select_assets(dataset=carra2.NAME)
    selected = []
    for freq, requests in carra2.request_sets().items():
        if frequency and freq != frequency:
            continue
        for name, (dataset, request) in requests.items():
            if names and name not in names:
                continue
            if level_type and (request["level_type"] == "pressure_levels") != (level_type == "pressure"):
                continue
            selected.append((freq, name, dataset, request))
    # The availability lookups are slow network calls and independent of each other.
    timed = [s for s in selected if s[0] != "static"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(lambda s: available(s[2], s[3]), timed))
    availability = {(s[0], s[1]): answer for s, answer in zip(timed, answers)}

    tasks = []
    for freq, name, dataset, request in selected:
        digest = carra2.request_digest(request)
        mine = [a for a in assets if a["request_hash"] == digest and a["frequency"] == freq]
        sizes = [a["size"] for a in mine if a["complete"]]
        size = int(sum(sizes) / len(sizes)) if sizes else None
        if freq == "static":
            if not mine:
                tasks.append(Task(freq, name, dataset, request, None, size=size))
            continue
        have: dict[int, int] = {}
        for asset in mine:
            have[asset["year"]] = max(have.get(asset["year"], 0), asset["n_times"] or 0)
        cds_years, last_months = availability[(freq, name)]
        for year in cds_years:
            if years and year not in years:
                continue
            months = last_months if year == cds_years[-1] else ALL_MONTHS
            expected = _steps(freq, year, months)
            if expected == 0 or have.get(year, 0) >= expected:
                continue
            tasks.append(Task(freq, name, dataset, request, year, list(months), expected, have.get(year, 0), size))
    return tasks


def resolve_root(catalog: Catalog, frequency: str, root: str | None = None) -> tuple[str, Path, Path]:
    """
    Pick the storage root, and the directory in it, new files of a frequency go to.

    Parameters
    ----------
    catalog : Catalog
        Catalog to read.
    frequency : str
        ``"daily"``, ``"monthly"`` or ``"static"``.
    root : str, optional
        Root to use, by name or by its directory; by default the one that already holds most such files,
        or failing that most CARRA2 files of any frequency.

    Returns
    -------
    tuple
        The root's name, its directory, and the directory the per-variable
        folders are made in: where such files already are in that root, else
        ``<root>/carra2/<frequency>``.
    """
    roots = catalog.roots()

    def known(wanted: str) -> list[dict[str, Any]]:
        """
        List the catalogued files of a frequency that came from a known request.

        Parameters
        ----------
        wanted : str
            ``"daily"``, ``"monthly"`` or ``"static"``.

        Returns
        -------
        list of dict
            Asset records.
        """
        assets = catalog.select_assets(dataset=carra2.NAME, frequency=wanted)
        return [a for a in assets if a["request_hash"] and a["request_name"]]

    if root is None:
        # Where such files are; failing that, where the other CARRA2 files are.
        candidates = known(frequency) or [
            a for a in catalog.select_assets(dataset=carra2.NAME) if a["request_hash"] and a["request_name"]
        ]
        counts = Counter(a["root"] for a in candidates)
        if not counts and len(roots) != 1:
            raise ValueError(
                "no storage root holds CARRA2 files yet; add one with `s4f-db root NAME DIRECTORY` and pass --root NAME"
            )
        root = counts.most_common(1)[0][0] if counts else next(iter(roots))
    if root not in roots:
        # Not a name: perhaps the directory of a root (symlinks and ``~`` resolved).
        given = Path(root).expanduser().resolve()
        match = next((n for n, location in roots.items() if Path(location).resolve() == given), None)
        if match is None:
            listing = ", ".join(f"{n} ({location})" for n, location in roots.items()) or "none"
            raise ValueError(f"unknown root {root!r}; known roots: {listing}")
        root = match
    location = Path(roots[root])
    parents = Counter(Path(a["relpath"]).parent.parent.as_posix() for a in known(frequency) if a["root"] == root)
    prefix = parents.most_common(1)[0][0] if parents else f"{carra2.NAME}/{frequency}"
    return root, location, location / prefix


def _terra_download(dataset: str, request: dict[str, Any], file_path: Path, **kwargs: Any) -> list[Path]:
    """
    Download with pism-terra.

    Parameters
    ----------
    dataset : str
        CDS dataset.
    request : dict
        Request including its years.
    file_path : pathlib.Path
        A path in the directory the per-variable cache folder is made in.
    **kwargs
        Passed on (``force_overwrite``, ``max_workers``).

    Returns
    -------
    list of pathlib.Path
        The downloaded files, one per year.
    """
    from pism_terra.download import carra_download_request  # pylint: disable=import-outside-toplevel

    return carra_download_request(dataset, request, file_path=file_path, **kwargs)


def run(
    catalog: Catalog,
    tasks: Sequence[Task],
    root: str | None = None,
    max_workers: int = 5,
    download: Callable[..., list[Path]] = _terra_download,
) -> dict[str, Any]:
    """
    Download the planned files and catalogue them.

    Whole missing years of a request are submitted together. A failure of one
    request does not stop the others; what did arrive is catalogued either way.

    Parameters
    ----------
    catalog : Catalog
        Catalog to update.
    tasks : sequence of Task
        Output of :func:`plan`.
    root : str, optional
        Storage root to download into; see :func:`resolve_root`.
    max_workers : int, default 5
        Concurrent CDS jobs per request.
    download : callable, optional
        Stand-in for the pism-terra download, for tests.

    Returns
    -------
    dict
        ``downloaded`` (files put in place), ``kept`` (refreshes that brought nothing new),
        ``failed`` (request name to error message) and ``ingest`` (the catalogue counts per root).
    """
    result: dict[str, Any] = {"downloaded": [], "kept": [], "failed": {}, "ingest": {}}
    directories: dict[str, Path] = {}
    groups: dict[tuple[str, str], list[Task]] = {}
    for task in tasks:
        groups.setdefault((task.frequency, task.name), []).append(task)

    for (frequency, name), group in groups.items():
        try:
            root_name, location, directory = resolve_root(catalog, frequency, root)
            directories[root_name] = location
            directory.mkdir(parents=True, exist_ok=True)
            first = group[0]
            direct = [t for t in group if not t.staged]
            if direct:
                years = first.request["year"] if frequency == "static" else [str(t.year) for t in direct]
                body = {k: v for k, v in first.request.items() if k != "year"}
                result["downloaded"] += download(
                    first.dataset,
                    {**body, "year": list(years)},
                    file_path=directory / "_s4f_db.nc",
                    max_workers=max_workers,
                )
            for task in (t for t in group if t.staged):
                staging = directory / carra2.STAGING
                staging.mkdir(exist_ok=True)
                (staged,) = download(
                    task.dataset,
                    {**task.request, "month": task.months, "year": [str(task.year)]},
                    file_path=staging / "_s4f_db.nc",
                    force_overwrite=True,
                    max_workers=1,
                )
                target = task.target(directory)
                if len(carra2.scan_header(Path(staged))["times"]) <= task.have and target.exists():
                    Path(staged).unlink()
                    result["kept"].append(target)
                    continue
                target.parent.mkdir(exist_ok=True)
                os.replace(staged, target)
                result["downloaded"].append(target)
        except Exception as error:  # pylint: disable=broad-exception-caught
            # One request failing (a CDS outage, a full queue) must not cost the others their turn.
            logger.error("%s %s: %s", frequency, name, error)
            result["failed"][f"{frequency} {name}"] = str(error)

    for root_name, directory in directories.items():
        result["ingest"][root_name] = carra2.ingest(catalog, directory, root=root_name)
    return result
