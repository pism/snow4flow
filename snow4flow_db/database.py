"""The query interface: find catalogued files and open them."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import xarray as xr

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers import DRIVERS


class QueryResult:
    """
    The files a query matched.

    Parameters
    ----------
    assets : list of dict
        Asset records from :meth:`Catalog.select_assets`.
    variables : sequence of str, optional
        Variables the query asked for.
    """

    def __init__(self, assets: list[dict[str, Any]], variables: Sequence[str] | None = None):
        """
        Keep the matched assets.

        Parameters
        ----------
        assets : list of dict
            Asset records from :meth:`Catalog.select_assets`.
        variables : sequence of str, optional
            Variables the query asked for.
        """
        self.assets = assets
        self.variables = list(variables) if variables else None

    def __len__(self) -> int:
        """
        Count the matched files.

        Returns
        -------
        int
            Number of files.
        """
        return len(self.assets)

    def __repr__(self) -> str:
        """
        Describe the result in one line.

        Returns
        -------
        str
            Number of files and their total size.
        """
        size = sum(a["size"] or 0 for a in self.assets) / 1e9
        return f"<QueryResult: {len(self)} files, {size:.1f} GB>"

    def files(self) -> list[str]:
        """
        Return the matched files' paths.

        Returns
        -------
        list of str
            Full paths (or URIs).
        """
        return [a["path"] for a in self.assets]

    def to_dataframe(self) -> pd.DataFrame:
        """
        Return the matched files as a table.

        Returns
        -------
        pandas.DataFrame
            One row per file.
        """
        columns = ["dataset", "frequency", "level_type", "variables", "levels", "year", "time_start", "time_end"]
        columns += ["complete", "size", "region_key", "product", "crs", "request_name", "path"]
        return pd.DataFrame([{c: a.get(c) for c in columns} for a in self.assets], columns=columns)

    def to_xarray(self) -> xr.Dataset:
        """
        Open the matched files as one lazy data set.

        Returns
        -------
        xarray.Dataset
            Dask-backed; nothing is read until values are asked for.
        """
        datasets = {a["dataset"] for a in self.assets}
        if len(datasets) != 1:
            raise ValueError(f"to_xarray needs files of exactly one data set, got {sorted(datasets) or 'none'}")
        return DRIVERS[datasets.pop()].open_assets(self.assets, self.variables)


class Database:
    """
    Read access to the Snow4Flow catalog.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Catalog file; the default location if omitted.
    """

    def __init__(self, path: str | Path | None = None):
        """
        Open the catalog for reading.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Catalog file; the default location if omitted.
        """
        self.catalog = Catalog(path, readonly=True)

    def datasets(self) -> pd.DataFrame:
        """
        List the data sets.

        Returns
        -------
        pandas.DataFrame
            One row per data set.
        """
        return pd.DataFrame(self.catalog.datasets())

    def variables(self, dataset: str | None = None) -> pd.DataFrame:
        """
        List the variables.

        Parameters
        ----------
        dataset : str, optional
            Restrict to one data set.

        Returns
        -------
        pandas.DataFrame
            One row per variable.
        """
        return pd.DataFrame(self.catalog.variables(dataset))

    def query(
        self,
        dataset: str | None = None,
        variable: str | Sequence[str] | None = None,
        frequency: str | None = None,
        level_type: str | None = None,
        time: tuple[str | None, str | None] | str | None = None,
        region: str | None = None,
        grid_shape: str | None = None,
        product: str | None = None,
    ) -> QueryResult:
        """
        Find files.

        Parameters
        ----------
        dataset : str, optional
            Data set name, e.g. ``"carra2"``.
        variable : str or sequence of str, optional
            Variable name(s), as in the files (``"t"``) or at the source (``"temperature"``).
        frequency : str, optional
            ``"daily"``, ``"monthly"`` or ``"static"``.
        level_type : str, optional
            ``"single"`` or ``"pressure"``.
        time : tuple or str, optional
            ``(start, end)`` ISO strings, or one string for a single year or month.
        region : str, optional
            RGI id or S4F target of region-specific files; by default only
            files that are not tied to a region are returned. ``"*"`` for all.
        grid_shape : str, optional
            ``"<ny>x<nx>"``.
        product : str, optional
            Source product a file was derived with, e.g. ``"maffezzoli"`` or ``"frank"``
            for the thickness and bed of a planning run.

        Returns
        -------
        QueryResult
            The matching files.
        """
        if isinstance(time, str):
            time = (time, time)
        assets = self.catalog.select_assets(
            dataset=dataset,
            variable=variable,
            frequency=frequency,
            level_type=level_type,
            time=time,
            region=region,
            grid_shape=grid_shape,
            product=product,
        )
        names = [variable] if isinstance(variable, str) else variable
        return QueryResult(assets, names)
