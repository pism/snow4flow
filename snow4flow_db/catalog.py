"""
The SQLite catalog: data sets, variables, storage roots and one row per data file.

Files are recorded as *root* + *relative path*. A root is a named storage
location (a local directory now, an ``s3://`` prefix later), so moving the
data means changing one row in ``roots``, not re-indexing.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

#: Bumped whenever the table layout changes.
SCHEMA_VERSION = 2

#: File name of the catalog inside the database directory.
DB_NAME = "snow4flow.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS roots (name TEXT PRIMARY KEY, location TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    title TEXT, citation TEXT, doi TEXT, license TEXT, version TEXT,
    kind TEXT, crs TEXT, grid TEXT
);
CREATE TABLE IF NOT EXISTS variables (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    name TEXT NOT NULL,
    source_name TEXT, long_name TEXT, units TEXT,
    level_type TEXT NOT NULL DEFAULT 'single',
    step_type TEXT,
    UNIQUE (dataset_id, name, level_type)
);
CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    root TEXT NOT NULL REFERENCES roots(name),
    relpath TEXT NOT NULL,
    format TEXT, size INTEGER, mtime_ns INTEGER,
    time_start TEXT, time_end TEXT, n_times INTEGER, year INTEGER,
    frequency TEXT, level_type TEXT, levels TEXT, product_type TEXT,
    grid_shape TEXT, region_key TEXT, bbox TEXT, crs TEXT, product TEXT,
    request_name TEXT, request_hash TEXT, request TEXT,
    complete INTEGER, notes TEXT, ingested_at TEXT,
    UNIQUE (root, relpath)
);
CREATE TABLE IF NOT EXISTS asset_variables (
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    variable_id INTEGER NOT NULL REFERENCES variables(id),
    PRIMARY KEY (asset_id, variable_id)
);
CREATE INDEX IF NOT EXISTS assets_lookup ON assets (dataset_id, frequency, level_type, time_start);
"""

#: Columns of ``assets`` a driver fills in (everything but ids and bookkeeping).
ASSET_FIELDS = (
    "format",
    "size",
    "mtime_ns",
    "time_start",
    "time_end",
    "n_times",
    "year",
    "frequency",
    "level_type",
    "levels",
    "product_type",
    "grid_shape",
    "region_key",
    "bbox",
    "crs",
    "product",
    "request_name",
    "request_hash",
    "request",
    "complete",
    "notes",
)

#: Columns added to ``assets`` since schema 1, by the version that introduced them. An older
#: catalog is brought up to date the next time it is opened for writing.
ADDED_COLUMNS = {2: (("crs", "TEXT"), ("product", "TEXT"))}

#: Asset columns stored as JSON text.
JSON_FIELDS = ("levels", "bbox", "request")


def default_db_path() -> Path:
    """
    Return the default catalog path.

    Returns
    -------
    pathlib.Path
        ``$S4F_DATABASE_DIR/snow4flow.db`` if the variable is set, else
        ``$XDG_DATA_HOME/snow4flow/snow4flow.db`` (``~/.local/share`` by default).
    """
    base = os.environ.get("S4F_DATABASE_DIR")
    if base:
        return Path(base).expanduser() / DB_NAME
    data_home = Path(os.environ.get("XDG_DATA_HOME", "~/.local/share")).expanduser()
    return data_home / "snow4flow" / DB_NAME


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    """
    Turn an asset row into a dict, decoding its JSON columns.

    Parameters
    ----------
    row : sqlite3.Row
        A row that includes the ``assets`` columns.

    Returns
    -------
    dict
        The row with ``levels``, ``bbox`` and ``request`` parsed.
    """
    record = dict(row)
    for key in JSON_FIELDS:
        if record.get(key) is not None:
            record[key] = json.loads(record[key])
    return record


class Catalog:
    """
    The catalog file.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Catalog file; :func:`default_db_path` if omitted.
    readonly : bool, default False
        Open without the right to write. The file must exist.
    """

    def __init__(self, path: str | Path | None = None, readonly: bool = False):
        """
        Open the catalog file, creating or upgrading it unless read-only.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Catalog file; :func:`default_db_path` if omitted.
        readonly : bool, default False
            Open without the right to write. The file must exist.
        """
        self.path = Path(path).expanduser() if path else default_db_path()
        if readonly:
            if not self.path.exists():
                raise FileNotFoundError(f"no catalog at {self.path}; run `s4f-db init` first")
            self.con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(self.path)
            self.con.executescript(SCHEMA)
            self.con.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            self._upgrade()
            self.con.commit()
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        found = self.con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if found is None or int(found[0]) != SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} has schema {found[0] if found else None}, this code needs {SCHEMA_VERSION}; "
                "run `s4f-db init` to bring an older catalog up to date"
            )

    def _upgrade(self) -> None:
        """Add the columns an older catalog lacks and stamp it with the current schema version."""
        found = int(self.con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])
        if found > SCHEMA_VERSION:
            return  # written by newer code: left alone, and refused by the check that follows
        have = {row[1] for row in self.con.execute("PRAGMA table_info(assets)")}
        for version in sorted(ADDED_COLUMNS):
            for name, kind in ADDED_COLUMNS[version]:
                if version > found and name not in have:
                    self.con.execute(f"ALTER TABLE assets ADD COLUMN {name} {kind}")
        self.con.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION),))

    def close(self) -> None:
        """Close the connection."""
        self.con.close()

    def __enter__(self) -> "Catalog":
        """
        Enter a ``with`` block.

        Returns
        -------
        Catalog
            The catalog itself.
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """
        Close the connection at the end of a ``with`` block.

        Parameters
        ----------
        *exc : object
            The exception that ended the block, if any; not used.
        """
        self.close()

    # -- roots ---------------------------------------------------------------

    def set_root(self, name: str, location: str | Path) -> None:
        """
        Add a storage root, or point an existing one somewhere else.

        Parameters
        ----------
        name : str
            Name of the root.
        location : str or pathlib.Path
            Directory (or URI prefix) the root's relative paths hang off.
        """
        self.con.execute(
            "INSERT INTO roots VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET location = excluded.location",
            (name, str(location)),
        )
        self.con.commit()

    def roots(self) -> dict[str, str]:
        """
        Return the storage roots.

        Returns
        -------
        dict
            Root name to location.
        """
        return {r["name"]: r["location"] for r in self.con.execute("SELECT * FROM roots ORDER BY name")}

    def remove_root(self, name: str) -> int:
        """
        Forget a storage root and the files catalogued under it. Nothing on disk is touched.

        Parameters
        ----------
        name : str
            Name of the root.

        Returns
        -------
        int
            Number of file rows removed.
        """
        removed = self.con.execute("DELETE FROM assets WHERE root = ?", (name,)).rowcount
        self.con.execute("DELETE FROM roots WHERE name = ?", (name,))
        self.con.commit()
        return removed

    def root_for(self, directory: str | Path) -> str | None:
        """
        Find the root whose location is ``directory``.

        Parameters
        ----------
        directory : str or pathlib.Path
            A location.

        Returns
        -------
        str or None
            The root's name, if one points there.
        """
        row = self.con.execute("SELECT name FROM roots WHERE location = ?", (str(directory),)).fetchone()
        return row["name"] if row else None

    # -- data sets and variables ---------------------------------------------

    def upsert_dataset(self, name: str, **fields: Any) -> int:
        """
        Add a data set or update its description.

        Parameters
        ----------
        name : str
            Short name, e.g. ``"carra2"``.
        **fields
            Any of title, citation, doi, license, version, kind, crs, grid.

        Returns
        -------
        int
            The data set's id.
        """
        self.con.execute("INSERT OR IGNORE INTO datasets (name) VALUES (?)", (name,))
        if fields:
            sets = ", ".join(f"{k} = ?" for k in fields)
            self.con.execute(f"UPDATE datasets SET {sets} WHERE name = ?", (*fields.values(), name))
        return self.con.execute("SELECT id FROM datasets WHERE name = ?", (name,)).fetchone()["id"]

    def datasets(self) -> list[dict[str, Any]]:
        """
        List the data sets with their number of files and total size.

        Returns
        -------
        list of dict
            One dict per data set.
        """
        rows = self.con.execute(
            "SELECT d.*, COUNT(a.id) AS n_assets, COALESCE(SUM(a.size), 0) AS total_size, "
            "MIN(a.time_start) AS time_start, MAX(a.time_end) AS time_end "
            "FROM datasets d LEFT JOIN assets a ON a.dataset_id = d.id GROUP BY d.id ORDER BY d.name"
        )
        return [dict(r) for r in rows]

    def _variable_id(self, dataset_id: int, variable: dict[str, Any]) -> int:
        """
        Add a variable if new and return its id.

        Parameters
        ----------
        dataset_id : int
            Owning data set.
        variable : dict
            ``name`` and ``level_type``, optionally source_name, long_name, units, step_type.

        Returns
        -------
        int
            The variable's id.
        """
        key = (dataset_id, variable["name"], variable.get("level_type", "single"))
        self.con.execute(
            "INSERT INTO variables (dataset_id, name, level_type, source_name, long_name, units, step_type) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(dataset_id, name, level_type) DO UPDATE SET "
            "source_name = COALESCE(excluded.source_name, source_name), "
            "long_name = COALESCE(excluded.long_name, long_name), "
            "units = COALESCE(excluded.units, units), step_type = COALESCE(excluded.step_type, step_type)",
            (*key, *(variable.get(k) for k in ("source_name", "long_name", "units", "step_type"))),
        )
        row = self.con.execute(
            "SELECT id FROM variables WHERE dataset_id = ? AND name = ? AND level_type = ?", key
        ).fetchone()
        return row["id"]

    def variables(self, dataset: str | None = None) -> list[dict[str, Any]]:
        """
        List variables.

        Parameters
        ----------
        dataset : str, optional
            Restrict to one data set.

        Returns
        -------
        list of dict
            One dict per variable, with the data set's name under ``dataset``.
        """
        sql = "SELECT v.*, d.name AS dataset FROM variables v JOIN datasets d ON d.id = v.dataset_id"
        args: tuple = ()
        if dataset:
            sql, args = sql + " WHERE d.name = ?", (dataset,)
        return [dict(r) for r in self.con.execute(sql + " ORDER BY d.name, v.level_type, v.name", args)]

    # -- assets --------------------------------------------------------------

    def is_current(self, root: str, relpath: str, size: int, mtime_ns: int) -> bool:
        """
        Tell whether a file is already catalogued with this size and modification time.

        Parameters
        ----------
        root, relpath : str
            Where the file is.
        size, mtime_ns : int
            What the file system says now.

        Returns
        -------
        bool
            True if the catalog row matches, so the file need not be read again.
        """
        row = self.con.execute(
            "SELECT size, mtime_ns FROM assets WHERE root = ? AND relpath = ?", (root, relpath)
        ).fetchone()
        return row is not None and row["size"] == size and row["mtime_ns"] == mtime_ns

    def upsert_asset(
        self, dataset_id: int, root: str, relpath: str, record: dict[str, Any], variables: Sequence[dict[str, Any]]
    ) -> int:
        """
        Add a file to the catalog, or replace what was recorded for it.

        Parameters
        ----------
        dataset_id : int
            Owning data set.
        root, relpath : str
            Where the file is.
        record : dict
            Values for :data:`ASSET_FIELDS`; missing ones become NULL.
        variables : sequence of dict
            The variables the file holds (see :meth:`_variable_id`).

        Returns
        -------
        int
            The asset's id.
        """
        values = [
            json.dumps(record[k]) if k in JSON_FIELDS and record.get(k) is not None else record.get(k)
            for k in ASSET_FIELDS
        ]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cols = ", ".join(ASSET_FIELDS)
        marks = ", ".join("?" for _ in ASSET_FIELDS)
        updates = ", ".join(f"{k} = excluded.{k}" for k in (*ASSET_FIELDS, "dataset_id", "ingested_at"))
        self.con.execute(
            f"INSERT INTO assets (dataset_id, root, relpath, ingested_at, {cols}) VALUES (?, ?, ?, ?, {marks}) "
            f"ON CONFLICT(root, relpath) DO UPDATE SET {updates}",
            (dataset_id, root, relpath, now, *values),
        )
        asset_id = self.con.execute("SELECT id FROM assets WHERE root = ? AND relpath = ?", (root, relpath)).fetchone()[
            "id"
        ]
        self.con.execute("DELETE FROM asset_variables WHERE asset_id = ?", (asset_id,))
        for variable in variables:
            self.con.execute(
                "INSERT OR IGNORE INTO asset_variables VALUES (?, ?)",
                (asset_id, self._variable_id(dataset_id, variable)),
            )
        return asset_id

    def remove_missing(self, root: str, present: Iterable[str], under: str = "", dataset_id: int | None = None) -> int:
        """
        Drop catalog rows of a root whose files are gone.

        Parameters
        ----------
        root : str
            Root that was just scanned.
        present : iterable of str
            Relative paths found by the scan.
        under : str, default ""
            Only consider rows whose relative path starts with this prefix.
        dataset_id : int, optional
            Only consider rows of this data set, so data sets can share a root.

        Returns
        -------
        int
            Number of rows removed.
        """
        present = set(present)
        sql = "SELECT id, relpath FROM assets WHERE root = ? AND relpath LIKE ?"
        args: list[Any] = [root, under + "%"]
        if dataset_id is not None:
            sql, args = sql + " AND dataset_id = ?", [*args, dataset_id]
        rows = self.con.execute(sql, args).fetchall()
        gone = [r["id"] for r in rows if r["relpath"] not in present]
        self.con.executemany("DELETE FROM assets WHERE id = ?", [(i,) for i in gone])
        return len(gone)

    def commit(self) -> None:
        """Commit pending changes."""
        self.con.commit()

    def select_assets(
        self,
        dataset: str | None = None,
        variable: str | Sequence[str] | None = None,
        frequency: str | None = None,
        level_type: str | None = None,
        time: tuple[str | None, str | None] | None = None,
        region: str | None = None,
        grid_shape: str | None = None,
        product: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Find files.

        Parameters
        ----------
        dataset : str, optional
            Data set name.
        variable : str or sequence of str, optional
            Variable name(s), as in the file (``"t"``) or at the source (``"temperature"``).
            A file matches if it holds any of them.
        frequency : str, optional
            ``"daily"``, ``"monthly"`` or ``"static"``.
        level_type : str, optional
            ``"single"`` or ``"pressure"``.
        time : tuple, optional
            ``(start, end)`` as ISO strings (a bare year is fine); either may be None.
            Files overlapping the interval match; static files always match.
        region : str, optional
            Region key (an RGI id or S4F target); matches files without one too if ``"*"``.
        grid_shape : str, optional
            ``"<ny>x<nx>"``.
        product : str, optional
            Source product a file was derived with, e.g. the ice-thickness product
            ``"maffezzoli"`` or ``"frank"`` of a planning run.

        Returns
        -------
        list of dict
            Matching asset rows, each with ``dataset``, ``location`` (of its root),
            ``path`` (location joined with the relative path) and ``variables``.
        """
        where, args = [], []
        if dataset:
            where.append("d.name = ?")
            args.append(dataset)
        if variable:
            names = [variable] if isinstance(variable, str) else list(variable)
            marks = ", ".join("?" for _ in names)
            where.append(
                "a.id IN (SELECT av.asset_id FROM asset_variables av JOIN variables v ON v.id = av.variable_id "
                f"WHERE v.name IN ({marks}) OR v.source_name IN ({marks}))"
            )
            args += names + names
        filters = (
            ("frequency", frequency),
            ("level_type", level_type),
            ("grid_shape", grid_shape),
            ("product", product),
        )
        for column, value in filters:
            if value:
                where.append(f"a.{column} = ?")
                args.append(value)
        if region and region != "*":
            where.append("a.region_key = ?")
            args.append(region)
        elif region is None:
            where.append("a.region_key IS NULL")
        if time:
            start, end = time
            if start:
                where.append("(a.time_end IS NULL OR a.frequency = 'static' OR a.time_end >= ?)")
                args.append(str(start))
            if end:
                # A bare year or month as the end means "through the end of it".
                where.append("(a.time_start IS NULL OR a.frequency = 'static' OR a.time_start <= ?)")
                args.append(str(end) + "~")
        sql = (
            "SELECT a.*, d.name AS dataset, r.location AS location FROM assets a "
            "JOIN datasets d ON d.id = a.dataset_id JOIN roots r ON r.name = a.root"
        )
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY d.name, a.frequency, a.level_type, a.time_start, a.relpath"
        records = [_decode(r) for r in self.con.execute(sql, args)]
        names_by_asset: dict[int, list[str]] = {}
        for row in self.con.execute(
            "SELECT av.asset_id, v.name FROM asset_variables av JOIN variables v ON v.id = av.variable_id ORDER BY v.name"
        ):
            names_by_asset.setdefault(row["asset_id"], []).append(row["name"])
        for record in records:
            record["variables"] = names_by_asset.get(record["id"], [])
            record["path"] = record["location"].rstrip("/") + "/" + record["relpath"]
        return records
