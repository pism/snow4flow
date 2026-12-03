"""
Snow4Flow database: a catalog of, and access layer to, Snow4Flow data sets.

The data files stay where they are and as they were delivered; a SQLite
catalog records what each file holds so it can be found and opened.
"""

from snow4flow_db.catalog import Catalog, default_db_path
from snow4flow_db.database import Database, QueryResult

__all__ = ["Catalog", "Database", "QueryResult", "default_db_path"]
