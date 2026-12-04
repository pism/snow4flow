"""The browser viewer: a small web service over the catalog and a map page."""

from snow4flow_db.viewer.api import create_app

__all__ = ["create_app"]
