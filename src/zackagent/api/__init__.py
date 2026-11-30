"""HTTP adapter (UI layer). Requires the ``api`` extra: ``pip install zackagent[api]``."""

from zackagent.api.app import build_default_app, create_app

__all__ = ["build_default_app", "create_app"]
