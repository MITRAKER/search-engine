"""The web page and its JSON API, over both engines (milestone 5).

It needs the optional ``fastapi`` and ``uvicorn`` packages:
``pip install -e ".[web]"``. Start it with ``searchengine-web``.
"""

from .app import create_app
from .backends import ScratchBackend

__all__ = ("ScratchBackend", "create_app")
