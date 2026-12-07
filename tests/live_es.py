"""A real Elasticsearch for the integration tests, or a skip.

The integration tests need a running Elasticsearch (``docker compose up -d
--wait``) at $ES_URL, default http://localhost:9200. Without one they are
skipped, unless REQUIRE_ES=1 is set, as in CI, where a missing server is a
failure.

The two live tests in tests/test_elasticsearch_backend.py do not come here:
they read $ES_URL themselves, with no default, and are skipped without it,
whatever REQUIRE_ES says. ``make integration``, CI and the release workflow
set it.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request

import pytest
from elasticsearch import Elasticsearch

from searchengine.es_engine import default_url


def reachable(url: str) -> bool:
    """Whether something answers HTTP at ``url``."""
    if not url.startswith(("http://", "https://")):
        return False
    try:
        with urllib.request.urlopen(url, timeout=5):  # the scheme is checked above
            return True
    except (urllib.error.URLError, OSError):
        return False


def live_client() -> Elasticsearch:
    """A client of the Elasticsearch at $ES_URL. Skips the test, or fails it
    with REQUIRE_ES=1, if nothing answers there."""
    url = default_url()
    if not reachable(url):
        message = f"no Elasticsearch at {url} (start it: docker compose up -d --wait)"
        if os.environ.get("REQUIRE_ES") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return Elasticsearch(url)
