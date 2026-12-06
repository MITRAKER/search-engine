"""searchengine-web: the command that starts the server.

uvicorn.run is replaced by a stand-in that records the app, so every test
gets the app the command would serve, and no server starts.
"""

import ast
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import elasticsearch
import pytest
import uvicorn
from elastic_transport import ConnectionError as TransportConnectionError
from fastapi.testclient import TestClient

from searchengine import web_entry
from searchengine.web import cli
from searchengine.web.cli import allowed_hosts, main, page_url
from tests.fake_es import BAD_LINES, GOOD_LINE, fake_client


class Served:
    """What uvicorn.run was asked to serve."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, app: Any, **kwargs: Any) -> None:
        self.calls.append({"app": app, **kwargs})

    @property
    def client(self) -> TestClient:
        [call] = self.calls
        return TestClient(call["app"], base_url="http://localhost")


@pytest.fixture
def served(monkeypatch) -> Served:
    served = Served()
    monkeypatch.setattr(uvicorn, "run", served.run)
    return served


def test_serves_our_engine_on_localhost_by_default(served, capsys):
    assert main([]) == 0
    [call] = served.calls
    assert (call["host"], call["port"]) == ("127.0.0.1", 8000)
    assert "Serving our engine on http://127.0.0.1:8000" in capsys.readouterr().out
    engines = served.client.get("/api/health").json()["engines"]
    assert engines == [{"name": "scratch", "available": True, "documents": 25}]


def test_serves_elasticsearch_too(served, capsys):
    client, fake = fake_client(existing=True)  # an index of the 25 sample documents
    assert main(["--es", "--port", "9000"], es_client=client) == 0
    assert "Serving our engine and Elasticsearch on" in capsys.readouterr().out
    assert [e["name"] for e in served.client.get("/api/health").json()["engines"]] == [
        "scratch",
        "es",
    ]
    assert fake.called("bulk") == []  # the index was already there


def test_creates_and_fills_a_missing_index(served):
    client, fake = fake_client()
    fake.documents = 0
    assert main(["--es", "--index", "web"], es_client=client) == 0
    assert fake.called("indices.create")[0]["index"] == "web"
    assert sum(len(call["operations"]) // 2 for call in fake.called("bulk")) == 25


def test_refuses_an_index_that_holds_other_documents(served, capsys):
    client, fake = fake_client(existing=True)
    # A complete index, as its last load left it, but of other data.
    fake.mappings["_meta"]["documents"] = 24
    fake.documents = 24
    assert main(["--es"], es_client=client) == 1
    assert "holds 24 documents, but the data has 25" in capsys.readouterr().err
    assert served.calls == []


def test_refuses_an_index_that_lost_documents(served, capsys):
    client, fake = fake_client(existing=True)
    fake.documents = 24  # one fewer than its last load left
    assert main(["--es"], es_client=client) == 1
    assert "not the 25 its last load left; recreate it" in capsys.readouterr().err
    assert served.calls == []


def test_reindex_checks_then_reloads_the_documents(served):
    client, fake = fake_client(existing=True)
    assert main(["--es", "--reindex"], es_client=client) == 0
    [deleted] = fake.called("indices.delete")
    assert deleted["index"] == "searchengine"
    assert sum(len(call["operations"]) // 2 for call in fake.called("bulk")) == 25


@pytest.mark.parametrize("bad", BAD_LINES)
def test_reindex_refuses_what_elasticsearch_would_refuse_before_deleting_the_index(
    served, capsys, tmp_path, bad
):
    client, fake = fake_client(existing=True)  # an index of the 25 sample documents
    data = tmp_path / "data.jsonl"
    data.write_text(f"{GOOD_LINE}\n{bad}\n", encoding="utf-8")
    assert main(["--es", "--reindex", "--data", str(data)], es_client=client) == 1
    error = capsys.readouterr().err
    assert error.startswith("searchengine-web: error: document 1: ")
    assert error.count("\n") == 1  # one line, no traceback
    assert fake.calls == []  # the index that was there is untouched: not deleted, not marked
    assert served.calls == []


def test_explains_an_unreachable_elasticsearch(served, capsys):
    client, fake = fake_client(existing=True)
    fake.fail_with = TransportConnectionError("refused")
    assert main(["--es-url", "http://127.0.0.1:9201"], es_client=client) == 1
    assert capsys.readouterr().err == (
        "searchengine-web: error: cannot reach Elasticsearch at http://127.0.0.1:9201. "
        "Start it with: docker compose up -d --wait\n"
    )


def test_explains_documents_that_elasticsearch_refuses(served, capsys):
    client, fake = fake_client()
    fake.bulk_errors = {"3": "failed to parse"}
    assert main(["--es"], es_client=client) == 1
    err = capsys.readouterr().err
    assert err.startswith("searchengine-web: error: Elasticsearch: 1 of 25 documents failed")
    assert fake.called("indices.delete")  # no half-filled index is left behind
    assert served.calls == []


@pytest.fixture
def connections(monkeypatch) -> list[str]:
    """The URLs the command connects to; each gets an index of the sample data."""
    urls: list[str] = []

    def connect(url: str) -> Any:
        urls.append(url)
        return fake_client(existing=True)[0]

    monkeypatch.setattr(elasticsearch, "Elasticsearch", connect)
    return urls


def test_es_url_names_the_server_and_implies_es(served, connections):
    assert main(["--es-url", "http://127.0.0.1:9201"]) == 0
    assert connections == ["http://127.0.0.1:9201"]
    engines = served.client.get("/api/health").json()["engines"]
    assert [engine["name"] for engine in engines] == ["scratch", "es"]


def test_es_finds_elasticsearch_at_es_url_from_the_environment(served, connections, monkeypatch):
    monkeypatch.setenv("ES_URL", "http://search.example:9200")
    assert main(["--es"]) == 0
    assert connections == ["http://search.example:9200"]


def test_explains_a_missing_elasticsearch_package(served, capsys, monkeypatch):
    for module in ("elastic_transport", "elasticsearch", "searchengine.es_engine"):
        monkeypatch.setitem(sys.modules, module, None)  # makes importing it fail
    assert main(["--es"]) == 1
    assert "pip install 'searchengine-from-scratch[es,web]'" in capsys.readouterr().err


def test_serves_scifact(served, tmp_path):
    record = {"doc_id": 4983, "title": "Microstructural development", "abstract": ["One.", "Two."]}
    (tmp_path / "corpus.jsonl").write_text(json.dumps(record) + "\n", "utf-8")
    assert main(["--scifact", str(tmp_path)]) == 0
    body = served.client.get("/api/documents", params={"id": "4983"}).json()
    assert body["fields"]["body"] == "One. Two."


def test_a_bad_data_file_is_a_one_line_error(served, capsys, tmp_path):
    assert main(["--data", str(tmp_path / "missing.jsonl")]) == 1
    assert capsys.readouterr().err.startswith("searchengine-web: error: ")


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        ('{"id": "1", "title": "Caf\\ud800", "body": "search"}', "holds a lone surrogate"),
        (
            '{"id": "1", "title": "t", "body": "search", "category": "' + "c" * 257 + '"}',
            "is longer than 256 characters",
        ),
    ],
)
def test_a_document_the_page_could_not_serve_is_refused(served, capsys, tmp_path, bad, why):
    # Unchecked, our engine would index both: but no answer holding the first
    # could be encoded as UTF-8, and the second would be a facet that no one
    # could choose.
    data = tmp_path / "data.jsonl"
    data.write_text(f"{GOOD_LINE}\n{bad}\n", encoding="utf-8")
    assert main(["--data", str(data)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("searchengine-web: error: document 1: ")
    assert why in error
    assert error.count("\n") == 1  # one line, no traceback
    assert served.calls == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--index", "x"],
        ["--reindex"],
        ["--port", "0"],
        ["--port", "65536"],
        ["--data", "a", "--scifact", "b"],
        ["--es-url", "ftp://host"],
        ["--es-url", "http://user:secret@host:9200"],  # a password would show in `ps`
        ["--es-url", "http://[::1"],  # not even a URL to urlsplit
        # Wildcards that Starlette refuses only on the first request, failing them all.
        ["--allowed-host", "*example.com"],
        ["--allowed-host", "search*"],
        ["--allowed-host", "**.example.com"],
    ],
)
def test_bad_arguments_are_refused(served, argv):
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    assert served.calls == []


@pytest.mark.parametrize(
    ("host", "extra", "expected"),
    [
        ("127.0.0.1", [], ["localhost", "127.0.0.1"]),
        ("0.0.0.0", [], ["localhost", "127.0.0.1"]),  # every interface
        ("::", ["search.example"], ["localhost", "127.0.0.1", "search.example"]),
        ("myhost", ["localhost"], ["localhost", "127.0.0.1", "myhost"]),
        # An IPv6 address as a Host header holds it: in brackets, written as browsers write it.
        ("::1", ["2001:DB8:0::5"], ["localhost", "127.0.0.1", "[::1]", "[2001:db8::5]"]),
        ("127.0.0.1", ["::ffff:127.0.0.1"], ["localhost", "127.0.0.1", "[::ffff:7f00:1]"]),
    ],
)
def test_allowed_hosts(host, extra, expected):
    assert allowed_hosts(host, extra) == expected


@pytest.mark.parametrize(
    ("host", "port", "url"),
    [
        ("127.0.0.1", 8000, "http://127.0.0.1:8000"),
        ("0.0.0.0", 8000, "http://localhost:8000"),  # every interface: this machine is one
        ("::", 9000, "http://localhost:9000"),
        ("::1", 8000, "http://[::1]:8000"),
        ("2001:DB8:0::5", 8000, "http://[2001:db8::5]:8000"),
        # An IPv4 address in IPv6 form: browsers write its last 32 bits in hex.
        ("::ffff:127.0.0.1", 8000, "http://[::ffff:7f00:1]:8000"),
        ("myhost", 80, "http://myhost:80"),
    ],
)
def test_the_page_url_is_one_a_browser_can_open(host, port, url):
    assert page_url(host, port) == url


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "2001:db8::5", "::ffff:127.0.0.1"])
def test_the_printed_url_is_served(served, capsys, host):
    assert main(["--host", host]) == 0
    url = capsys.readouterr().out.split(" on ", 1)[1].split()[0]
    [call] = served.calls
    browser = TestClient(call["app"], base_url=url)  # Host: [::1]:8000, as a browser sends it
    assert browser.get("/").status_code == 200
    assert browser.get("/api/health").status_code == 200


def test_the_allowed_hosts_reach_the_app(served):
    assert main(["--allowed-host", "search.example"]) == 0
    [call] = served.calls
    other = TestClient(call["app"], base_url="http://elsewhere.example")
    assert other.get("/api/health").status_code == 400
    named = TestClient(call["app"], base_url="http://search.example")
    assert named.get("/api/health").status_code == 200


def test_an_allowed_wildcard_names_every_subdomain(served):
    assert main(["--allowed-host", "*.example.com"]) == 0
    [call] = served.calls
    named = TestClient(call["app"], base_url="http://search.example.com")
    assert named.get("/api/health").status_code == 200


def test_an_allowed_ipv6_address_reaches_the_app(served):
    assert main(["--allowed-host", "2001:db8::7"]) == 0
    [call] = served.calls
    named = TestClient(call["app"], base_url="http://[2001:db8::7]:8000")
    assert named.get("/api/health").status_code == 200


def test_the_data_path_is_the_sample_by_default():
    args = cli.build_parser().parse_args([])
    assert Path(args.data).name == "sample.jsonl"


# ---------- the command's entry point, which needs no web extra itself ----------


def forget_the_web_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the next import of searchengine.web run it again, as in a new process."""
    loaded = [name for name in sys.modules if name.split(".")[:2] == ["searchengine", "web"]]
    for name in loaded:
        monkeypatch.delitem(sys.modules, name)


def test_the_command_starts_outside_the_web_package():
    pyproject = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["searchengine-web"] == "searchengine.web_entry:main"


def web_imports(source: str) -> list[str]:
    """What a module of the searchengine package imports from the web package.

    Every form counts, inside a function too: ``import searchengine.web.cli``,
    ``from .web.cli import main``, ``from . import web``. Each name is made
    absolute, so ``from .web_entry import main`` is not taken for the web
    package.
    """
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level <= 1, "a module of the package imports nothing above it"
            package = "searchengine" if node.level else ""
            module = ".".join(part for part in (package, node.module) if part)
            names += [module, *(f"{module}.{alias.name}" for alias in node.names)]
    return [name for name in names if (name + ".").startswith("searchengine.web.")]


@pytest.mark.parametrize(
    ("statement", "imports_the_web_package"),
    [
        ("import searchengine.web.cli", True),
        ("import searchengine.web as web", True),
        ("from searchengine import web", True),
        ("from searchengine.web import cli", True),
        ("from . import web", True),
        ("from .web.cli import main", True),
        ("def serve():\n    from .web.cli import main", True),
        ("from .web_entry import main", False),
        ("from . import web_entry", False),
        ("import searchengine.cli", False),
    ],
)
def test_the_cycle_check_sees_every_way_to_import_the_web_package(
    statement, imports_the_web_package
):
    assert bool(web_imports(statement)) is imports_the_web_package


def test_searchengine_cli_does_not_import_the_web_package():
    # The web package imports searchengine.cli, so an import back would make a cycle.
    source = (Path(__file__).parent.parent / "searchengine" / "cli.py").read_text("utf-8")
    assert web_imports(source) == []


def test_the_command_serves_the_page_when_the_web_extra_is_there(served):
    assert web_entry.main(["--port", "9000"]) == 0
    [call] = served.calls
    assert call["port"] == 9000


def test_without_the_web_extra_the_command_says_so_in_one_line(monkeypatch, capsys):
    forget_the_web_package(monkeypatch)
    monkeypatch.setitem(sys.modules, "fastapi", None)  # makes importing it fail
    assert web_entry.main(["--help"]) == 1  # even --help: the web package is imported first
    assert capsys.readouterr().err == (
        "searchengine-web: error: the search page needs the web extra: "
        "pip install 'searchengine-from-scratch[web]'\n"
    )


def test_a_missing_module_of_our_own_is_not_blamed_on_the_web_extra(monkeypatch):
    forget_the_web_package(monkeypatch)
    monkeypatch.setitem(sys.modules, "searchengine.highlight", None)
    with pytest.raises(ModuleNotFoundError) as missing:
        web_entry.main([])
    assert missing.value.name == "searchengine.highlight"
