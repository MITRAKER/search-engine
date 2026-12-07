"""The command line with --engine es, against a fake Elasticsearch client.

(--es-url without --engine uses searchengine.elasticsearch instead: see
tests/test_elasticsearch_backend.py, and the tests at the end of this file,
which check what the command sends it, and the errors for a server that is
not there or is not Elasticsearch. The checks of the arguments are shared,
so some tests here try both.)
"""

import json
import sys
from http.client import BadStatusLine
from io import BytesIO
from urllib.error import URLError

import pytest
from elastic_transport import ConnectionError as TransportConnectionError
from elastic_transport import ConnectionTimeout

from searchengine.cli import main
from searchengine.datasets import SAMPLE
from tests.fake_es import BAD_LINES, GOOD_LINE, fake_client, not_found, search_response

HIT = {
    "_id": "1",
    "_score": 1.234,
    "_source": {"title": "Inverted index"},
    "highlight": {"body": ["An <mark>inverted</mark> &lt;index&gt;"]},
}
EXPLANATION = {
    "matched": True,
    "explanation": {"value": 1.234, "description": "sum of:", "details": []},
}


def test_es_engine_fills_a_new_index_and_prints_results(capsys):
    client, fake = fake_client()
    fake.search_responses = [search_response([HIT], {"indexing": 1}), {"suggest": {}}]
    assert main(["--engine", "es", "inverted index"], es_client=client) == 0
    assert len(fake.called("bulk")[0]["operations"]) == 2 * 25  # the sample data
    out = capsys.readouterr().out
    assert "1. [ 1.234] Inverted index  (id=1)" in out
    assert "body: An [inverted] <index>" in out  # markup for the terminal, HTML unescaped
    assert "1 match in 3 ms. Categories: indexing (1)" in out


def test_es_engine_reuses_an_existing_index_and_can_explain(capsys):
    client, fake = fake_client(existing=True)
    fake.search_responses = [search_response([HIT, HIT], total=2), {"suggest": {}}]
    fake.explain_result = EXPLANATION
    assert main(["--engine", "es", "--explain", "inverted index"], es_client=client) == 0
    assert fake.called("bulk") == []
    out = capsys.readouterr().out
    assert "1.234  sum of:" in out
    assert "2 matches in 3 ms. Categories: none" in out


def test_es_engine_suggests_and_reports_no_results(capsys):
    client, fake = fake_client(existing=True)
    suggestion = {"suggest": {"word0": [{"options": [{"text": "elasticsearch"}]}]}}
    fake.search_responses = [search_response(), suggestion]
    assert main(["--engine", "es", "elastisearch"], es_client=client) == 0
    out = capsys.readouterr().out
    assert "Did you mean: elasticsearch?" in out
    assert "No results." in out


def test_unreachable_elasticsearch_gets_a_hint(capsys, monkeypatch):
    monkeypatch.setenv("ES_URL", "http://localhost:1")
    client, fake = fake_client()
    fake.fail_with = TransportConnectionError("refused")
    assert main(["--engine", "es", "x"], es_client=client) == 1
    error = capsys.readouterr().err
    assert "cannot reach Elasticsearch at http://localhost:1" in error
    assert "docker compose up -d --wait" in error  # --wait: until it answers


def test_a_timeout_is_a_one_line_error(capsys):
    client, fake = fake_client(existing=True)
    fake.fail_with = ConnectionTimeout("timed out")
    assert main(["--engine", "es", "x"], es_client=client) == 1
    error = capsys.readouterr().err
    assert error.startswith("searchengine: error: Elasticsearch: ")
    assert error.count("\n") == 1  # one line, no traceback


def test_elasticsearch_errors_are_one_line(capsys):
    client, fake = fake_client(existing=True)
    fake.fail_with = not_found({"error": "no such index"})
    assert main(["--engine", "es", "x"], es_client=client) == 1
    assert capsys.readouterr().err.startswith("searchengine: error: Elasticsearch: ")


def test_a_failed_fill_deletes_the_half_built_index(capsys):
    client, fake = fake_client()
    fake.bulk_errors = {"3": "mapper_parsing_exception"}
    assert main(["--engine", "es", "x"], es_client=client) == 1
    assert fake.called("indices.delete") == [{"index": "searchengine"}]
    assert "documents failed" in capsys.readouterr().err


@pytest.mark.parametrize("reindex", [[], ["--reindex"]])
def test_bad_queries_fail_before_the_index_is_touched(capsys, reindex):
    client, fake = fake_client(existing=True)
    too_many_words = " ".join(f"w{n}" for n in range(65))
    assert main(["--engine", "es", *reindex, too_many_words], es_client=client) == 1
    assert "limited to 64 terms" in capsys.readouterr().err
    assert fake.calls == []  # with --reindex too: the index is still there


@pytest.mark.parametrize("engine", [["--engine", "es"], ["--es-url", "http://127.0.0.1:9200"]])
def test_elasticsearch_refuses_tf_idf(capsys, engine):
    client, fake = fake_client(existing=True)
    with pytest.raises(SystemExit) as exit_info:
        main([*engine, "--ranker", "tfidf", "x"], es_client=client)
    assert exit_info.value.code == 2
    assert "BM25 only" in capsys.readouterr().err
    assert fake.calls == []


def test_reindex_reads_the_data_before_deleting_the_index(capsys, tmp_path):
    client, fake = fake_client(existing=True)
    missing = str(tmp_path / "no-such-file.jsonl")
    assert main(["--engine", "es", "--reindex", "--data", missing, "x"], es_client=client) == 1
    assert "No such file" in capsys.readouterr().err
    assert fake.called("indices.delete") == []
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "1", "title": "ok"}\nnot json\n', encoding="utf-8")
    assert main(["--engine", "es", "--reindex", "--data", str(bad), "x"], es_client=client) == 1
    assert fake.called("indices.delete") == []


@pytest.mark.parametrize(
    "bad",
    [
        '{"id": "26", "title": "late typo", "body": 7}',
        '{"id": "1", "title": "the id of the first document again"}',
        '{"title": "no id"}',
        '{"id": "27", "spelling": "a reserved field"}',
    ],
)
def test_reindex_checks_every_document_before_deleting_the_index(capsys, tmp_path, bad):
    client, fake = fake_client(existing=True)
    data = tmp_path / "data.jsonl"
    data.write_text(SAMPLE.read_text("utf-8") + bad + "\n", encoding="utf-8")
    assert main(["--engine", "es", "--reindex", "--data", str(data), "x"], es_client=client) == 1
    assert capsys.readouterr().err.startswith("searchengine: error: ")
    assert fake.called("indices.delete") == []
    assert fake.called("bulk") == []


@pytest.mark.parametrize("bad", BAD_LINES)
def test_reindex_refuses_what_elasticsearch_would_refuse_before_deleting_the_index(
    capsys, tmp_path, bad
):
    client, fake = fake_client(existing=True)
    data = tmp_path / "data.jsonl"
    data.write_text(f"{GOOD_LINE}\n{bad}\n", encoding="utf-8")
    argv = ["--engine", "es", "--index", "old", "-k", "1", "--reindex", "--data", str(data), "x"]
    assert main(argv, es_client=client) == 1
    error = capsys.readouterr().err
    assert error.startswith("searchengine: error: document 1: field ")
    assert error.count("\n") == 1  # one line, no traceback
    assert fake.calls == []  # the old index is untouched: not deleted, not marked


def test_an_unfinished_index_is_refused_until_it_is_recreated(capsys):
    client, fake = fake_client(existing=True)
    fake.mappings["_meta"]["complete"] = False  # a run was stopped while loading
    assert main(["--engine", "es", "x"], es_client=client) == 1
    assert "was not filled completely" in capsys.readouterr().err
    fake.search_responses = [search_response(), {"suggest": {}}]
    assert main(["--engine", "es", "--reindex", "x"], es_client=client) == 0
    assert fake.mappings["_meta"]["complete"] is True
    assert fake.mappings["_meta"]["documents"] == 25  # the sample data


def test_ctrl_c_during_the_fill_deletes_the_half_built_index(monkeypatch):
    client, fake = fake_client()

    def interrupted(**kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(fake, "bulk", interrupted)
    with pytest.raises(KeyboardInterrupt):
        main(["--engine", "es", "x"], es_client=client)
    assert fake.called("indices.delete") == [{"index": "searchengine"}]


def test_an_empty_index_name_is_refused_not_replaced(capsys):
    client, fake = fake_client(existing=True)
    assert main(["--engine", "es", "--index", "", "--reindex", "x"], es_client=client) == 1
    assert "invalid index name ''" in capsys.readouterr().err
    assert fake.calls == []  # the default index was not touched


@pytest.mark.parametrize(
    "arguments",
    [
        ["--category", "web"],
        ["--index", "notes"],
        ["--index", ""],
        ["--category", ""],
        ["--autocomplete"],
        ["--engine", "scratch", "--es-url", "http://localhost:9200"],
        ["--es-url", "http://localhost:9200", "--index", "notes"],  # a temporary index
        ["--es-url", "http://localhost:9200", "--reindex"],
    ],
)
def test_elasticsearch_options_need_the_es_engine(capsys, arguments):
    with pytest.raises(SystemExit) as exit_info:
        main([*arguments, "x"])
    assert exit_info.value.code == 2
    assert "need --engine es" in capsys.readouterr().err


def test_a_missing_elasticsearch_package_is_explained(capsys, monkeypatch):
    for module in ("elastic_transport", "elasticsearch", "searchengine.es_engine"):
        monkeypatch.setitem(sys.modules, module, None)  # makes importing it fail
    assert main(["--engine", "es", "x"]) == 1
    assert "pip install 'searchengine-from-scratch[es]'" in capsys.readouterr().err


URL = "http://127.0.0.1:9200"
TITLE_HIT = {"_id": "1", "_score": 1.0, "_source": {"title": "Inverted index"}}


def test_es_url_chooses_elasticsearch_at_that_url(capsys, monkeypatch):
    client, fake = fake_client(existing=True)
    fake.search_responses = [search_response([HIT]), {"suggest": {}}]
    urls = []

    def make_client(url):
        urls.append(url)
        return client

    monkeypatch.setattr("elasticsearch.Elasticsearch", make_client)
    assert main(["--engine", "es", "--es-url", URL, "inverted index"]) == 0
    assert urls == [URL]
    assert "1. [ 1.234] Inverted index  (id=1)" in capsys.readouterr().out


def test_an_unreachable_es_url_is_named(capsys):
    client, fake = fake_client()
    fake.fail_with = TransportConnectionError("refused")
    assert main(["--engine", "es", "--es-url", "http://localhost:1", "x"], es_client=client) == 1
    assert "cannot reach Elasticsearch at http://localhost:1." in capsys.readouterr().err


def test_autocomplete_prints_titles(capsys):
    client, fake = fake_client(existing=True)
    fake.search_responses = [search_response([TITLE_HIT])]
    arguments = ["--engine", "es", "--autocomplete", "-k", "3", "inverted ind"]
    assert main(arguments, es_client=client) == 0
    assert capsys.readouterr().out == "Inverted index\n"
    [search] = fake.called("search")
    assert search["size"] == 3
    assert search["query"]["multi_match"]["type"] == "bool_prefix"


def test_autocomplete_fills_a_new_index_first(capsys):
    client, fake = fake_client()
    fake.search_responses = [search_response([TITLE_HIT])]
    assert main(["--engine", "es", "--autocomplete", "inv"], es_client=client) == 0
    assert len(fake.called("bulk")[0]["operations"]) == 2 * 25  # the sample data
    assert capsys.readouterr().out == "Inverted index\n"


def test_a_bad_prefix_fails_before_the_index_is_touched(capsys):
    client, fake = fake_client(existing=True)
    assert main(["--engine", "es", "--autocomplete", "x" * 257], es_client=client) == 1
    assert "prefix is longer than 256 characters" in capsys.readouterr().err
    assert fake.calls == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--autocomplete", "--category", "web"],
        ["--autocomplete", "--explain"],
        ["--autocomplete", "--fuzzy"],
    ],
)
@pytest.mark.parametrize("engine", [["--engine", "es"], []])  # [] is a temporary index
def test_autocomplete_refuses_what_it_cannot_do(capsys, arguments, engine):
    with pytest.raises(SystemExit) as exit_info:
        main([*engine, "--es-url", URL, *arguments, "x"])
    assert exit_info.value.code == 2
    assert "--autocomplete" in capsys.readouterr().err


def test_autocomplete_with_the_es_engine_completes_at_most_20_titles(capsys):
    """A temporary index takes more, as in PR #10: see test_es_url_alone_completes_titles."""
    with pytest.raises(SystemExit) as exit_info:
        main(["--engine", "es", "--autocomplete", "-k", "21", "x"])
    assert exit_info.value.code == 2
    assert "-k must be between 1 and 20 with --autocomplete" in capsys.readouterr().err


@pytest.mark.parametrize(
    "url",
    [
        "file:///x",
        "localhost:9200",
        "http:///x",
        "http://localhost:99999",
        "http://user@localhost",
        "http://user:secret@localhost",
        "http://localhost/?pretty",
        "http://localhost/#top",
        "http://[::1",  # urlsplit itself refuses these two
        "http://es]:9200",
    ],
)
@pytest.mark.parametrize("engine", [["--engine", "es"], []])  # [] is a temporary index
def test_bad_es_urls_are_refused(capsys, url, engine):
    with pytest.raises(SystemExit) as exit_info:
        main([*engine, "--es-url", url, "x"])
    assert exit_info.value.code == 2
    assert "--es-url must" in capsys.readouterr().err


# ---------- --es-url alone: a temporary index, through searchengine.elasticsearch ----------

OTHER_URL = "http://127.0.0.1:9201"
# The answers to a temporary index's steps, when all goes well (the search aside).
CREATED: dict[str, object] = {}
LOADED: dict[str, object] = {"errors": False}
REFRESHED: dict[str, object] = {}
DELETED: dict[str, object] = {}


@pytest.fixture
def http(monkeypatch):
    """searchengine.elasticsearch's urlopen. Each request is kept as (method,
    URL, body) and gets the next answer: JSON, raw bytes, or an exception."""
    sent: list[tuple[str, str, str]] = []
    answers: list[object] = []

    def urlopen(request, *, timeout):
        sent.append((request.get_method(), request.full_url, (request.data or b"").decode()))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return BytesIO(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

    monkeypatch.setattr("searchengine.elasticsearch.urlopen", urlopen)
    return sent, answers


def test_es_url_alone_sends_every_option_to_a_temporary_index_there(http, capsys, tmp_path):
    sent, answers = http
    data = tmp_path / "notes.jsonl"
    data.write_text('{"id": "n1", "title": "Notes", "body": "x", "category": "web"}\n', "utf-8")
    hit = {"_id": "n1", "_score": 2.5, "_source": {"title": "Notes"}}
    explained = {**hit, "_explanation": {"description": "sum of:"}}
    counts = {"categories": {"buckets": [{"key": "web", "doc_count": 1}]}}
    found = {"hits": {"hits": [explained]}, "aggregations": counts}
    answers.extend([CREATED, LOADED, REFRESHED, found, DELETED])
    options = ["--mode", "and", "--fuzzy", "--category", "web", "--explain", "-k", "7"]
    assert main(["--es-url", OTHER_URL, "--data", str(data), *options, "x"]) == 0
    index = sent[0][1]
    assert index.startswith(f"{OTHER_URL}/searchengine-")
    urls = [index, f"{index}/_bulk", f"{index}/_refresh", f"{index}/_search", index]
    assert [(method, url) for method, url, _ in sent] == list(
        zip(["PUT", "POST", "POST", "POST", "DELETE"], urls, strict=True)
    )
    assert sent[1][2].startswith('{"create": {"_id": "n1"}}\n')  # the documents of --data
    search = json.loads(sent[3][2])
    assert (search["size"], search["explain"]) == (7, True)
    assert search["query"]["bool"]["filter"] == {"term": {"category": "web"}}
    words = search["query"]["bool"]["must"]["multi_match"]
    assert (words["operator"], words["fuzziness"]) == ("and", "AUTO")
    assert capsys.readouterr().out == (
        "1. [ 2.500] Notes  (id=n1)\n      sum of:\nCategories: web (1)\n"
    )


def test_es_url_alone_completes_titles(http, capsys):
    sent, answers = http
    answers.extend([CREATED, LOADED, REFRESHED, {"hits": {"hits": [TITLE_HIT]}}, DELETED])
    # More than --engine es's 20 titles: PR #10 took any -k up to 1,000.
    assert main(["--es-url", OTHER_URL, "--autocomplete", "-k", "21", "inverted ind"]) == 0
    assert capsys.readouterr().out == "Inverted index  (id=1)\n"
    assert all(url.startswith(f"{OTHER_URL}/searchengine-") for _, url, _ in sent)
    assert len(sent[1][2].splitlines()) == 2 * 25  # the sample data
    search = json.loads(sent[3][2])
    assert search["size"] == 21
    assert search["query"]["multi_match"]["type"] == "bool_prefix"


def test_es_url_alone_names_a_server_that_is_not_there(http, capsys):
    _, answers = http
    answers.append(URLError(ConnectionRefusedError(111, "Connection refused")))
    assert main(["--es-url", "http://localhost:1", "x"]) == 1
    assert capsys.readouterr().err == (
        "searchengine: error: cannot reach Elasticsearch at http://localhost:1. "
        "Start it with: docker compose up -d --wait\n"
    )


@pytest.mark.parametrize(
    ("replies", "reason"),
    [
        # http.client keeps the line's end: repr() keeps the message on one line.
        ([BadStatusLine("Not HTTP\r\n")], r"BadStatusLine('Not HTTP\r\n')"),
        ([b"<html></html>"], "JSONDecodeError('Expecting value: line 1 column 1 (char 0)')"),
        ([CREATED, {}, DELETED], "KeyError('errors')"),  # a load answer without "errors"
    ],
)
def test_es_url_alone_names_a_server_that_is_not_elasticsearch(http, capsys, replies, reason):
    _, answers = http
    answers.extend(replies)
    assert main(["--es-url", OTHER_URL, "x"]) == 1
    assert capsys.readouterr().err == (
        f"searchengine: error: {OTHER_URL} did not answer as Elasticsearch does: {reason}\n"
    )
    assert answers == []  # after a failed load, the index was deleted too
