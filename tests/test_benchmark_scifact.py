import json
from contextlib import contextmanager
from math import log2

import pytest

from scripts import benchmark_scifact
from searchengine import Hit, InvertedIndex
from searchengine.elasticsearch import SearchResult


def test_metrics_account_for_positions_and_unretrieved_relevant_documents():
    ranked = [Hit("unjudged", 4, ""), Hit("good", 3, ""), Hit("better", 2, "")]
    ndcg, recall = benchmark_scifact.retrieval_metrics(ranked, {"good": 1, "better": 2, "miss": 1})
    assert ndcg == pytest.approx((1 / log2(3) + 3 / 2) / (3 + 1 / log2(3) + 1 / 2))
    assert recall == pytest.approx(2 / 3)
    assert benchmark_scifact.retrieval_metrics(ranked, {"good": 0}) == (0, 0)


@pytest.fixture
def tiny_scifact(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq42\td2\t1\nq7\td1\t1\n", encoding="utf-8"
    )
    (tmp_path / "queries.jsonl").write_text(
        '{"_id":"q7","text":"index"}\n{"_id":"q42","text":"ranking"}\n', encoding="utf-8"
    )
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id":"d1","title":"index","text":""}\n{"_id":"d2","title":"ranking","text":""}\n',
        encoding="utf-8",
    )
    return tmp_path


def test_benchmark_validates_nonempty_inputs(tiny_scifact):
    (tiny_scifact / "corpus.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="corpus is empty"):
        benchmark_scifact.run(tiny_scifact, "http://localhost")
    (tiny_scifact / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="at least one judged query"):
        benchmark_scifact.load_test_cases(tiny_scifact)


def test_benchmark_cli_emits_metrics_for_both_backends(tiny_scifact, capsys, monkeypatch):
    class TestIndex:
        def __init__(self) -> None:
            self.index = InvertedIndex()

        def version(self):
            return "9.5.5"

        def add_many(self, docs):
            return self.index.add_many(docs)

        def search(self, query, *, k=10):
            return SearchResult(self.index.search(query, k=k), {}, {})

    @contextmanager
    def temporary(url):
        assert url == "http://localhost:9200"
        yield TestIndex()

    monkeypatch.setattr("searchengine.elasticsearch.ElasticsearchIndex.temporary", temporary)
    assert benchmark_scifact.main([str(tiny_scifact)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert (data["documents"], data["queries"], data["k"]) == (2, 2, 10)
    assert data["elasticsearch_version"] == "9.5.5"
    for backend in ("scratch", "elasticsearch"):
        assert data[backend]["ndcg@10"] == 1.0
        assert data[backend]["recall@10"] == 1.0
        assert data[backend]["p95_ms"] >= data[backend]["median_ms"] >= 0
