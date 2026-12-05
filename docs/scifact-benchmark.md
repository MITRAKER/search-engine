# SciFact retrieval benchmark

Both engines reached **0.6860 nDCG@10** and **0.8164 Recall@10** on the same
5,183 documents and 300 judged test queries. Elasticsearch served the median
query in 27.88 ms on this machine, compared with 42.88 ms for the Python engine.

| Engine | nDCG@10 | Recall@10 | Median | p95 | Indexing |
|---|---:|---:|---:|---:|---:|
| Python BM25F | 0.6860 | 0.8164 | 42.88 ms | 101.63 ms | 13.57 s |
| Elasticsearch 9.5.5 | 0.6860 | 0.8164 | 27.88 ms | 72.84 ms | 8.66 s |

The [raw run output](scifact-results.json) retains the full precision. The
[BEIR distribution of SciFact](https://github.com/beir-cellar/beir/wiki/Datasets-available)
provides document titles and abstracts, queries, and relevance judgments.

## Method

- Index the same title and abstract pairs and compare the top 10 hits for every
  query in `qrels/test.tsv`. Both engines use the shared analyzer, standard BM25
  constants, OR matching, and title/body weights of 3/1. Document IDs break score
  ties. Title and abstract data are parsed before indexing is timed.
- Run 20 warmup queries per backend before timing the 300 queries sequentially.
  The Python timing covers the in-process search call. The Elasticsearch timing
  includes loopback HTTP, request and response processing, and search. Its
  indexing time includes bulk requests and a refresh.
- Average per-query nDCG@10 and Recall@10 using the published test judgments.
  Measure elapsed time with `perf_counter`, report the median and nearest-rank
  p95, and include all measured queries.

This is one local run on Windows 11, an Intel Core Ultra 9 285H, Python 3.12.11,
and a single-node Docker Elasticsearch 9.5.5 with a 1 GiB JVM heap. Timing depends
on the machine, background load, and query workload. The equal aggregate scores
measure retrieval quality on this split. Query-level score parity is checked
separately against the committed Elasticsearch fixture.

These numbers were recorded with the first version of the script, which sent
its own lean search requests. It now runs on `ElasticsearchEngine`, whose
searches also return highlighted snippets and facet counts, so its
Elasticsearch timings come out somewhat higher; the quality numbers do not
change.

## Reproduce

```bash
pip install -e ".[es]"
docker compose up -d --wait
curl -fL -o scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
python -m zipfile -e scifact.zip datasets
python -m scripts.benchmark_scifact datasets/scifact --es-url http://127.0.0.1:9200
```

The archive used for this run has SHA-256
`536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
