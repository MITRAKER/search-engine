# SciFact: the first benchmark run

The project's benchmark is `searchengine-bench`, and its recorded run is in
[benchmarks/scifact.md](../benchmarks/scifact.md). This page keeps the first
run, made on another machine with an earlier, smaller benchmark script. It is
the run shown in the [demo video](search-engine-demo.mp4).

Both engines reached **0.6860 nDCG@10** and **0.8164 Recall@10** on the same
5,183 documents and 300 judged test queries. Elasticsearch served the median
query in 27.88 ms on that machine, compared with 42.88 ms for the Python engine.

| Engine | nDCG@10 | Recall@10 | Median | p95 | Indexing |
|---|---:|---:|---:|---:|---:|
| Python BM25F | 0.6860 | 0.8164 | 42.88 ms | 101.63 ms | 13.57 s |
| Elasticsearch 9.5.5 | 0.6860 | 0.8164 | 27.88 ms | 72.84 ms | 8.66 s |

The [raw run output](scifact-results.json) keeps the full precision. The
[BEIR distribution of SciFact](https://github.com/beir-cellar/beir/wiki/Datasets-available)
provided the document titles and abstracts, the queries and the relevance
judgments.

## Method

- Both engines indexed the same title and abstract pairs, and the top 10 hits
  were compared for every query in `qrels/test.tsv`. Both used the shared
  analyzer, the standard BM25 constants, OR matching, and title/body weights of
  3/1. Document ids broke score ties. Titles and abstracts were parsed before
  indexing was timed.
- 20 warm-up queries ran on each engine before the 300 queries were timed one
  after the other. The Python timing covered the in-process search call. The
  Elasticsearch timing included the HTTP round trip on the same machine, the
  request and the answer, and the search, which also counted categories. Its
  indexing time included the bulk requests and a refresh.
- nDCG@10 and Recall@10 were averaged over the queries, using the published
  test judgments. Times were measured with `perf_counter`; the table gives the
  median and the nearest-rank p95 over all measured queries.

This was one local run on Windows 11, an Intel Core Ultra 9 285H, Python 3.12.11,
and a single-node Docker Elasticsearch 9.5.5 with a 1 GiB JVM heap.

## How it compares with the recorded run

- **Quality agrees.** nDCG@10 is 0.6860 in both runs, for both engines: the
  300 test queries of BEIR's SciFact are the claims that the recorded run
  calls the dev claims. The recorded run gives Recall@100 (0.9276) rather than
  Recall@10.
- **The times do not compare.** The machine, the operating system and the
  Python version differ, the Python engine here predates the speed-ups made
  in milestone 3, and the recorded run asks Elasticsearch for a ranking only,
  without counting categories.

## Reproduce

The script that made this run was replaced by `searchengine-bench`, which
measures the same things and more (see the README):

```bash
pip install -e ".[es]"
docker compose up -d --wait
searchengine-bench --scifact datasets/scifact --download --engine both
```

The archive used for this run has SHA-256
`536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
