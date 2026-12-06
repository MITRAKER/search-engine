**SciFact (dev claims)**: 5,183 documents, 300 judged queries.

| System | Engine | nDCG@10 | MRR@10 | P@10 | Recall@100 | MAP@100 | p (nDCG vs row 1) |
|---|---|---|---|---|---|---|---|
| BM25F, title x3 | scratch | 0.6860 | 0.6505 | 0.0900 | 0.9276 | 0.6450 |  |
| BM25F, equal weights | scratch | 0.6798 | 0.6442 | 0.0893 | 0.9276 | 0.6393 | 0.1305 |
| TF-IDF, title x3 | scratch | 0.6524 | 0.6138 | 0.0873 | 0.9092 | 0.6071 | 0.0003 |
| combined_fields, title x3 | es | 0.6860 | 0.6505 | 0.0900 | 0.9276 | 0.6450 | 1.0000 |
| best_fields, tie_breaker 0.5 | es | 0.6904 | 0.6564 | 0.0907 | 0.9142 | 0.6501 | 0.5130 |

| System | Engine | Mean ms | Median ms | p95 ms | p99 ms | Inside Elasticsearch, median ms |
|---|---|---|---|---|---|---|
| BM25F, title x3 | scratch | 8.68 | 8.13 | 16.51 | 18.94 |  |
| BM25F, equal weights | scratch | 8.89 | 8.47 | 16.85 | 21.97 |  |
| TF-IDF, title x3 | scratch | 5.81 | 5.40 | 11.85 | 15.72 |  |
| combined_fields, title x3 | es | 6.04 | 5.64 | 8.55 | 10.23 | 4.00 |
| best_fields, tie_breaker 0.5 | es | 5.45 | 5.14 | 7.55 | 9.83 | 3.00 |

Time to build the index: scratch 4.10 s, es 2.51 s.
