# Evaluation (Phase 5)

## Golden set (Phase 4A)

Format: JSONL, `data/golden/golden.jsonl`, one record per question.

```json
{"id": "q1", "question": "...", "answer": "...", "type": "factoid",
 "split": "dev",
 "evidence": [{"source": "report.pdf", "start": 120, "end": 188, "text": "exact span text"}]}
```

- `type`: `factoid | multi_hop | numeric | unanswerable | boundary`
- `split`: `dev | test`
- Unanswerable questions have `evidence: []`.
- **Evidence is anchored to source spans** (`source` file name + `start`/`end` char offsets +
  exact quoted `text`), NOT to chunk ids: chunk ids change across chunking configs, spans do not.
  `text` must equal the stored document text at `[start:end]` exactly.

Validation (`tracerag.eval.golden.validate_golden`) checks span-vs-document text match, offset
ranges, unique ids, enum values, empty/non-empty evidence per type, and reports ALL problems at
once with the item id. Loading uses `load_golden(path, split=None)`.

Span -> chunk gold (`map_gold_chunks(item, chunks_for_doc)` -> `GoldMapping`) is derived on
demand against the current chunking:

- `chunk_ids`: chunk sequence numbers (`<doc_id>-<seq:04d>` suffix) whose ranges intersect a span.
- `fully_contained_in_single_chunk`: every span sits fully inside one chunk.
- `spans_chunks`: any span intersects 2+ chunks (candidate chunking failure signal).

Offset helper: `find_span_offsets(doc_text, quoted)` fails loudly on zero or multiple exact
matches; CLI `python -m tracerag.eval.golden add --source FILE --id ... --quote "..."` appends a
record with offsets computed automatically. `stats(items)` returns counts by type and split.

## Metrics (Phase 4B)

Retrieval: recall@k (fraction of gold chunks in top k), hit_rate@k, MRR, binary NDCG@k.
Unanswerable items are excluded from retrieval metrics and scored only on abstention
(`abstention_metrics`: precision / recall / false-abstain rate). Answers: `numeric_match`
(relative tolerance), normalized exact/contains `text_match`. `aggregate` gives per-group means
with a seeded bootstrap 95% CI (1000 resamples, numpy); `paired_bootstrap_diff` compares two
configs on the same questions.

## Judge (Phase 4B)

`LLMJudge` (separate LLM instance from the answering LLM): faithfulness (per-claim
supported/unsupported, score = supported/total) and correctness (correct / partially /
incorrect + short reason). Strict-JSON prompts with a tolerant parser; parse failures are
recorded, never crash. Results cached on disk keyed by sha256(prompt).
`export_for_review` writes a seeded CSV sample for hand-checking; `compute_agreement` gives
percent agreement + Cohen's kappa.

## Failure labels (Phase 4C)

`classify(item, gold_mapping, trace, judge_result, settings)` -> PASS / CHUNKING / RETRIEVAL /
RANKING / GENERATION / ABSTAIN_OK / ABSTAIN_WRONG / FALSE_ANSWER, in that decision order,
reorderable only via documented FailureConfig flags. `breakdown` gives counts+percentages
overall and per type; `export_failures_csv` lists question, label, evidence, answer.
Known limitation: the chunk-level containment check is a proxy; multi-hop items can be
mislabeled as CHUNKING.

## Eval runner (Phase 4D)

`run_eval(config, split, items, documents, ...)` builds a pipeline per EvalConfig
(chunk size/overlap, retrieval mode, rerank on/off, ef_search), re-chunks and re-indexes into
`<index_dir>/<config_hash>` (never the main index), recomputes gold chunk mappings for that
chunking, runs every question, and persists each run + per-item results to SQLite
(RunStore). Deterministic and resumable: completed questions (same config hash + split) are
skipped with zero LLM calls. Refuses split=test for tuned_on_test configs; warns when a config
hash runs on test more than once.

## Ablation grid (Phase 4D)

chunk_size {256,512,1024} x retrieval {vector,bm25,hybrid} x rerank {off,on} x ef_search
{20,50,100} = 54 configs. Default sweep is ONE-FACTOR-AT-A-TIME around the baseline
(`ofat_configs`); the full grid is behind `--full-grid` and always requires `--yes` after the
estimated LLM/judge call count is printed. Every claimed improvement must come from
`compare(run_a, run_b)` = paired bootstrap mean diff with a 95% CI on the same questions.

## CI gates (Phase 4D, dev split only, smoke subset, cached judge results)

`python -m benchmarks.ci_gates check` (exit 1 on violation; `accept` records the new baseline
in reports/baseline.json):

- HNSW recall@10 vs brute force >= 0.95 (skipped if not measured).
- retrieval recall@10 on dev not down > 2 points vs the last accepted run.
- faithfulness not down > 3 points.
- p95 retrieval latency not up > 20%.

## Reports (Phase 4D)

`tracerag.eval.report.write_report(runs, reports/<run_id>/)` writes report.md (metric table
with CIs, top failure labels), a stacked failure-breakdown bar per config, and metric-vs-factor
charts with CI error bars. matplotlib is a dev-only dependency.
