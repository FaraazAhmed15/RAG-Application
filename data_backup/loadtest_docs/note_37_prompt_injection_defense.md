# Prompt injection defense (note 2)

This document discusses prompt injection defense as used in the TraceRAG engine. Prompt injection defense matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements prompt injection defense with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 2 of this note adds detail about how prompt injection defense interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for prompt injection defense are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
