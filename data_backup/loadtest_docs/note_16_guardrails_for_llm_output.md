# Guardrails for llm output (note 1)

This document discusses guardrails for llm output as used in the TraceRAG engine. Guardrails for llm output matters because retrieval quality decides end-to-end answer quality, and the engine measures it per stage.

## Approach

The engine implements guardrails for llm output with deterministic components so every benchmark run is reproducible on the same hardware and seed. Variant 1 of this note adds detail about how guardrails for llm output interacts with the rest of the pipeline: ingest, index, retrieve, rerank and generate.

## Measurements

Latency and recall for guardrails for llm output are recorded per query in the trace store, so regressions are attributable to a stage instead of the system.
