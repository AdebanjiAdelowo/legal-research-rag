# Experiment status

Which experiments have result files, which do not, and the exact command for each
that does not. Updated 2026-12-13. Corpus version `c1b900e309df`.

## Run, with results under `results/`

| Experiment | Result file | Setting |
|---|---|---|
| Retrieval: BM25, dense, hybrid | `retrieval/retrieval_section220.json` | BM25 and `bge-small-en-v1.5`, 2,000 test queries |
| Leakage control (masked against unmasked queries) | same file, `leakage_control` | BM25 and bge-small |
| Reranking | `rerank/rerank_bm25_minilm-l6.json`, `rerank/rerank_hybrid-score-bge-small_minilm-l6.json` | `ms-marco-MiniLM-L6-v2` |
| Chunking: section-aware, fixed 220, fixed 170 | `chunking/chunking_*.json` | BM25, `bge-small`, hybrid |
| Query decomposition | `decomposition/decomposition_*.json` | BM25, `bge-small`, hybrid; 600 multi-issue and 1,000 single-issue queries |
| Temporal leakage and outdated authority | `robustness/temporal_*.json` | BM25, `bge-small`, hybrid |
| Jurisdiction and scope detection | `robustness/jurisdiction_*.json` | BM25, `bge-small`, hybrid |
| Abstention | `abstention/abstention_bm25.json`, `abstention/abstention_bm25+minilm-l6.json` | BM25 score and cross-encoder score |
| Support-judge validation | `verification/judge_validation_lexical+nli-xsmall+nli-base.json` | 300 pairs of each kind, thresholds also tuned on development pairs |
| Citation-checker validation | `verification/citation_checker_lexical.json`, `verification/citation_checker_nli-xsmall.json` | Eight planted error types |
| Grounded generation, extractive | `rag/rag_extractive.json` | 300 test queries, normal and withheld evidence |
| Grounded generation, local language model | `rag/rag_tinyllama-1.1b.json` | `TinyLlama-1.1B-Chat-v1.0`, 100 test queries, three evidence passages |
| Error analysis | `analysis/error_analysis_bm25.json` | BM25 |
| Latency and resources | `systems/systems_bm25+bge-small+minilm-l6.json` | Apple M3 Pro |
| RQ2: legal against general encoder | `encoders/encoders_modernbert-general_vs_modernbert-legal.json`, per-query values beside it, provenance in `encoders/kaggle_run_v2/` | Kaggle Tesla T4, private kernel `adebanjiadelowo/legal-research-rag-gpu` version 2, commit `9ecd6f7`; fingerprint matched; 105 minutes |
| RQ2 control: exposure of the legal encoder to the test opinions | `encoders/training_exposure.json` | Local, CPU, from the saved per-query values; 3,317 public fine-tuning passages matched to 4,940 opinions |
| Container image | none (manual check) | Built locally with Docker 29.8: 589 MB, non-root user, health check passes; `/health`, `/answer`, `/report` and `/citations/validate` answered on the synthetic corpus |

## Kaggle v4 results

All five steps completed in 4 hours and 2 minutes at `18973fd`. The export
validator matched the corpus and benchmark fingerprint and scanned 3,406 text
probes with zero matches. The five JSON results are listed in the [Kaggle
handoff](KAGGLE_HANDOFF.md#the-follow-up-run-version-4). The imported provenance
is under `results/kaggle_runs/followup_18973fd0/`.

## Kaggle v5 results

Both experiments completed in 4 hours and 2 minutes at `007b619`. The
validated results and provenance are under `results/` and
`results/kaggle_runs/evidence_007b6196/`.

**BGE reranking over the legal hybrid.** Use the RQ2 legal encoder and its
development-selected BM25 weight of 0.5. The rerank experiment selects depth on
development queries, then records candidate recall, paired ranking metrics, and
added rerank latency on held-out queries. Run on a GPU with the expected corpus
built and the locked ML environment installed, from the repository root:

```bash
PYTHONPATH=src uv run --offline --locked --no-sync python -m legalrag.cli fingerprint --check kaggle/expected_fingerprint.json
PYTHONPATH=src uv run --offline --locked --no-sync python -m legalrag.cli index modernbert-legal
PYTHONPATH=src uv run --offline --locked --no-sync python -m legalrag.cli experiment rerank reranker=bge-reranker-v2-m3 encoder=modernbert-legal fusion=score alpha=0.5 k1=1.6 b=0.75
```

The offline uv flag applies to dependency resolution. Indexing and reranking
need network access on a machine without cached model weights. Prior T4 runs
took about 43 minutes to build the legal index and 51 minutes for BM25+BGE
reranking. Allow about 2.9 GB for the two model downloads and 342 MB for the
dense index, plus the existing corpus and Python environment. The dense
embeddings occupy about 684 MB as float32 in memory, alongside the corpus and
model runtime. The legal index is absent locally.

**Phi-3 with the quoted passage supplied.** The `gold_evidence=1` mode runs
normal retrieval and gold-supplied evidence on the same eligible subset of the
first 200 test queries. A query is eligible when its labeled gold paragraph is
in the index and its case predates the query. If the normal selection lacks the
gold passage, the experiment places a deterministic gold chunk first and fills
the remaining slots from the same retrieved ranking. It records both the
selected and eligible counts, citation support and abstention for each condition.
The context stays capped at four passages. This comparison measures the effect
of supplying and prioritizing the passage together.

The Kaggle `evidence` plan ran both experiments with the pinned v4 Phi-3
revision and judges. Phi-3 weights take about 7.6 GB on disk and need about 8 GB
of model memory alongside the roughly 2 GB corpus. Together with the hybrid
weights, allow at least 10.5 GB for model downloads, excluding the small judge,
and budget about 25 GB of scratch space for models, data, environment and index.
The v4 generation step took about 110 minutes on a T4 for two conditions, before
the eligibility restriction used here.

## Pending

No planned experiment is pending. The dense and hybrid variants of the chunking,
decomposition, temporal and jurisdiction experiments ran locally on 2026-12-12 at
`24f00f0` with `bge-small`. They have not been run with the legal encoder, whose index
is not held locally. The Kaggle `full` plan has not been run.

## Verified without being an experiment

- **Real-corpus smoke test.** `legalrag ask` with `configs/default.yaml` answered a
  question restricted to the Ninth Circuit before 2009 on the full corpus: the
  constraints were parsed and applied, evidence passages were selected from Supreme
  Court decisions, and verbatim statements were produced with their citation checks
  attached. This shows the pipeline runs end to end on real data; it is one query and
  measures nothing.
- **Kaggle preparation, local parts only.** Staging a Git bundle, cloning it and
  verifying the commit, refusing a dirty tree, the export filter, and the encoder
  experiment on a synthetic corpus with stand-in encoders are covered by tests. Kaggle v2 and v4 verified the locked Linux install, GPU execution and corpus
  fingerprint using the bundle source.
- **Continuous integration on GitHub.** The workflow runs on every push to the private
  remote. Both jobs (lint, format check, tests without the neural packages and the CLI
  on the synthetic corpus; container build and API checks) passed on `62f1d5d`
  (2026-10-11) and `d3a5582` (2026-12-06). The run before `62f1d5d` failed; that
  commit fixed it.

## Known gaps in what was run

- Generation experiments retrieve with BM25 only.
- The scope-detection questions were written by the author of the detection rules.
