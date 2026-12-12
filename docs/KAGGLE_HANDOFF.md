# Kaggle handoff

Where remote GPU work stands and exactly what the next session should do. Updated
2026-12-12.

## Current state

**Nothing is running, queued or waiting to be submitted.** Versions 2, 4 and 5 are
complete, validated and imported. Do not resubmit any of them. On 2026-12-12 the kernel
status was `COMPLETE`. The experiments still open are listed under "Remaining
scientific experiments"; none has a prepared Kaggle plan. The `full` plan has never
been run: it repeats `encoders` and adds a wider set with a 7B generator (about 15 GB of
weights, two GPUs).

## Version 5 completed and imported

Kaggle accepted notebook version 5 on 2026-12-08. The Tesla T4 run
evaluated commit `007b6196dc72033c335001476efc160f47976d99` with the
`evidence` plan and completed in 14,491.4 seconds. All steps exited
successfully. Both result JSON files and provenance were imported after
the validator confirmed the corpus and benchmark fingerprint and found
zero matches across 3,406 text-leak probes.

Archive SHA-256:
`8e94d80dd9b3268ed41305c1c87f6891073b6bcb27508b0b165509c610ce51e7`.

## Before any new submission

1. Stage the commit to be evaluated. The `encoders`, `followup` and `evidence` plans are
   done, so the remaining experiments need a new plan and a new commit first.

   ```bash
   python kaggle/prepare.py --username adebanjiadelowo --out ~/kaggle-staging/legal-research-rag --plan <plan>
   /opt/anaconda3/bin/python kaggle/kaggle_ipv4.py datasets version \
       -p ~/kaggle-staging/legal-research-rag/source -m "<commit> <plan>"
   ```

2. Confirm that `COMMIT` and `PLAN` match in the staging folder and in the private
   dataset `adebanjiadelowo/legal-research-rag-src`, and that the staged runner equals
   the one at that commit.
3. Confirm that a GPU slot is free (the account allows two batch GPU sessions) and that
   enough weekly quota remains (see "Quota" under "Practical notes"). Do not interrupt
   another project's kernel.
4. Submit with a command of its own, never chained after another:

   ```bash
   /opt/anaconda3/bin/python kaggle/kaggle_ipv4.py kernels push \
       -p ~/kaggle-staging/legal-research-rag/kernel --accelerator NvidiaTeslaT4
   ```

5. Check the status once, record the version and commit below, then stop.

Nothing is pushed to GitHub without explicit authorisation.

## Kernel versions

Kernel `adebanjiadelowo/legal-research-rag-gpu` (private, Tesla T4):
https://www.kaggle.com/code/adebanjiadelowo/legal-research-rag-gpu

| Version | Commit | Plan | State | Outcome |
|---|---|---|---|---|
| 1 | `fa2a992` | encoders | error after 40 s | Runner did not find the bundle under `/kaggle/input`; fixed in `9ecd6f7` |
| 2 | `9ecd6f7` | encoders | **complete, validated, imported** | RQ2 results in `results/encoders/`, committed in `e6af5c6` |
| 3 | `9ecd6f7` | encoders | cancelled | **Submitted by mistake.** A duplicate of version 2; nothing imported. See below |
| 4 | `18973fd` | followup | **complete, validated, imported** | Submitted 2026-12-07 22:31 UTC; 14,528.7 s; five results, provenance in `results/kaggle_runs/followup_18973fd0/`, committed in `767c149` |
| 5 | `007b619` | evidence | **complete, validated, imported** | Submitted 2026-12-08; 14,491.4 s; two results, provenance in `results/kaggle_runs/evidence_007b6196/`, committed in `7fdf1f7` |

### Version 3: an accidental duplicate

A chained shell command pushed the kernel after its dataset-upload step had been
killed, so version 3 ran against the previous dataset version: the same commit and
plan as version 2. It added nothing new and was not imported. The kernel status on
2026-12-06, when version 3 was still the latest, was `CANCEL_ACKNOWLEDGED`.

The CLI has no cancel command, and the SDK's `cancel_kernel_session` needs a session
identifier that no authenticated call returned. Cancel from the kernel's web page.

## The follow-up run (version 4)

Experiment configuration, all from `plan_followup` in `kaggle/run_gpu_experiments.py`
at `18973fd`. BM25 uses the development-tuned k1 = 1.6, b = 0.75. No dense index is
built. Each step is independent: a failed step is recorded and the next still runs.

| Step | Command arguments | Model and revision | Expected result file |
|---|---|---|---|
| rerank | `rerank reranker=bge-reranker-v2-m3` | `BAAI/bge-reranker-v2-m3` at `953dc6f6`, half precision | `rerank/rerank_bm25_bge-reranker-v2-m3.json` |
| judge | `judge judges=lexical,nli-xsmall,nli-base,nli-large` | adds `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` at `b3546ea6` | `verification/judge_validation_lexical+nli-xsmall+nli-base+nli-large.json` |
| citations | `citations judge=nli-large limit=150` | same large judge | `verification/citation_checker_nli-large.json` |
| abstention | `abstention reranker=bge-reranker-v2-m3` | same reranker | `abstention/abstention_bm25+bge-reranker-v2-m3.json` |
| rag | `rag generator=hf:microsoft/Phi-3-mini-4k-instruct@f39ac1d2 limit=200 evidence_k=4 eval_judge=nli-xsmall filter_judge=lexical tag=phi3-mini-4k` | Phi-3-mini-4k-instruct at `f39ac1d2`, half precision | `rag/rag_phi3-mini-4k.json` |

Also expected in the export: `provenance.json` (commit, plan, machine, step timings,
`failed_steps`), `fingerprint.json`, `manifest.json`, `requirements-frozen.txt`,
`indexes/bm25/meta.json` and `logs/`.

Version 4 completed on 2026-12-08 in 14,528.7 seconds. All five steps
exited successfully. The archive passed validation and the five result files
and provenance were imported under `results/`. Archive SHA-256
`2e70135c7b6c1daa03a2da6c0da73389cc5ceeb88fc74f9072f38dbda72555e2`.

## When a run has finished

Do not resubmit. Retrieve, validate, then import.

```bash
cd ~/Documents/GitHub/legal-research-rag
OUT=~/kaggle-staging/legal-research-rag/output-v<N>        # one folder per version
mkdir -p $OUT && kaggle kernels output adebanjiadelowo/legal-research-rag-gpu -p $OUT

# Validation: file types and sizes, archive against files, commit, runner and uv.lock
# hashes, corpus fingerprint, step exit codes, result provenance, text-leak scan.
python kaggle/validate_export.py $OUT            # must print VALID
python kaggle/validate_export.py $OUT --import   # copies results and provenance

python scripts/make_results_tables.py
uv run pytest -q && uv run ruff check src tests app scripts kaggle
```

Then read the new numbers, update the README findings and `docs/error_analysis.md`
by hand (the tables are generated; the prose is not), update `docs/STATUS.md` and this
file, and commit locally. Report results as measured, including steps that failed and
results that go against expectation.

`kaggle kernels output` returns the latest finished version only. Version 2's output
is preserved locally in `~/kaggle-staging/legal-research-rag/output-v2/` (archive
SHA-256 `23ac7895694576d7cae611891541f23555832d1aae35864feef09f5b313f8394`).

## What has been verified

| Item | Evidence |
|---|---|
| Version 2 evaluated the intended commit | `provenance.json`: `9ecd6f70f4f1b9e9bb6b69e209e45235537acd73`; runner and `uv.lock` hashes equal the files at that commit |
| Same corpus and benchmark as the local results | `fingerprint.json` equals `kaggle/expected_fingerprint.json`: corpus `c1b900e309df`, 222,520 passages, 800 development and 2,000 test queries |
| No restricted text left Kaggle | export holds `.json`, `.log`, `.txt` only; 0 of 3,406 sampled benchmark and opinion text windows found |
| Results imported unchanged | `results/encoders/kaggle_run_v2/SHA256SUMS.json` |
| Validator agrees with the manual checks | `python kaggle/validate_export.py ~/kaggle-staging/legal-research-rag/output-v2` prints `VALID` |

## Practical notes

- **IPv6.** On this network the Kaggle CLI's uploads hang while connecting to the
  storage host. Use `kaggle/kaggle_ipv4.py` for `datasets version`, `datasets create`
  and `kernels push`. Read-only calls (`status`, `output`, `files`) work with the plain
  CLI.
- **Virtualenv.** macOS repeatedly marks `.venv/lib/python3.12/site-packages/*.pth`
  as hidden, which breaks `legalrag` and `uv run`. Fix with
  `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`, or prefix commands with
  `PYTHONPATH=$PWD/src`. Tests do not depend on it.
- **Never chain a submission** after a step that can fail or be interrupted. Version 3
  is the result of doing that.
- **Quota.** The account page shows 30 GPU hours a week, shared by every project on the
  account and refreshing Saturday 00:00 UTC. `kaggle/quota.py` prints the API's
  `totalTimeAllowed` (6 h) as the allowance, which under-reports what is left: 18.44 h
  had been used in the week of 2026-12-07 and version 4 was still accepted. Its
  hours-used figure matched the account page. Versions 4 and 5 took about 4 hours each.
- The staging folder `~/kaggle-staging/legal-research-rag/` is outside the repository
  and holds the bundle, the kernel files and the downloaded outputs.

## Remaining scientific experiments

1. Dense and hybrid retrieval in the chunking, decomposition, temporal and
   jurisdiction experiments, which use BM25 only.

The test of the legal encoder outside its training data was done locally on 2026-12-12
(`legalrag experiment exposure`) and needed neither a GPU nor a newer corpus.
