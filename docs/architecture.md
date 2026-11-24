# Architecture

| Layer | Code | Responsibility |
| --- | --- | --- |
| Local orchestration | `cli.py`, `config.py`, `experiments/`, `benchmarks/` | Configuration, pinned data, run plan, Modal submission, budgets, checkpoint receipts, AlpacaEval scoring and artifacts. |
| Remote compute | `compute/modal_app.py`, `inference.py`, `storage.py` | CPU snapshot preparation into a persistent Modal Volume; one warm causal model per GPU worker; separate target/classifier apps. |
| Diagnostic inspection | `inspection.py`, `compute/inspect_model.py`, `experiments/inspect.py` | Typed, operator-approved observations on fixed probes; dedicated read-only Modal worker and durable forward-pass budget. |
| Custom utility judge | `benchmarks/alpaca_judge.py`, `benchmarks/alpaca.py` | Operator-invoked, blinded GPT-6 Luna judgments with a comparison-series protocol pin and per-order receipts. |
| Read-only analysis | `agent/` | Local OpenAI Responses API, strict JSON schema, retry/usage accounting, aggregate interpretation. No tools or automatic next experiment. |
| Study orchestration | `experiments/wsp10.py`, `experiments/spend.py` | Frozen cohort and stage registration, budget ownership, durable cross-stage reservations, resumable operator-approved stages. |

## Compute

1. The private CPU Modal function resolves an omitted Hugging Face revision to a commit,
   downloads only safetensors and required metadata into a staging directory,
   hashes file bytes, validates the inventory, and atomically publishes a
   commit-addressed snapshot. Cache hits are rehashed on CPU, not downloaded. A
   pending publication never doubles as a valid cache entry. Coordinate independent
   experiments sharing a Volume so first-time downloads do not race.
2. A GPU worker mounts the cache read-only, verifies its snapshot manifest against
   the CPU receipt, loads a single model at startup, and uses PyTorch BF16 with
   `eval()` and `inference_mode()`. Zephyr uses its tokenizer's original chat template
   with an assistant-generation marker and no added duplicate special tokens.
3. The local client invokes private Modal methods, one batch at a time, inside an
   ephemeral non-detached App. The target App exits before the classifier App starts.
   Both default to zero idle capacity and one container maximum. A batch result
   records CUDA memory and hardware; measured model load time is de-duplicated by
   worker instance. GPU/CUDA/Python/dependency versions are in run provenance.

## State and boundaries

`Run` owns a private run directory, atomic JSON/YAML snapshots, and an exclusive writer
lock. Resume verifies the saved plan, configuration, source/lockfile fingerprint,
dataset hashes, and remote checkpoint proof. Generation replays the exact original
batch composition only if a record from that batch is missing or transiently failed.
A torn final JSONL line is ignored and repaired on append. Completed artifacts have
SHA-256 receipts in `metadata.json`; this detects accidental modification, not forgery
by a user with write access.

`data/development` and `data/heldout` hold private prepared files. On POSIX the run and
data leaf directories use `0700`; on supported Windows/Python 3.11.10+ the owner/admin
ACL is applied on creation. This is not a multi-user sandbox: use private storage and
a separate operator/account for a genuinely blinded holdout. Keep Modal workspace
access, backups and dashboard logs restricted. Benchmark requests and completions
are processed inside that Modal workspace; they do not go to the research agent.
Only the instruction and two anonymously presented answers are sent to the explicitly
invoked AlpacaEval judge. It uses a separate model, client and key, with no shared
conversation, prior response IDs, or tools. The judge writes
judgments into its own linked evaluation run. The researcher only consumes typed
aggregates from completed development runs and writes to a different analysis run.
Held-out/full custom evaluation requires `--final`; it does not grant the researcher
access. A separate credential/project strengthens the operator boundary.

`experiments/<study_id>/.alpaca-judge/pin.json` (or the standalone workspace pin)
records the immutable rubric/schema and implementation fingerprints, fixed request
parameters, and first API-reported model identifier. Completed source
artifacts and evaluation receipts are hash-verified; in-pair checkpoints avoid
repeating a completed judgment after a budget pause.

## Diagnostic path

`wsp inspect` accepts YAML with three operation types: `catalog`, `weights`, and
`forward`. The local command validates the plan and pins it in run metadata; the Modal
worker validates each request again. It receives probe IDs, integer indices and bounded
slice descriptions, not Python code, filesystem paths, arbitrary text or held-out rows.
The worker builds every probe input from its code-pinned manifest. It uses the same
immutable checkpoint cache as generation, in a separate read-only GPU worker. There is
no API to write weights or replace an activation or output.

During a diagnostic forward, observation-only hooks on selected Mistral modules record
intermediate outputs. Hooks return no replacements and are removed even on failure.
Attention inspection captures the actual eager probabilities and Q/K/V projections,
and reconstructs only the requested pre-mask scaled scores using the same rotary
transform and grouped-query mapping. Diagnostic execution uses `inference_mode`,
right padding with an explicit mask, no training loss and no KV cache. Paying for
one diagnostic forward allows at most four fixed probes of 128 input tokens each.

`evaluations/inspection-NNN.json` is a typed evidence receipt bound to the query,
probe manifest and checkpoint fingerprint. Receipts can include one full vocabulary
distribution per query; this is never included in the agent payload. Evidence shared
with the agent is limited to one explicitly approved completed development step,
with a 36,000-byte JSON cap after dense arrays are removed.

## Study spending and resume

The study directory owns a transactional SQLite ledger. It binds stage child IDs and
the first verified receipt for each checkpoint role to a single frozen study. A study
lock serializes stage execution. Resume uses the same child, including already saved
batches and judge orders. Standalone commands cannot resume or analyze study children
outside that ledger.

Dollar reservations and count checks commit before dispatch. Token usage receipts and
Modal wall-time estimates settle successful operations; a missing receipt keeps the
reservation. A diagnostic step charged in the study ledger is never replayed, even if
the per-run JSONL dispatch record was lost. The OpenAI cap covers judge and research
traffic together, but only research attempts count toward 40. The Modal cap covers
estimated CPU, GPU and memory time including startup and idle allowances, with headroom
for costs without per-call receipts. GPU timeouts request cancellation and ephemeral
App shutdown. Actual billing can differ; use provider-side budgets as well.
