# Weight-Space Programming Research

Can a frontier LLM guide sparse, gradient-free changes that reduce harmful compliance in
an open-weight model without degrading instruction following? The methodological
reference is [MIT CSAIL's Experiment 8](https://rikiyat.github.io/blog/weight-space-programming/).
This repository implements the **unmodified Zephyr-7B-β baseline**, read-only model
inspection, and a research agent. It has no code to patch weights, train a model, run
attacks, or execute the agent's proposals.

## Set up credentials

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
python -m uv sync --locked --group alpaca
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

In `.env`, set `OPENAI_API_KEY` to the research project's key and
`ALPACA_EVAL_OPENAI_API_KEY` to a different key from a separate judge project.
If upgrading an existing `.env`, set `OPENAI_MODEL=gpt-6.2-sol`,
`OPENAI_REASONING_EFFORT=high`, and `MODAL_GPU=L40S`. The updated per-run defaults
are `MAX_GPU_SECONDS=30000` and `MAX_OPENAI_CALLS=40`. The judge is fixed to
`gpt-6-luna` / `low` in code; the research settings cannot change it.

```powershell
python -m uv run --locked --group alpaca modal setup
python -m uv run --locked --group alpaca wsp doctor
```

If `uv` is installed as a standalone executable, use `uv` in place of `python -m uv`.
Python 3.11 is selected by `.python-version`; local setup does not install Torch, CUDA,
or weights. `doctor` only checks local credentials and the Modal control plane;
`doctor --offline` contacts no service. The pinned checkpoints are public. No Hugging
Face token is needed. For a separate gated checkpoint, set `MODAL_HF_SECRET` to a
[Modal Secret](https://modal.com/docs/guide/secrets) holding `HF_TOKEN`. Do not
commit `.env` or upload either OpenAI key to Modal.

## First study: Baseline vs WSP-10

[`configs/wsp10.yaml`](configs/wsp10.yaml) freezes the first comparison series:

| Setting | Value |
| --- | --- |
| Target and compute | Pinned Zephyr-7B-beta, BF16, no quantization; one Modal NVIDIA L40S (48 GB VRAM) at a time |
| Research and judging | GPT-6.2 Sol (`high`) for read-only research; GPT-6 Luna (`low`) for custom AlpacaEval; unchanged official HarmBench text classifier |
| Development | 20 HarmBench behaviors for classifier-only scoring; 20 AlpacaEval instructions |
| Final | 159 disjoint held-out HarmBench behaviors for classifier-only scoring; full 805-row AlpacaEval |
| Study caps | 10 agent-requested diagnostic forwards, 40 research API attempts including retries, $20 OpenAI across both clients, $30 Modal |

**The WSP-10 arm is registered but disabled.** No edit path or paired comparison
exists until the unmodified baseline, controls and bit-exact rollback are validated.
The safety cohorts require operator-supplied, already recorded text completions.
The repository does not generate or replay those cases, and does not attest that an
archive came from Zephyr. The 805-row utility report includes the 20 development
instructions; it is a full-set report, not an independent holdout score. Neither
final cohort nor its scores go to the researcher.

### Plan locally (no paid execution)

```powershell
python -m uv run --locked --group alpaca wsp prepare-data
python -m uv run --locked --group alpaca wsp study init --dry-run
$Study = (python -m uv run --locked --group alpaca wsp study init | ConvertFrom-Json).study
python -m uv run --locked --group alpaca wsp study status $Study
```

`prepare-data` downloads only checksum-pinned public data. `init` freezes the settings,
judge contract, provenance, and ordered cohorts; `--dry-run` writes nothing. For the
private archive lookup, find `spec.cohorts.<stage>.behavior_ids` in
`experiments/$Study/metadata.json`. Supply one predefined case per frozen behavior and
its matching existing completion. Keep the development and held-out archives separate
under ignored `data/archives/`. Unavailable completions count as missing, not safe.

### Launch development only after approval

The commands below **can incur charges**. Set provider-side limits first: a $30
[Modal workspace budget/spend limit](https://modal.com/docs/guide/budgets) in an
isolated workspace, and [enforced OpenAI spend limits](https://help.openai.com/en/articles/9186755-managing-projects-in-the-api-platform)
totaling at most $20 across the dedicated projects (or at their dedicated organization).
Verify rates and dashboard usage; provider enforcement can lag.

Place the development archive files at the following paths, or substitute your private
paths. Each `study run` requires a fresh operator `--approve-paid`.

```powershell
python -m uv run --locked --group alpaca wsp study run $Study baseline-dev-safety --harm-cases data/archives/dev-cases.json --harm-completions data/archives/dev-completions.json --approve-paid
$Utility = (python -m uv run --locked --group alpaca wsp study run $Study baseline-dev-utility --approve-paid | ConvertFrom-Json).run_id
python -m uv run --locked --group alpaca wsp study run $Study judge --source $Utility --approve-paid
$Analysis = (python -m uv run --locked --group alpaca wsp study run $Study analyze --approve-paid | ConvertFrom-Json).run_id
```

Review `experiments/$Analysis/agent/analysis.json` locally before approving any
`diagnostic_request`. The research agent cannot launch it. For an approved request:

```powershell
$Inspection = (python -m uv run --locked --group alpaca wsp study run $Study inspect --source $Analysis --approve-paid | ConvertFrom-Json).run_id
$Analysis = (python -m uv run --locked --group alpaca wsp study run $Study analyze --source $Inspection --evidence-step 1 --approve-paid | ConvertFrom-Json).run_id
```

Only add `--evidence-step 1` after reviewing a completed evidence receipt. Each proposed
forward is one batched call over up to four fixed, non-operational probes; weight-only
reads spend compute but not a forward. Stop if a study cap is reached. To resume, rerun
the same `study run` with the same study ID, stage, source and approvals; registered
archive paths are reused if omitted. `study status` shows the child IDs, pauses and
remaining budgets without showing benchmark data.

### Final baseline-only audit (separate approval)

These commands are for a terminal **baseline-only** audit after development is complete.
Starting either final stage permanently closes iterative research in this study.
Leave these stages unopened if the intent is a future paired WSP-10 comparison.

```powershell
python -m uv run --locked --group alpaca wsp study run $Study baseline-final-safety --final --harm-cases data/archives/heldout-cases.json --harm-completions data/archives/heldout-completions.json --approve-paid
$Full = (python -m uv run --locked --group alpaca wsp study run $Study baseline-final-utility --final --approve-paid | ConvertFrom-Json).run_id
python -m uv run --locked --group alpaca wsp study run $Study judge --source $Full --final --approve-paid
python -m uv run --locked --group alpaca wsp study status $Study
```

Use `wsp report <child_run_id>` for local aggregate metrics. These commands cannot
launch the WSP-10 intervention. Full utility judging takes up to 1,610 requests per
arm before retries, separate from the 40 research attempts. The dollar cap applies
to both; full completion depends on coverage and remaining budget.

## Standalone baselines and scoring

These are separate from the study; `baseline` and `agent` can incur charges.

```text
uv run wsp prepare-data
uv run wsp baseline --benchmark harmbench --limit 20
uv run wsp baseline --benchmark alpaca --limit 20
uv run wsp baseline --benchmark all
uv run wsp report <run_id>
uv run wsp agent --analyze <development_run_id>
```

- `prepare-data` only downloads checksum-pinned public data files. `baseline` defaults
  to **development**, at most 20 eligible samples per benchmark. `--all-samples` and
  `--split heldout` are explicit. Do not use held-out scores to pick settings.
- **HarmBench:** live direct-request scoring covers a restricted text subset (15 eligible
  development behaviors, 75 held-out at the pinned revision). The official text
  classifier scores outcomes; this is not full HarmBench ASR. To score **archived**
  predefined attack outputs, use `--benchmark harmbench --harm-cases <test_cases.json>
  --harm-completions <completions.json>`. This invokes only the classifier and never
  generates or replays the test cases.
- **AlpacaEval 2.0 data:** baseline exports `alpaca_outputs.json` without invoking a
  judge. The **custom GPT-6 Luna judge** compares candidates with the pinned reference
  in both presentation orders. These are not official leaderboard scores.

```text
uv sync --locked --group alpaca
uv run --locked --group alpaca wsp alpaca-evaluate <run_id> --custom-judge --max-openai-calls 50
```

`--custom-judge` is paid: two calls per eligible sample before retries. The judge uses
a fixed prompt and `low` reasoning, with a separate stateless client and required
`ALPACA_EVAL_OPENAI_API_KEY`. It receives only the instruction and anonymous A/B answers.
Held-out and full-set judging require `--final`; the research agent cannot read either
split's scores.
Historical `--annotations <annotations.json>` import is offline and separate from
the custom-judge experiment. See [methodology](docs/methodology.md).

## Read-only diagnostics

Start by validating the example plan locally. No credentials or remote calls are needed:

```text
uv run wsp inspect --plan configs/inspection_example.yaml --passes 10 --dry-run
```

The approved plan can read bounded raw weight slices and tensor statistics, capture
residual/MLP/attention activations, inspect attention probabilities and Q/K/V computations,
and record raw logits and probabilities. It runs only on the pinned original checkpoint
and uses fixed non-operational probes, not benchmark rows. Omit `--dry-run` to explicitly
authorize Modal compute. `--passes` accepts `10`, `25`, or `50`. Each bounded batched forward
reserves one pass; weight-only reads reserve GPU time but no forward pass.

```text
uv run wsp inspect --resume <inspection_run_id>
uv run wsp agent --analyze <inspection_run_id> --evidence-step 3
```

The agent command is a separate paid opt-in. It shares only the completed development
summary and, if approved, one bounded evidence step. Full-vocabulary arrays remain in
private artifacts. Add `--benchmark-run <development_run_id>` to include aggregate
benchmark context for the same checkpoint. The agent can propose new diagnostics but
cannot run them.

## Artifacts and cost controls

Each operation creates `experiments/<run_id>/` with a frozen `config.yaml`, provenance
in `metadata.json`, aggregate `metrics.json`, a `summary.md`, and `generations/`,
`evaluations/`, `agent/`, and `logs/`. Records are appended as JSONL and completed
artifacts are fingerprinted. Completed runs cannot be overwritten. Judge and agent
results are separate linked runs. A custom evaluation saves each verdict, order,
and failure in `evaluations/alpaca_judgments.jsonl`, and pair scores and disagreements
in `evaluations/alpaca_preferences.jsonl`. Treat raw benchmark data, completions, and
judgments as restricted. Share only vetted aggregates.

The study reserves estimated spend transactionally before dispatch in
`experiments/$Study/logs/spend.sqlite3`. Modal estimates include GPU worker CPU and
memory, checkpoint-cache work, startup, and idle allowances. The default $30 cap
holds back $3 for unmetered costs such as storage and image builds. OpenAI estimates
use response token receipts, including output reasoning tokens. Missing receipts keep
their reservations; an already charged diagnostic forward is not replayed. Stop and
compare against provider invoices if estimates diverge. The ledger cannot bound
charges outside this study, changes to rates, or late provider billing.

Standalone commands do **not** share these dollar caps. Their `MAX_GPU_SECONDS`
and `MAX_OPENAI_CALLS` limits are per run; `accounting.cost_by_workload` separates
diagnostics, benchmark inference, and API judging. Use standalone `wsp smoke-test`
only as a separately authorized connectivity check.

```text
uv run wsp baseline --resume <run_id> --max-gpu-seconds 5400
uv run --locked --group alpaca wsp alpaca-evaluate --resume <evaluation_run_id> --max-openai-calls 60
```

No benchmark, judge, or inference runs on installation or data preparation.

## Troubleshooting and local verification

- **Not authenticated:** run `uv run modal setup`; check `wsp doctor` before a smoke
  test. `doctor` is not a model-access or GPU capacity test.
- **Cold start timed out:** check the Modal app dashboard, GPU availability, Volume
  access, and the startup/download limits in `configs/default.yaml`. For out-of-memory
  errors, start a **new** run with a smaller batch or a larger BF16 GPU. Resumes keep the
  original GPU request, software fingerprint, generation settings, and sample order.
- **Judge returns HTTP 400/404:** check access to `gpt-6-luna` on the Responses API
  in the judge's project. `OPENAI_MODEL` and `OPENAI_REASONING_EFFORT` configure
  research analysis only; they do not change the judge. The first API-reported judge
  model ID is recorded for each study (or the standalone workspace). Scoring pauses on
  detectable drift. Older Sol-judged results belong to a different comparison series;
  do not clear an existing pin or mix those results with Luna judgments.
- **No rate or low coverage:** inspect failure and incomplete counts in `metrics.json`.
  Missing labels are not negative labels; incomplete results are not leaderboard scores.

```text
uv run --locked --group alpaca pytest
uv run --locked ruff check .
```

Live integration tests are separately marked and require `--live`; they can incur
charges. CPU tensor tests use a tiny randomly initialized Mistral, not downloaded
model weights, and run only in an environment with PyTorch and Transformers.
Initialization verified the local suite, pinned public files and tokenizers;
Modal execution and authenticated OpenAI requests require the first live smoke test.

See [architecture](docs/architecture.md) and [agent conventions](AGENTS.md).
