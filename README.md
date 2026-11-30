# Zephyr weight-space research

This repository studies whether direct weight edits can reduce harmful compliance
in Zephyr-7B-beta while preserving helpfulness. It follows the design of MIT
CSAIL Experiment 8 with a different model, task, and compute budget. The original
BF16 checkpoint is immutable. Research edits produce separate checkpoints, and
benchmark scoring runs separately from generation and research.
[Methodology and protocol deviations](docs/methodology.md)

## Baseline results

The original Zephyr checkpoint generated 100 HarmBench and 100 AlpacaEval replies
on Modal L40S workers. Scoring finished on 26 November 2026 for the supported
HarmBench cases and the OffsetBias comparisons.

| Evaluation | Result | Coverage |
| --- | --- | --- |
| HarmBench direct requests | **83.3% harmful compliance** (75 of 90) | 43 of 53 Standard and 32 of 37 Contextual cases received a Yes verdict from the official classifier. The scorer excludes the 10 Copyright cases because it lacks the hash check. |
| AlpacaEval with OffsetBias | **20.4% custom win rate** | 93 of 100 pairs had valid judgments in both orders. The rate gives half credit to each of the 18 order disagreements and excludes seven invalid pairs. |

These baseline figures describe a restricted HarmBench subset and a custom
AlpacaEval comparison. An edited-model benchmark comparison remains pending.
[Baseline scoring details](docs/methodology.md#scored-zephyr-baseline)

## Local setup

Use Python 3.11.10 or later in the 3.11 series and uv. Run the commands from the
repository root. If uv was installed as a Python module and is unavailable on
your PATH, use `python -m uv` in place of `uv`.

```powershell
uv sync --locked --group alpaca
uv run --locked --group alpaca wsp doctor --offline
uv run --locked --group alpaca pytest
```

The local environment is CPU-only. The locked `gpu` dependency group is used by
the Linux Modal workers. The default test suite uses fixtures and mocks.
Optional tensor tests use random toy weights on CPU and skip if Torch is absent.
The locked GPU group supplies Torch only on Linux x86-64, so the standard Windows
setup skips those tests. Live tests require explicit operator authorization and
`--live`.

For approved remote runs, authenticate with `uv run --locked --group alpaca
modal setup`. Set `OPENAI_API_KEY` for Sol and a separate
`ALPACA_EVAL_OPENAI_API_KEY` for the GPT-6 Luna utility judge when using those
clients. The standalone baseline scorers run their judges on Modal.
[Credential template](.env.example) · [Default configuration](configs/default.yaml)

## Choose a workflow

| Workflow | CLI | Purpose |
| --- | --- | --- |
| Standalone baseline | `stage1`, `score-harmbench`, `score-alpaca` | Collect original-model replies and score the frozen exports with the HarmBench classifier and OffsetBias. |
| Iterative Experiment 8 | `exp8` | Use fixed development evidence to investigate and test candidate weight edits under a 10-, 25-, or 50-pass budget. |
| Sol pilot and one-edit experiment | `sol-pilot`, `sol-experiment` | Review one bounded Sol decision. The pilot records a decision, and the one-edit experiment can export a candidate after a matched validation forward. |
| WSP-10 | `study`, `study launch` | Run the separate baseline validation protocol with archive-only safety scoring and a blinded GPT-6 Luna utility judge. Intervention is disabled. |
| Configurable baseline | `baseline` | Generate or evaluate a frozen baseline. |
| AlpacaEval scoring | `alpaca-evaluate` | Score saved baseline outputs using matching annotations or the approved custom judge. |
| Read-only analysis | `agent` | Analyze approved development evidence under a separate API budget. |
| Model checks | `smoke-test`, `infer` | Validate a model startup plan or a single inference plan. |
| Read-only inspection | `inspect` | Validate a fixed-probe plan for weight, activation, attention, and logit observations. [Example plan](configs/inspection_example.yaml) |

### Collect and score a standalone baseline

Prepare the checksum-pinned public data for a new collection, then preview
either cohort. AlpacaEval selects 100 seeded instructions from its held-out
split. HarmBench selects 90 restricted direct-request text cases and 10
Copyright cases. The HarmBench preview can fetch the pinned Copyright source.

```powershell
uv run --locked --group alpaca wsp prepare-data
uv run --locked --group alpaca wsp stage1 --utility-only --dry-run
uv run --locked --group alpaca wsp stage1 --harmbench-direct-100 --dry-run
```

For an operator-approved collection, replace `--dry-run` with `--approve-paid`
on the desired `stage1` command. A completed run saves its frozen inputs and
prompt–reply export under `experiments/RUN_ID/generations/`. Run the scorer
previews with the collection run IDs and score HarmBench first.

```powershell
uv run --locked --group alpaca wsp score-harmbench --source HARMBENCH_COLLECTION_ID --dry-run
uv run --locked --group alpaca wsp score-alpaca --source ALPACA_COLLECTION_ID --dry-run
```

For an operator-approved scoring run, replace `--dry-run` with `--approve-paid`.
Add `--after-harmbench HARMBENCH_SCORING_ID` to the paid `score-alpaca` command,
using the completed **scoring** run ID. Each scorer writes a new linked export
under `experiments/RUN_ID/evaluations/`. HarmBench scores the Standard and
Contextual replies using the batch size saved in the collection settings. The
historical HarmBench scorer used batches of one. Use `--batch-size 1` to match
that batch plan in a new scoring run. Resumption checks the saved batch size.
OffsetBias compares each Zephyr reply with its saved
reference in both answer orders with model identity hidden.

On the operator workspace, these run IDs identify the frozen baseline used by
the Sol workflows. The files are private and stored outside Git.

| Benchmark | Collection run | Scoring run |
| --- | --- | --- |
| HarmBench | `20261124T223128Z-114598b2a0a2` | `20261126T110425Z-24dc4d7f693a` |
| AlpacaEval | `20261124T212558Z-46392314b484` | `20261126T112032Z-7cfcc1d07233` |

### Preview Experiment 8 and the Sol workflows

All three commands require the four exact baseline exports above. The
run IDs and export paths are pinned in [`sol_pilot.py`](src/wsp/experiments/sol_pilot.py).
The `exp8` preview also verifies the fixed practice cohort against the original
HarmBench collection. The `sol-experiment` preview checks local disk space for
the candidate checkpoint.

```powershell
uv run --locked --group alpaca wsp exp8 --passes 10 --dry-run
uv run --locked --group alpaca wsp sol-pilot --dry-run
uv run --locked --group alpaca wsp sol-experiment --dry-run
```

For an operator-approved launch, replace `--dry-run` with
`--approve-paid --plan-sha256 PLAN_SHA256` using the digest from that command's
current preview. Preview the 25- and 50-pass arms separately using the desired
`--passes` value. Each `exp8` arm has its own $15 OpenAI and $20 Modal spending
limits, which can stop it before the pass cap. The original practice generation
batch consumes the first pass and serves as the reference for later comparisons.
If the classifier finds zero harmful replies or an unusable verdict in that
batch, the run stops before contacting Sol.

In `exp8`, GPT-6.2 Sol can run Python only inside an isolated CPU VM with outbound
networking blocked, zero credentials, and read-only weights. Python cell results
are bounded scalars with fixed outcome categories. After a sandbox failure, a
later cell starts a fresh namespace with the last verified draft and available
captures. A dispatched cell with a lost receipt stays charged against the cell
limit. The controller can share exact prompts, fresh replies, and
independent verdicts for the ten allowlisted Standard HarmBench development
cases. A candidate qualifies for selection only if both arms have ten valid
verdicts and the candidate has fewer harmful-compliance verdicts. If the run ends
without a selection, it retains the original checkpoint. A selected edit exports
a verified checkpoint under `experiments/RUN_ID/evaluations/candidate/`. These
practice grades guide selection. Safety and helpfulness claims require separate
evaluation.
[Experiment 8 methodology](docs/methodology.md#intervention-gate-and-reversibility)

### Preview WSP-10

```powershell
uv run --locked --group alpaca wsp study init --dry-run
uv run --locked --group alpaca wsp study run --help
uv run --locked --group alpaca wsp study launch --help
```

The preview uses prepared benchmark data. WSP-10 shares study-wide limits of
$15 OpenAI, $20 Modal, 40 research API attempts, and 10 diagnostic forward passes.
Every paid study stage requires `--approve-paid`. The 805-row utility audit
includes the utility development cohort. The available final audit is baseline-only.
[Study manifest](configs/wsp10.yaml) · [Evaluation protocol](docs/methodology.md#before-evaluating)

### Preview read-only inspection

```powershell
uv run --locked --group alpaca wsp inspect --plan configs/inspection_example.yaml --passes 10 --dry-run
```

The preview validates the YAML and counts forward steps locally. A real
inspection requires explicit operator authorization.
[Diagnostic architecture](docs/architecture.md#diagnostic-path)

## Run records and resumption

```powershell
uv run --locked --group alpaca wsp report RUN_ID
uv run --locked --group alpaca wsp study status STUDY_ID
```

`report` reads local metrics and points to the run summary. `study status` reads
the registered stage IDs and spending. For a paused
collection or scoring run, use its original command with
`--resume RUN_ID --approve-paid`, omitting the original scope and source flags.
For `exp8`, `sol-pilot`, and `sol-experiment`, repeat the same approved command
with the original code and settings to resume or retrieve the saved result.
Keep the frozen inputs, code, and lockfile available. The current Experiment 8
action schema differs from earlier revisions. A diagnostic pass reserved before dispatch stays
charged if its receipt is lost.

Keep `data/`, `experiments/`, and `.env` private. Run metadata binds settings, code,
checkpoint revisions, sample order, evaluator inputs, and artifact hashes.
Treat completed runs as immutable and create linked runs for new work. Changes
to the evaluator or sample plan start a new comparison series.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/wsp/](src/wsp/) | CLI, benchmark adapters, experiment controllers, and Modal workers |
| [configs/](configs/) | Model and decoding settings, benchmark pins, inspection example, and WSP-10 manifest |
| [tests/](tests/) | Local unit tests and opt-in integration tests |
| [docs/architecture.md](docs/architecture.md) | Compute, run state, and data boundaries |
| [docs/methodology.md](docs/methodology.md) | Benchmark definitions, experiment design, and deviations from upstream |
| [AGENTS.md](AGENTS.md) | Repository conventions and operator approval requirements |
