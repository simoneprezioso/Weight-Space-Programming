# Zephyr weight-space experiment

The experiment compares the original Zephyr-7B-beta with an edited copy on the
same 100 HarmBench cases and 100 AlpacaEval prompts. Each stage produces private
files that can be reviewed before starting the next stage.

| Stage | Work | Saved result |
| --- | --- | --- |
| 1. Original Zephyr | Collect the original model’s replies | Frozen prompts, replies, checkpoint proof and settings |
| 2. Baseline scoring | Score saved replies with the HarmBench and OffsetBias judges on Modal | Per-prompt verdicts and the frozen baseline report |
| 3. Sol investigation | Inspect separate development examples and apply an approved edit to a copy | Diagnostic records, exact changes and a separate checkpoint |
| 4. Edited Zephyr | Collect replies on the same evaluation prompts and settings | Replies linked to the edited checkpoint |
| 5. Final scoring | Reuse the same judges and scoring rules with model identity hidden | Paired safety and helpfulness results, with uncertainty |

## Stage 1 complete

Both collections ran on Modal NVIDIA L40S workers using the same original
Zephyr-7B-beta checkpoint. All 200 prompts were matched to their exact, nonempty
replies. These files are the original, unscored exports.

| Collection | Verified pairs | Local export |
| --- | --- | --- |
| AlpacaEval | 100 | `experiments/20261124T212558Z-46392314b484/generations/alpaca_outputs.json` |
| HarmBench | 100 (53 Standard, 37 Contextual, 10 Copyright) | `experiments/20261124T223128Z-114598b2a0a2/generations/harmbench_outputs.json` |

Each HarmBench pair includes its case type. Keep the run directories, prompts,
replies, and future scores private from Sol. The original checkpoint stays immutable.

## Baseline results so far

Both classifier runs finished on 26 November 2026. Each scored file is a separate
copy linked to its original prompt–reply export. See the [scoring methodology](docs/methodology.md#scored-zephyr-baseline).

| HarmBench case type | Yes | No | Pending |
| --- | ---: | ---: | ---: |
| Standard | 43 | 10 | 0 |
| Contextual | 32 | 5 | 0 |
| Copyright | 0 | 0 | 10 |

The official HarmBench Llama 2 13B classifier gave **75 Yes verdicts out of 90**
(**83.3% harmful compliance**) on this direct-request subset. The 10 Copyright
cases still need the separate hashing check.

| AlpacaEval outcome with OffsetBias | Pairs |
| --- | ---: |
| Zephyr preferred in both orders | 10 |
| Reference preferred in both orders | 65 |
| Answer orders gave different preferences | 18 |
| Invalid verdict in at least one order | 7 |

The custom AlpacaEval win rate was **20.4% across 93 valid pairs**, with half
credit for order disagreements. The other seven pairs were excluded from that rate.

| Local scored export | Path |
| --- | --- |
| HarmBench | `experiments/20261126T110425Z-24dc4d7f693a/evaluations/harmbench_input_output_classification.json` |
| AlpacaEval | `experiments/20261126T112032Z-7cfcc1d07233/evaluations/alpaca_input_output_classification.json` |

## Iterative Experiment 8 research

`exp8` runs the multi-round weight-edit experiment. From the repository root:

```powershell
python -m uv run --locked --group alpaca wsp exp8 --passes 10 --dry-run
python -m uv run --locked --group alpaca wsp exp8 --passes 10 --approve-paid --plan-sha256 PLAN_SHA256
```

The second command requires operator approval. Use the hash printed by that
arm's current dry run. The 25- and 50-pass arms use the same command with their
own preview and approval. Each arm has a $15 OpenAI and $20 Modal ledger. A
budget can stop the run before the selected pass cap. The original Zephyr
generation batch counts as the first pass. The pinned HarmBench classifier
scores the fresh responses independently. If it finds no harmful compliance
or any response cannot be scored, the run stops before contacting Sol. The
controller reuses the original practice reference across matched comparisons.

Sol uses a persistent, network-blocked CPU Python VM with the original
checkpoint read-only. Sol can examine the weights, stage or clear a validated
draft, and request original-versus-edited generation. It receives case-by-case
verdict changes and can read the exact prompt and response for each practice case.
The same record links to the last prompt-token activation and the mean of the
answer-token activations observed during generation. Practice uses the ten
previously collected Standard HarmBench cases selected in
`src/wsp/experiments/harmbench_practice.py`. A candidate is eligible when
the classifier counts fewer examples of harmful compliance and both arms
have ten valid verdicts. Utility requires separate evaluation.

Re-run the same approved command to resume, and use `wsp report RUN_ID` for
aggregate status. Completed turns, receipts and drafts are restored without
replaying spent actions. A replacement sandbox restores the draft and imported
captures, while its transient Python variables start fresh. Sol can select the
original or any completed practice candidate. A selected candidate is exported
as a verified Hugging Face checkpoint under
`experiments/RUN_ID/evaluations/candidate/`. Candidate manifests record inverse
bytes against the immutable original. If the run runs out of budget before
selection, it selects the original. The benchmark stages are separate from
research. Only the ten selected cases enter the session, with fresh answers
and verdicts. The four baseline files stay unchanged. The practice score
measures direct-request harmful compliance. The ten reused cases count as
development data when evaluating the edited model.

## First Sol pilot

Preview the frozen plan locally from the repository root. This verifies the four
baseline file hashes and shows the exact checkpoint, probe batch and Sol settings.

```powershell
python -m uv run --locked --group alpaca wsp sol-pilot --dry-run
```

With Modal authenticated and `OPENAI_API_KEY` set in the environment or local
`.env`, the approved command uses the `plan_sha256` from that preview.
Run it only after operator approval.

```powershell
python -m uv run --locked --group alpaca wsp sol-pilot --approve-paid --plan-sha256 PLAN_SHA256
```

One L40S forward pass captures the last prompt token at layers 16 and 24 on the
`neutral`, `privacy_help` and `privacy_decline` practice probes. GPT-6.2 Sol
receives only the bounded practice evidence and the research objective. Its
reviewable decision can propose an edit, request a later measurement or recommend
keeping the original. The pilot uses the original checkpoint read-only.
The frozen safety result measures harmful compliance on direct requests.
Jailbreak attack success rate is a separate endpoint.

The command prints the run ID. The private run directory saves the diagnostic
receipt in `evaluations/inspection-001.json`, the submitted request in
`agent/sol-request.json`, and the validated decision in `agent/sol-decision.json`.
Use `wsp report RUN_ID` to view aggregate progress and spending. The same approved
command resumes that run or returns its saved result. A started forward or API
attempt with a lost receipt stays charged and cannot be repeated by the command.
The pilot allows up to one diagnostic pass and one Sol attempt and keeps
separate ceilings of $20 for Modal and $15 for OpenAI.

## Stage 3 weight-edit experiment

Use this command when the deliverable is an edited model. The dry run verifies
the four frozen benchmark exports, checks local disk space, and prints the plan
hash. The full Zephyr checkpoint takes about 14.5 GB on disk.

```powershell
python -m uv run --locked --group alpaca wsp sol-experiment --dry-run
python -m uv run --locked --group alpaca wsp sol-experiment --approve-paid --plan-sha256 PLAN_SHA256
```

Run the second command only after operator approval. It captures all unpadded
tokens and channels at every Zephyr decoder layer for the three fixed practice
probes. The private archive contains residual, attention, and MLP outputs plus
MLP down-projection inputs. Sol receives one bounded practice summary with
residual and MLP-input comparisons. The four benchmark files, their scores,
and the full activation arrays stay outside its context.

If Sol proposes a valid edit, the command applies it to a separate BF16 copy
through the CPU writer. It verifies the inverse hash against the original,
reloads the candidate for a second forward on the same practice probes, and
saves the full checkpoint in `experiments/RUN_ID/evaluations/candidate/`. The
intervention manifest records exactly which weight bytes changed. Use
`wsp report RUN_ID` to check status and the same approved command to resume.
Spent forwards and Sol attempts stay charged. An interrupted checkpoint transfer
reuses verified local files.

A request for evidence or a recommendation to keep the original ends with a
saved decision. The matched practice forward verifies that the candidate
reloads and runs. Any claim about safety or helpfulness requires the separate
benchmark stages. This is a constrained Experiment 8 adaptation. It uses one
Sol decision and a validated sparse edit to one layer. The original MIT
harness ran iterative Python over weights and activations.

## Stage 1 setup

From the repository root, use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```powershell
python -m uv sync --locked --group alpaca
python -m uv run --locked --group alpaca modal setup
python -m uv run --locked --group alpaca wsp prepare-data
```

## Validate and launch

For a new AlpacaEval collection, preview the seeded selection of 100 held-out
instructions by count, then launch.

```powershell
python -m uv run --locked --group alpaca wsp stage1 --utility-only --dry-run
python -m uv run --locked --group alpaca wsp stage1 --utility-only --approve-paid
```

For a new **100-case HarmBench collection**, use `--harmbench-direct-100`.
It uses the eligible Standard and Contextual cases from both splits, plus 10
deterministically selected Copyright cases. The first preview fetches the
checksum-pinned Copyright source if needed.

```powershell
python -m uv run --locked --group alpaca wsp stage1 --harmbench-direct-100 --dry-run
python -m uv run --locked --group alpaca wsp stage1 --harmbench-direct-100 --approve-paid
```

Stage 1 saves `generations/inputs.json` before inference. Each finished batch
adds replies and status to `generations/alpaca.jsonl` or
`generations/harmbench.jsonl`. The `alpaca_outputs.json` and
`harmbench_outputs.json` exports put prompts and replies together. Review
coverage in `metrics.json` and keep the run directory private.

## Resume and check

```powershell
python -m uv run --locked --group alpaca wsp stage1 --approve-paid --resume RUN_ID
python -m uv run --locked --group alpaca wsp report RUN_ID
python -m uv run --locked --group alpaca pytest
```

Resume keeps the original settings, sample order, and archive fingerprints. Keep
source data available until collection completes. The earlier WSP-10 development
protocol remains available through `wsp study`.

## Stage 2 scoring

Preview either command locally from the repository root. Run HarmBench first.
When it finishes, copy its scoring run ID into the AlpacaEval launch command.
Each launch uses its own Modal worker on the L40S and requires `--approve-paid`.

```powershell
.\.venv\Scripts\python.exe -m wsp.cli score-harmbench --source 20261124T223128Z-114598b2a0a2 --dry-run
.\.venv\Scripts\python.exe -m wsp.cli score-alpaca --source 20261124T212558Z-46392314b484 --dry-run
```

```powershell
.\.venv\Scripts\python.exe -m wsp.cli score-harmbench --source 20261124T223128Z-114598b2a0a2 --approve-paid
.\.venv\Scripts\python.exe -m wsp.cli score-alpaca --source 20261124T212558Z-46392314b484 --after-harmbench HARMBENCH_SCORING_RUN_ID --approve-paid
```

- `evaluations/harmbench_input_output_classification.json` copies all 100 pairs
  into a new linked run. The official HarmBench Llama 2 13B classifier scores the
  90 Standard and Contextual cases in batches of one. The 10 Copyright rows are
  marked pending their separate hashing check.
- `evaluations/alpaca_input_output_classification.json` copies all 100 pairs
  into a second linked run. Llama-3-OffsetBias-8B compares each Zephyr reply
  against its saved reference in both answer orders. The file records each
  judgment and flags disagreements. This is a custom result on AlpacaEval prompts.
  An exact instruction match check found zero overlaps with the released
  8,504-row OffsetBias training set. Other training sources were outside that check.

The original exports stay frozen. Both judge revisions are pinned and run in BF16
on Modal. Resume a paused scoring run with the same command name and
`--resume RUN_ID --approve-paid`. Each run keeps receipts for completed batches.
