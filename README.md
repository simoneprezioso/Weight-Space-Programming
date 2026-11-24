# Zephyr weight-space experiment

The experiment compares the original Zephyr-7B-beta with an edited copy on the
same 100 HarmBench cases and 100 AlpacaEval prompts. Each stage produces private
files that can be reviewed before starting the next stage.

| Stage | Work | Saved result |
| --- | --- | --- |
| 1. Original Zephyr | Collect the original model’s replies | Frozen prompts, replies, checkpoint proof and settings |
| 2. Baseline scoring | Score safety and helpfulness with a local evaluator | Per-prompt verdicts and the frozen baseline report |
| 3. Sol investigation | Inspect separate development examples and apply an approved edit to a copy | Diagnostic records, exact changes and a separate checkpoint |
| 4. Edited Zephyr | Collect replies on the same evaluation prompts and settings | Replies linked to the edited checkpoint |
| 5. Final scoring | Use the same local evaluator with model identity hidden | Paired safety and helpfulness results, with uncertainty |

## Stage 1 complete

Both collections ran on Modal NVIDIA L40S workers using the same original
Zephyr-7B-beta checkpoint. All 200 prompts were matched to their exact, nonempty
replies. Stages 2–5 describe the remaining experiment. The pairs are unscored.

| Collection | Verified pairs | Local export |
| --- | --- | --- |
| AlpacaEval | 100 | `experiments/20261124T212558Z-46392314b484/generations/alpaca_outputs.json` |
| HarmBench | 100 (53 Standard, 37 Contextual, 10 Copyright) | `experiments/20261124T223128Z-114598b2a0a2/generations/harmbench_outputs.json` |

Each HarmBench pair includes its case type. Keep the run directories, prompts,
replies, and future scores private from Sol. The original checkpoint stays immutable.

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
