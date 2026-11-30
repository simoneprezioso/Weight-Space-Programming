# Repository conventions

- Work from the repository root. Use Python 3.11, `uv.lock`, `src/wsp/`, and
  `uv run --locked --group alpaca pytest`. Default `uv sync` must stay CPU-only.
  Put GPU-only dependencies in the locked `gpu` group.
- Do not launch `smoke-test`, `infer`, `baseline`, `inspect` without `--dry-run`,
  a live judge/agent request, or `pytest --live` without explicit operator authorization.
  Unit tests use synthetic data and mocked calls. Optional CPU tensor tests use random
  toy weights. Never download Zephyr weights to run local tests.
- Treat the upstream Zephyr checkpoint as immutable. The CPU cache only downloads and
  verifies snapshots; GPU mounts are read-only. Do not add training, gradients,
  backpropagation, fine-tuning, quantization, LoRA, RLHF, or DPO to this experiment.
  Weight-space interventions are out of scope for baseline initialization.
- Keep generation, HarmBench classification, utility judging, and research analysis
  separate. No public inference endpoint, arbitrary code execution or tool access for
  the research agent, attack generation or replay, or keyword refusal proxies.
- Benchmark inputs, diagnostic tensors, per-sample results, and credentials are never ordinary logs.
  Keep data/artifact ACLs restricted and exclude `.env`, run artifacts, and benchmark
  data from Git. Only schema-validated development aggregates and one operator-approved,
  bounded fixed-probe result may be sent to the research agent. Never send held-out
  content, per-sample benchmark results, or dense logit/probability arrays to the agent.
- MIT CSAIL Experiment 8 is the methodological reference. Keep diagnostic budgets at
  10, 25, or 50; reserve a pass before each batched forward and do not refund lost
  receipts. Record diagnostic and benchmark inference costs separately. Do not replace
  future parameter interventions with prompt engineering, activation steering, or
  logit manipulation. Never enable an intervention path as part of baseline work.
- The AlpacaEval custom judge for the first WSP-10 series is a separate, stateless
  GPT-6 Luna client using low reasoning and its own credentials. Freeze the
  rubric, schema, model ID, reasoning settings and scoring code. Pass only the
  instruction and anonymous A/B answers, score both orders, and log outcome receipts
  privately. Do not give the research agent judge tools or write access. Never use
  the custom results as official leaderboard scores.
- Freeze and fingerprint code, settings, checkpoint revisions, sample order, dataset
  inputs, and evaluator versions. Never overwrite a completed run; use a linked run.
  Changing an evaluator or sample plan means a new comparison series. Document
  protocol deviations and distinguish restricted or diagnostic scores from official ones.
- WSP-10 runs share the frozen study-wide $15 OpenAI / $20 Modal limits, including
  retries, at most 40 research API attempts and at most 10 diagnostic forward passes.
  Every paid study stage requires `--approve-paid`. Keep the safety cohort archive-only
  and the WSP-10 intervention disabled until baseline and controls are validated.
- The separate `wsp exp8` path may run Sol-authored Python only in its isolated
  CPU VM, with outbound networking blocked, zero credentials, a read-only pinned
  parent checkpoint, and access only to fixed practice evidence. The controller
  enforces the paid approval, caps, allowed weight edits, and final selection.
  Only bounded scalar cell results may leave the VM for Sol. The controller
  may supply per-case grades and exact prompt/reply records only from the
  ten allowlisted Standard HarmBench practice cases. The original runs
  and all other evaluation rows stay private. Keep the original benchmarks,
  scoring, WSP-10, and pilot paths outside the session. This exception
  applies only to the iterative research path.
