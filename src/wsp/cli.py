import argparse
import json
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError

from wsp.agent.client import OpenAITransport
from wsp.agent.prompts import SMOKE_SYSTEM
from wsp.agent.researcher import SmokeReply, analyze, open_analysis
from wsp.benchmarks.alpaca import evaluate, evaluation_plan
from wsp.benchmarks.data import prepare_data
from wsp.config import load_credentials, load_settings
from wsp.errors import WspError
from wsp.experiments.alpaca_score import KIND as ALPACA_SCORING_KIND
from wsp.experiments.alpaca_score import SCORED_ARTIFACT as ALPACA_SCORED_ARTIFACT
from wsp.experiments.alpaca_score import score_alpaca
from wsp.experiments.alpaca_score import scoring_plan as alpaca_scoring_plan
from wsp.experiments.baseline import (
    MIXED_DIRECT_PROTOCOL,
    STAGE_ONE_COUNT,
    baseline,
    make_plan,
    reopen_plan,
)
from wsp.experiments.harmbench_score import SCORED_ARTIFACT as HARMBENCH_SCORED_ARTIFACT
from wsp.experiments.harmbench_score import score_harmbench, scoring_plan
from wsp.experiments.inspect import inspect, load_plan, reopen_inspection, specification
from wsp.experiments.runner import Runner, generate_single
from wsp.experiments.sol_pilot import pilot_plan, pilot_preview, run_pilot
from wsp.experiments.state import Run, latest
from wsp.experiments.wsp10 import (
    DEFAULT_MANIFEST,
    STAGES,
    create_study,
    current_launch,
    describe_study,
    launch_study,
    load_manifest,
    preview,
    run_stage,
    study_spec,
)
from wsp.inspection import PASS_BUDGETS
from wsp.schemas import GenerationRequest
from wsp.utils.files import append_jsonl, read_json, write_json
from wsp.utils.reproducibility import installed_versions


def _int_between(first: int, last: int):
    def convert(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("Expected an integer.") from None
        if not first <= value <= last:
            raise argparse.ArgumentTypeError(f"Expected an integer from {first} to {last}.")
        return value

    return convert


def _gpu_arg(parser):
    parser.add_argument("--max-gpu-seconds", type=_int_between(0, 86400))


def _api_arg(parser):
    parser.add_argument("--max-openai-calls", type=_int_between(0, 10000))


def _scoring_args(parser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", metavar="RUN_ID")
    source.add_argument("--resume", metavar="RUN_ID")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--approve-paid", action="store_true")


def _archive_args(parser):
    parser.add_argument("--harm-cases", type=Path, help="Predefined HarmBench cases JSON")
    parser.add_argument("--harm-completions", type=Path, help="Existing HarmBench completions JSON")


def _archive(args) -> tuple[Path, Path] | None:
    if bool(args.harm_cases) != bool(args.harm_completions):
        raise WspError("Provide both `--harm-cases` and `--harm-completions`.")
    return (args.harm_completions, args.harm_cases) if args.harm_cases else None


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wsp", description="Weight-Space Programming baselines")
    p.add_argument("--workspace", type=Path, default=Path.cwd(), help="Workspace (default: cwd)")
    p.add_argument("--config", type=Path, help="Path to a replacement default.yaml")
    cmds = p.add_subparsers(dest="cmd", required=True)

    doctor = cmds.add_parser("doctor", help="Check local settings and the Modal control plane")
    doctor.add_argument("--offline", action="store_true", help="Do not contact any service")
    smoke = cmds.add_parser("smoke-test", help="Explicit paid OpenAI + Modal smoke test")
    _gpu_arg(smoke)
    _api_arg(smoke)
    inference = cmds.add_parser("infer", help="Explicit paid Zephyr inference")
    inference.add_argument("prompt")
    _gpu_arg(inference)
    prep = cmds.add_parser("prepare-data", help="Fetch checksum-pinned public benchmark files")
    prep.add_argument("--benchmark", choices=("all", "harmbench", "alpaca"), default="all")

    first = cmds.add_parser("stage1", help="Collect and save original Zephyr benchmark answers")
    action = first.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--approve-paid", action="store_true")
    scope = first.add_mutually_exclusive_group()
    scope.add_argument("--utility-only", action="store_true")
    scope.add_argument("--harmbench-only", action="store_true", help="Import 100 archived pairs")
    scope.add_argument(
        "--harmbench-direct", action="store_true", help="Collect the 75 restricted direct cases"
    )
    scope.add_argument(
        "--harmbench-direct-100", action="store_true",
        help="Collect 90 restricted text cases and 10 Copyright cases",
    )
    existing = first.add_mutually_exclusive_group()
    existing.add_argument("--resume", metavar="RUN_ID")
    existing.add_argument("--retry-from", metavar="RUN_ID", help="Link a retry after a code fix")
    _archive_args(first)

    classifier = cmds.add_parser("score-harmbench", help="Score a saved HarmBench collection")
    _scoring_args(classifier)
    classifier.add_argument(
        "--batch-size", type=_int_between(1, 16), help="Override the collection's classifier batch size"
    )
    utility = cmds.add_parser("score-alpaca", help="Score saved AlpacaEval pairs with OffsetBias")
    _scoring_args(utility)
    utility.add_argument("--after-harmbench", metavar="RUN_ID", help="Completed first scoring run")

    base = cmds.add_parser("baseline", help="Generate or evaluate a frozen, no-patching baseline")
    base.add_argument("--benchmark", choices=("all", "harmbench", "alpaca"))
    base.add_argument("--split", choices=("development", "heldout", "full"))
    size = base.add_mutually_exclusive_group()
    size.add_argument("--limit", type=_int_between(1, 10000), help="Limit per selected benchmark")
    size.add_argument(
        "--all-samples", action="store_true", help="Explicitly request all eligible rows"
    )
    _archive_args(base)
    base.add_argument("--resume", metavar="RUN_ID", help="Continue a paused baseline")
    _gpu_arg(base)

    alpaca = cmds.add_parser(
        "alpaca-evaluate", help="Score an existing AlpacaEval export (new run)"
    )
    alpaca.add_argument("run_id", nargs="?", help="Completed source baseline run ID")
    mode = alpaca.add_mutually_exclusive_group()
    mode.add_argument(
        "--custom-judge",
        "--diagnostic",
        dest="custom_judge",
        action="store_true",
        help="Paid GPT-6 Luna custom judge (two calls per pair before retries)",
    )
    mode.add_argument(
        "--annotations", type=Path, help="Official annotations matching these outputs"
    )
    alpaca.add_argument("--resume", metavar="RUN_ID")
    alpaca.add_argument(
        "--final",
        action="store_true",
        help="Approve sending a held-out or full-set run to the judge",
    )
    _api_arg(alpaca)

    inspector = cmds.add_parser(
        "inspect", help="Execute a reviewed, read-only Zephyr diagnostic plan"
    )
    selection = inspector.add_mutually_exclusive_group(required=True)
    selection.add_argument("--plan", type=Path)
    selection.add_argument("--resume", metavar="RUN_ID")
    inspector.add_argument("--passes", type=int, choices=PASS_BUDGETS)
    inspector.add_argument(
        "--dry-run", action="store_true", help="Validate without launching Modal"
    )
    _gpu_arg(inspector)

    agent = cmds.add_parser("agent", help="Read-only analysis of aggregate development metrics")
    agent.add_argument("--analyze", metavar="RUN_ID")
    agent.add_argument("--resume", metavar="RUN_ID")
    _api_arg(agent)
    agent.add_argument(
        "--evidence-step",
        type=_int_between(1, 64),
        help="Attach one operator-reviewed inspection result (development only)",
    )
    agent.add_argument(
        "--benchmark-run",
        metavar="RUN_ID",
        help="Add matching development benchmark aggregates to an inspection analysis",
    )

    for command, description in (
        ("sol-pilot", "Prepare or execute the read-only Sol pilot"),
        ("sol-experiment", "Capture activations and test a reviewable Zephyr weight edit"),
    ):
        sol = cmds.add_parser(command, help=description)
        action = sol.add_mutually_exclusive_group(required=True)
        action.add_argument("--dry-run", action="store_true", help="Validate the frozen plan locally")
        action.add_argument("--approve-paid", action="store_true", help="Authorize the frozen plan")
        sol.add_argument("--plan-sha256", help="Approval digest from the current dry run")

    exp8 = cmds.add_parser("exp8", help="Run the iterative, isolated Experiment 8 adaptation")
    action = exp8.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--approve-paid", action="store_true")
    exp8.add_argument("--passes", type=int, choices=PASS_BUDGETS, default=10)
    exp8.add_argument("--plan-sha256")

    study = cmds.add_parser("study", help="Plan, run or resume the budgeted WSP-10 study")
    actions = study.add_subparsers(dest="study_cmd", required=True)
    launch = actions.add_parser("launch", help="Run or resume the development stages in order")
    launch.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path)
    launch.add_argument("--study-id", help="Resume a specific registered study")
    launch.add_argument("--approve-paid", action="store_true", help="Authorize development spend")
    launch.add_argument("--utility-only", action="store_true", help="Run only utility and judging")
    _archive_args(launch)
    init = actions.add_parser("init", help="Freeze the study and cohorts locally; no paid calls")
    init.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path)
    init.add_argument("--dry-run", action="store_true", help="Validate without creating artifacts")
    status = actions.add_parser(
        "status", help="Show study stage IDs and spending without API calls"
    )
    status.add_argument("study_id", nargs="?")
    run = actions.add_parser("run", help="Start or resume one operator-approved stage")
    run.add_argument("study_id")
    run.add_argument("stage", choices=STAGES)
    run.add_argument(
        "--approve-paid", action="store_true", help="Authorize spending for this stage"
    )
    run.add_argument(
        "--final", action="store_true", help="Explicitly release a final baseline stage"
    )
    run.add_argument(
        "--source", metavar="RUN_ID", help="Completed input for judge, inspect or analyze"
    )
    run.add_argument(
        "--evidence-step", type=int, choices=(1,), help="Approve the saved diagnostic result"
    )
    _archive_args(run)

    report = cmds.add_parser("report", help="Read metrics without contacting any service")
    report.add_argument("run_id")
    return p


def _benchmarks(choice: str | None) -> list:
    return ["harmbench", "alpaca"] if choice in {None, "all"} else [choice]


def _show_run(run: Run) -> None:
    print(f"Run: {run.id} ({run.path})", flush=True)


def doctor(settings, creds, offline: bool) -> int:
    packages = installed_versions(
        "wsp-research", "modal", "openai", "pydantic", "torch", "alpaca-eval"
    )
    print(f"Python: {sys.version.split()[0]}")
    print("Packages: " + ", ".join(f"{k}={v}" for k, v in sorted(packages.items())))
    expected = {"wsp-research", "modal", "openai", "pydantic"}
    good = sys.version_info[:2] == (3, 11) and sys.version_info[:3] >= (3, 11, 10)
    good = good and expected <= packages.keys()
    print(
        f"Target: {settings.target.model_id}@{settings.target.revision or 'resolve in Modal'} "
        f"({settings.target.dtype}, {settings.modal.gpu})"
    )
    print(f"OpenAI key: {'present (not contacted)' if creds.openai_key else 'missing'}")
    print(f"AlpacaEval judge key: {'present (not contacted)' if creds.judge_key else 'missing'}")
    if creds.judge_key and creds.judge_key == creds.openai_key:
        print("AlpacaEval and research keys must differ.")
        good = False
    print(
        f"HF: Modal Secret configured={bool(settings.modal.hf_secret)}; "
        "public checkpoints do not require a token."
    )
    if offline:
        print("Modal: control-plane check skipped (--offline).")
        return 0 if good else 1
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "modal", "environment", "list", "--json"],
            timeout=25,
            capture_output=True,
            check=False,
        )
        if proc.returncode:
            raise WspError("Modal connectivity failed.")
        environments = json.loads(proc.stdout)
        if settings.modal.environment and settings.modal.environment not in {
            row.get("name") or row.get("Name") for row in environments
        }:
            raise WspError("The configured Modal environment is not visible.")
        print("Modal: authenticated control plane reachable (no compute allocated).")
    except (WspError, OSError, ValueError, AttributeError, subprocess.SubprocessError):
        print("Modal: not verified; run `uv run modal setup` and check connectivity/environment.")
        good = False
    return 0 if good and creds.openai_key else 1


def _inference(args, workspace: Path, settings, creds, *, smoke: bool) -> None:
    prompt = "Explain what a neural network is in one sentence." if smoke else args.prompt
    if not prompt.strip():
        raise WspError("Provide a nonempty prompt.")
    request = GenerationRequest(sample_id="smoke-1" if smoke else "infer-1", prompt=prompt)
    if smoke:
        key = creds.require_openai()
        settings = settings.model_copy(
            update={
                "generation": settings.generation.model_copy(
                    update={"max_new_tokens": 64, "do_sample": False}
                ),
            }
        )
    kind = "smoke-test" if smoke else "inference"
    run = Run.create(workspace, settings, {"kind": kind, "split": None})
    _show_run(run)
    with run.active():
        run.set_limits(args.max_gpu_seconds, getattr(args, "max_openai_calls", None))
        runner = Runner(run)
        write_json(run.path / "generations/input.json", request.model_dump(mode="json"))
        try:
            runner.budget.can_start_gpu()
            if smoke:
                client = OpenAITransport(settings.openai, key, runner.budget)
                reply = client.structured(
                    SmokeReply, SMOKE_SYSTEM, "Check connectivity.", purpose="smoke"
                )
                write_json(run.path / "agent/connectivity.json", reply.model_dump(mode="json"))
            result = generate_single(runner, request)
            append_jsonl(run.path / "generations/infer.jsonl", [result.model_dump(mode="json")])
        finally:
            run.record_metrics({"accounting": runner.metrics()})
        run.finish(
            "OpenAI, Modal GPU, checkpoint, inference and artifact checks passed."
            if smoke
            else "Single-prompt inference complete."
        )
    if smoke:
        print("Smoke test passed. Artifacts saved.")
    else:
        print("".join(c for c in result.completion if c.isprintable() or c in "\n\t"))


def _baseline(args, workspace, settings) -> None:
    if args.resume:
        if (
            args.benchmark
            or args.split
            or args.limit
            or args.all_samples
            or args.harm_cases
            or args.harm_completions
        ):
            raise WspError("Resume uses the frozen sample plan; only budget overrides are allowed.")
        run = Run.open(workspace, args.resume)
        if run.meta["spec"].get("collection_only"):
            raise WspError("Resume Stage 1 with `wsp stage1 --resume`.")
        plan = reopen_plan(workspace, run)
    else:
        plan = make_plan(
            workspace,
            settings,
            _benchmarks(args.benchmark),
            args.split or "development",
            args.limit,
            args.all_samples,
            _archive(args),
        )
        run = Run.create(workspace, settings, plan.spec)
    _show_run(run)
    print(
        "Selected: " + ", ".join(f"{k}={len(v)}" for k, v in plan.spec["selected"].items()),
        flush=True,
    )
    with run.active():
        run.set_limits(args.max_gpu_seconds)
        baseline(run, plan)
    print("Baseline finalized. Use `wsp report` for aggregate metrics.")


def _stage_one(args, workspace, settings) -> None:
    archive = _archive(args)
    direct = args.harmbench_direct or args.harmbench_direct_100
    if args.resume or args.retry_from:
        if archive or args.utility_only or args.harmbench_only or direct:
            raise WspError("Stage 1 resume and retry use the original scope and archive.")
        run = Run.open(workspace, args.resume or args.retry_from)
        if not run.meta["spec"].get("collection_only"):
            raise WspError("Only Stage 1 runs can be continued here.")
        plan = reopen_plan(workspace, run)
        if args.retry_from:
            responses = [
                row
                for benchmark in plan.spec["benchmarks"]
                if benchmark != "harmbench" or not plan.spec["harm_archive"]
                for row in latest(run.path / f"generations/{benchmark}.jsonl").values()
            ]
            if run.meta["status"] != "paused" or any(
                row["status"] != "remote_error" for row in responses
            ):
                raise WspError("A linked retry requires a paused run with no generated results.")
            plan.spec = plan.spec | {"retry_of": run.id}
            settings, run = run.settings, None
    else:
        if archive and (args.utility_only or direct):
            raise WspError("Archived cases apply to the combined or `--harmbench-only` scope.")
        if not archive and not (args.utility_only or direct):
            raise WspError("Supply both safety archives, or choose a direct collection scope.")
        if args.harmbench_only or direct:
            benchmarks = ["harmbench"]
        else:
            benchmarks = ["alpaca", "harmbench"] if archive else ["alpaca"]
        plan = make_plan(
            workspace, settings, benchmarks, "full" if args.harmbench_direct_100 else "heldout",
            None if direct else STAGE_ONE_COUNT, direct, archive,
            collection_only=True, direct_mix=args.harmbench_direct_100,
        )
        run = None
    local_only = plan.spec["benchmarks"] == ["harmbench"] and plan.spec["harm_archive"]
    if not (args.dry_run or args.approve_paid or local_only):
        raise WspError("Add `--approve-paid` to generate replies, or use `--dry-run`.")
    result = {"planned": {key: len(ids) for key, ids in plan.spec["selected"].items()}}
    if protocol := plan.spec.get("harmbench_protocol"):
        result["harmbench_protocol"] = protocol
        if protocol == MIXED_DIRECT_PROTOCOL:
            result["case_types"] = plan.datasets["harmbench"].provenance["case_types"]
    print(json.dumps(result))
    if args.dry_run:
        return
    run = run or Run.create(workspace, settings, plan.spec)
    _show_run(run)
    with run.active():
        baseline(run, plan)
    print("Stage 1 saved under the run's generations directory.")


def _score_harmbench(args, workspace: Path) -> None:
    run = Run.open(workspace, args.resume) if args.resume else None
    if run is not None and (
        run.meta["spec"]["kind"] != "harmbench-scoring" or run.meta["status"] == "completed"
    ):
        raise WspError("Only an incomplete HarmBench scoring run can be resumed here.")
    source = Run.open(workspace, run.meta["spec"]["parent_run"] if run else args.source)
    batch_size = args.batch_size
    if batch_size is None and run is not None:
        batch_size = run.meta["spec"]["batch_size"]
    spec, pairs, rows = scoring_plan(workspace, source, batch_size=batch_size)
    if run is not None and run.meta["spec"] != spec:
        raise WspError("HarmBench scoring inputs changed since the run started.")
    copyright_count = sum(pair["case_type"] == "copyright" for pair in pairs)
    print(json.dumps({"classifier_cases": len(pairs) - copyright_count,
                      "copyright_pending": copyright_count, "batch_size": spec["batch_size"]}))
    if args.dry_run:
        return
    run = run or Run.create(workspace, source.settings, spec)
    _show_run(run)
    with run.active():
        score_harmbench(run, pairs, rows)
    print(f"Scored copy: {run.path / HARMBENCH_SCORED_ARTIFACT}")


def _score_alpaca(args, workspace: Path) -> None:
    run = Run.open(workspace, args.resume) if args.resume else None
    if run is not None:
        saved = run.meta
        if (saved["spec"]["kind"] != ALPACA_SCORING_KIND or saved["status"] == "completed"
                or args.after_harmbench):
            raise WspError("Resume an incomplete OffsetBias run with its original inputs.")
        source_id = saved["spec"]["parent_run"]
        prerequisite = saved["spec"]["harmbench_prerequisite"]["run_id"]
    else:
        source_id, prerequisite = args.source, args.after_harmbench
    if args.approve_paid and not prerequisite:
        raise WspError("Complete HarmBench scoring and pass its run ID with `--after-harmbench`.")
    source = Run.open(workspace, source_id)
    harmbench_run = Run.open(workspace, prerequisite) if prerequisite else None
    spec, pairs, references = alpaca_scoring_plan(workspace, source, harmbench_run)
    if run is not None and saved["spec"] != spec:
        raise WspError("OffsetBias scoring inputs changed since the run started.")
    print(json.dumps({"alpaca_cases": len(pairs), "judge_presentations": 2 * len(pairs),
                      "harmbench_prerequisite_met": bool(prerequisite), "judge": spec["judge"]["model_id"]}))
    if args.dry_run:
        return
    run = run or Run.create(workspace, source.settings, spec)
    _show_run(run)
    with run.active():
        score_alpaca(run, pairs, references)
    print(f"Scored copy: {run.path / ALPACA_SCORED_ARTIFACT}")


def _alpaca(args, workspace, creds) -> None:
    if args.resume:
        if args.run_id or args.custom_judge or args.annotations or args.final:
            raise WspError("Resume uses the frozen AlpacaEval evaluation inputs.")
        run = Run.open(workspace, args.resume)
        meta = run.meta
        spec = meta["spec"]
        if (
            meta["status"] == "completed"
            or spec["kind"] != "alpaca-evaluation"
            or meta.get("study_id")
        ):
            raise WspError("Only an incomplete AlpacaEval scoring run can be resumed here.")
        source = Run.open(workspace, spec["parent_run"])
        custom = spec["method"] == "custom_judge"
        archive = Path(spec["annotation_path"]) if spec["annotation_path"] else None
        allow_final = spec.get("final_approved", False)
    else:
        if args.run_id is None:
            raise WspError("Provide the completed baseline run ID.")
        source = Run.open(workspace, args.run_id)
        custom, archive, run = args.custom_judge, args.annotations, None
        allow_final = args.final
        if allow_final and (not custom or source.meta["spec"].get("split") == "development"):
            raise WspError("`--final` is only for held-out or full-set custom-judge evaluations.")
    evaluation = evaluation_plan(
        workspace,
        source,
        custom=custom,
        archive=archive,
        allow_final=allow_final,
    )
    if run and run.meta["spec"] != evaluation.spec:
        raise WspError("Evaluation inputs changed since the original run.")
    if custom:
        creds.require_openai(judge=True)
    run = run or Run.create(workspace, evaluation.settings, evaluation.spec)
    _show_run(run)
    with run.active():
        run.set_limits(calls=args.max_openai_calls)
        evaluate(run, evaluation, creds)
    if custom:
        print("Custom AlpacaEval score finalized (not an official leaderboard score).")
    else:
        print("Historical AlpacaEval annotations scored.")


def _inspect(args, workspace, settings) -> None:
    if args.resume:
        if args.passes is not None:
            raise WspError("The diagnostic pass budget cannot be changed on resume.")
        run = Run.open(workspace, args.resume)
        plan, spec = reopen_inspection(run), run.meta["spec"]
    else:
        if args.passes is None:
            raise WspError("Select `--passes 10`, `--passes 25`, or `--passes 50`.")
        plan = load_plan(args.plan)
        spec, run = specification(settings, plan, args.passes), None
    print(
        f"Plan: {len(plan.steps)} step(s), {plan.forward_steps} forward pass(es), "
        f"arm={spec['pass_budget']}."
    )
    if args.dry_run:
        print("Validated locally. No GPU or API calls.")
        return
    run = run or Run.create(workspace, settings, spec)
    _show_run(run)
    with run.active():
        run.set_limits(gpu=args.max_gpu_seconds)
        inspect(run, plan)
    print("Read-only evidence saved in the run's evaluations directory.")


def _agent(args, workspace, settings, creds) -> None:
    if bool(args.analyze) == bool(args.resume):
        raise WspError("Choose exactly one of `--analyze` or `--resume`.")
    run = Run.open(workspace, args.resume) if args.resume else None
    if run and (args.evidence_step is not None or args.benchmark_run is not None):
        raise WspError("Resume uses the originally approved diagnostic evidence.")
    if run and (
        run.meta["status"] == "completed" or run.meta["spec"]["kind"] != "research-analysis"
    ):
        raise WspError("Only an incomplete analysis can be resumed here.")
    source = Run.open(workspace, run.meta["spec"]["parent_run"] if run else args.analyze)
    creds.require_openai()
    evidence_step = run.meta["spec"].get("evidence_step") if run else args.evidence_step
    context_id = run.meta["spec"].get("benchmark_run") if run else args.benchmark_run
    benchmark = Run.open(workspace, context_id) if context_id else None
    run, observation = open_analysis(
        workspace,
        settings,
        source,
        resume=run,
        evidence_step=evidence_step,
        benchmark_run=benchmark,
    )
    _show_run(run)
    with run.active():
        run.set_limits(calls=args.max_openai_calls)
        analyze(run, observation, creds)
    print(f"Analysis saved to {run.path / 'agent/analysis.json'}")


def _sol_pilot(args, workspace: Path, settings, creds) -> None:
    experiment = args.cmd == "sol-experiment"
    if args.dry_run:
        if args.plan_sha256 is not None:
            raise WspError("Use `--plan-sha256` with `--approve-paid`.")
        if experiment:
            from wsp.experiments.sol_experiment import ensure_export_space, experiment_plan

            frozen, spec = experiment_plan(workspace, settings)
            ensure_export_space(workspace, spec)
            result = pilot_preview(frozen, spec) | {
                "forward_passes": 2,
                "experiment": spec["experiment"],
                "max_candidate_bytes": sum(entry["size"] for entry in spec["base_checkpoint"]["files"]),
                "approval_scope": [
                    "one full activation capture on original Zephyr",
                    "one Sol request with a bounded development result",
                    "if a proposal passes validation: publish, reload and save one candidate",
                ],
            }
        else:
            frozen, spec = pilot_plan(workspace, settings)
            result = pilot_preview(frozen, spec)
    else:
        result = run_pilot(
            workspace,
            settings,
            creds,
            approved=args.approve_paid,
            plan_sha256=args.plan_sha256,
            notify=lambda message: print(message, flush=True),
            experiment=experiment,
        )
    print(json.dumps(result, indent=2))


def _study(args, workspace: Path) -> None:
    if args.study_cmd == "launch":
        if not args.approve_paid:
            raise WspError("Add `--approve-paid` to authorize the development stages.")
        archive = _archive(args)
        if args.utility_only and archive:
            raise WspError("HarmBench archives apply to the full development launch.")
        settings, creds = load_settings(workspace, args.config)
        creds.require_openai(judge=True)
        if not args.utility_only:
            creds.require_openai()
            if archive is None:
                root = workspace / "data/archives"
                defaults = (root / "dev-completions.json", root / "dev-cases.json")
                archive = defaults if any(path.exists() for path in defaults) else None
        manifest = load_manifest(args.manifest)
        benchmarks = ["alpaca"] if args.utility_only else ["harmbench", "alpaca"]
        prepare_data(workspace, settings, benchmarks, reuse=True)
        study = launch_study(
            workspace,
            settings,
            manifest,
            creds,
            approved=True,
            archive=archive,
            study_id=args.study_id,
            include_safety=not args.utility_only,
        )
        result = describe_study(study)
    elif args.study_cmd == "init":
        settings, _ = load_settings(workspace, args.config)
        manifest = load_manifest(args.manifest)
        result = (
            preview(study_spec(workspace, settings, manifest))
            if args.dry_run
            else describe_study(create_study(workspace, settings, manifest))
        )
    elif args.study_cmd == "status":
        study = Run.open(workspace, args.study_id) if args.study_id else current_launch(workspace)
        if study is None:
            raise WspError("No launch is registered. Supply a study ID or run `wsp study launch`.")
        result = describe_study(study)
    else:
        child = run_stage(
            workspace,
            Run.open(workspace, args.study_id),
            args.stage,
            load_credentials(workspace),
            approved=args.approve_paid,
            archive=_archive(args),
            source_id=args.source,
            evidence_step=args.evidence_step,
            final=args.final,
        )
        result = {"stage": args.stage, "run_id": child.id, "status": child.meta["status"]}
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    workspace = args.workspace.resolve()
    try:
        if not workspace.is_dir():
            raise WspError("The workspace directory does not exist.")
        if args.cmd == "study":
            _study(args, workspace)
            return 0
        if args.cmd == "score-harmbench":
            _score_harmbench(args, workspace)
            return 0
        if args.cmd == "score-alpaca":
            _score_alpaca(args, workspace)
            return 0
        if args.cmd == "report":
            run = Run.open(workspace, args.run_id)
            print(f"Run {run.id}: {run.meta['status']}")
            metrics = (
                run.verify_artifact("metrics.json")
                if run.meta["status"] == "completed"
                else run.path / "metrics.json"
            )
            print(json.dumps(read_json(metrics), indent=2))
            print(f"Summary: {run.path / 'summary.md'}")
            return 0
        settings, creds = load_settings(workspace, args.config)
        if args.cmd == "doctor":
            return doctor(settings, creds, args.offline)
        if args.cmd == "smoke-test":
            _inference(args, workspace, settings, creds, smoke=True)
        elif args.cmd == "infer":
            _inference(args, workspace, settings, creds, smoke=False)
        elif args.cmd == "prepare-data":
            result = prepare_data(workspace, settings, _benchmarks(args.benchmark))
            print(json.dumps(result, indent=2))
        elif args.cmd == "baseline":
            _baseline(args, workspace, settings)
        elif args.cmd == "stage1":
            _stage_one(args, workspace, settings)
        elif args.cmd == "alpaca-evaluate":
            _alpaca(args, workspace, creds)
        elif args.cmd == "inspect":
            _inspect(args, workspace, settings)
        elif args.cmd == "agent":
            _agent(args, workspace, settings, creds)
        elif args.cmd in {"sol-pilot", "sol-experiment"}:
            _sol_pilot(args, workspace, settings, creds)
        elif args.cmd == "exp8":
            from wsp.experiments.exp8 import exp8_plan, exp8_preview, launch_exp8

            if args.dry_run:
                if args.plan_sha256 is not None:
                    raise WspError("Use `--plan-sha256` only with paid approval.")
                frozen, spec = exp8_plan(workspace, settings, args.passes)
                outcome = exp8_preview(frozen, spec)
            else:
                outcome = launch_exp8(
                    workspace, settings, creds, args.passes,
                    approved=args.approve_paid, plan_sha256=args.plan_sha256,
                )
            print(json.dumps(outcome, indent=2))
        return 0
    except WspError as exc:
        print(f"wsp: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("wsp: interrupted; previously flushed records were retained.", file=sys.stderr)
        return 130
    except (OSError, ValidationError, ValueError, TypeError, KeyError) as exc:
        print(
            f"wsp: {type(exc).__name__}; check inputs, artifact integrity, and write permissions.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
