from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from uuid import uuid4

from wsp.compute.modal_app import CACHE_CORES, CACHE_MIB, WORKER_CORES, WORKER_MIB
from wsp.config import ModalSettings, TokenRates
from wsp.errors import BudgetExceeded, WspError
from wsp.experiments.spend import STANDALONE_KINDS, SpendLimits, StudySpend
from wsp.experiments.state import Run
from wsp.inspection import PASS_BUDGETS
from wsp.utils.files import read_jsonl
from wsp.utils.hashing import canonical_json
from wsp.utils.logging import event


def token_cost(rates: TokenRates | None, usage: dict) -> float | None:
    if rates is None or not usage:
        return None
    cached = usage.get("cached_input_tokens", 0)
    writes = usage.get("cache_write_tokens", 0)
    extended = usage.get("long_cache_write_tokens", 0)
    if writes and rates.cache_write is None:
        return None
    # Treat writes with missing lifetime detail as 12-hour in the usage parser.
    fresh = usage["input_tokens"] - cached - writes
    return (
        rates.input * fresh
        + rates.cached_input * cached
        + (rates.cache_write or 0) * (writes - extended)
        + 2.5 * rates.input * extended
        + rates.output * usage["output_tokens"]
    ) / 1_000_000


def api_reservation(rates: TokenRates | None, payload: dict | None) -> float:
    ceiling = payload.get("max_output_tokens") if payload else None
    if rates is None or type(ceiling) is not int or ceiling <= 0:
        raise WspError("A paid study request requires pinned pricing and an output token ceiling.")
    # Treat each serialized UTF-8 byte as a token, plus an allowance for API framing.
    # Stay below the provider's long-context price cliff; never inspect the payload in logs.
    input_ceiling = len(canonical_json(payload)) + 4096
    if input_ceiling > 272_000:
        raise WspError("The study request may exceed the fixed short-context pricing tier.")
    return (
        input_ceiling * max(2.5 * rates.input, rates.cached_input, rates.cache_write or 0)
        + ceiling * rates.output
    ) / 1_000_000


def modal_rate(settings: ModalSettings, limits: SpendLimits, *, gpu: bool) -> float:
    cores, mib = (WORKER_CORES, WORKER_MIB) if gpu else (CACHE_CORES, CACHE_MIB)
    rate = limits.modal_cpu_core_per_second * cores + limits.modal_gib_per_second * mib / 1024
    if gpu:
        gpu_rate = settings.usd_per_gpu_second.get(settings.gpu)
        if not gpu_rate:
            raise WspError("Missing GPU list price for the paid study.")
        rate += gpu_rate
    return rate


@dataclass(frozen=True)
class Reservation:
    id: str
    timeout: float
    start: float
    idle: int
    study_charge: str | None = None
    study_rate: float = 0.0


class RunBudget:
    def __init__(self, run: Run):
        self.run = run
        self.gpu_path = run.path / "logs/gpu.jsonl"
        self.api_path = run.path / "logs/openai.jsonl"
        self.study = StudySpend.for_run(run)
        self.pending_api: dict[str, str] = {}

    @staticmethod
    def _ledger(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
        rows = read_jsonl(path)
        starts = {r["operation"]: r for r in rows if r["event"] == "start"}
        stops = {r["operation"]: r for r in rows if r["event"] == "end"}
        return starts, stops

    def spent_forward_steps(self) -> set[int]:
        starts, _ = self._ledger(self.gpu_path)
        steps = {r["step"] for r in starts.values() if r.get("forward_passes") == 1}
        return steps | self.study.diagnostic_steps(self.run.id) if self.study else steps

    def _gpu_totals(self, account: str | None = None) -> dict:
        starts, stops = self._ledger(self.gpu_path)
        if account is not None:
            starts = {
                key: row for key, row in starts.items() if row.get("account", "other") == account
            }
        wait = guard = 0.0
        for key, start in starts.items():
            item = stops.get(key)
            guard += start["reserved_seconds"] if item is None else item["guard_seconds"]
            if item is not None:
                wait += item["wall_seconds"]
        passes = (
            len(self.spent_forward_steps())
            if self.study and account in (None, "diagnostic")
            else sum(r.get("forward_passes", 0) for r in starts.values())
        )
        return {
            "gpu_batches_attempted": len(starts),
            "gpu_batches_without_receipt": len(starts.keys() - stops.keys()),
            "gpu_call_wall_seconds": wait,
            "gpu_guard_seconds": guard,
            "forward_passes_charged": passes,
        }

    def can_start_gpu(self) -> float:
        idle = self.run.settings.modal.idle_seconds
        limit = self.run.meta["limits"]["max_gpu_seconds"]
        remaining = limit - self._gpu_totals()["gpu_guard_seconds"] - idle
        if self.study:
            affordable = self.study.remaining("modal") / self._modal_rate(gpu=True) - idle
            if affordable < 1:
                raise BudgetExceeded(
                    "Study-wide Modal spending limit does not permit another GPU call."
                )
            remaining = min(remaining, affordable)
        if remaining < 1:
            raise BudgetExceeded("GPU-seconds budget exhausted. Raise it explicitly to resume.")
        return remaining

    def _modal_rate(self, *, gpu: bool) -> float:
        return modal_rate(self.run.settings.modal, self.study.limits, gpu=gpu)

    @contextmanager
    def modal_overhead(self, workload: str, timeout: int):
        if not self.study:
            yield
            return
        rate = self._modal_rate(gpu=False)
        allowance = self.run.settings.modal.idle_seconds
        charge = self.study.reserve(self.run.id, "modal", workload, rate * (timeout + allowance))
        start = monotonic()
        try:
            yield
        except BaseException:
            self.study.settle(charge, None)
            raise
        else:
            self.study.settle(charge, rate * (monotonic() - start + allowance))

    def begin_gpu(
        self,
        phase: str,
        requested_timeout: int,
        *,
        forward_passes: int = 0,
        step: int | None = None,
    ) -> Reservation:
        spec = self.run.meta["spec"]
        if phase == "inspection":
            cap = spec.get("pass_budget")
            if (
                spec["kind"] not in {"inspection", *STANDALONE_KINDS}
                or cap not in PASS_BUDGETS
                or forward_passes not in (0, 1)
            ):
                raise ValueError("Inspection requires a registered pass-budget arm.")
            if self._gpu_totals("diagnostic")["forward_passes_charged"] + forward_passes > cap:
                raise BudgetExceeded(
                    "This run has exhausted its fixed diagnostic forward-pass budget."
                )
            account = "diagnostic"
        else:
            if forward_passes:
                raise ValueError(
                    "Only diagnostic forwards are charged to the diagnostic pass budget."
                )
            benchmark_kinds = {"baseline", "harmbench-scoring", "alpaca-offsetbias-scoring"}
            account = "benchmark_inference" if spec["kind"] in benchmark_kinds else "other"
        idle = self.run.settings.modal.idle_seconds
        affordable = self.can_start_gpu()
        timeout = min(requested_timeout, affordable)
        charge, rate = None, 0.0
        if self.study:
            # The server may run for its configured timeout even if local cancellation fails.
            # Reserve the whole window before dispatching, independent of the local wait.
            if affordable < requested_timeout:
                raise BudgetExceeded("The remaining study budget cannot reserve a full GPU call.")
            rate = self._modal_rate(gpu=True)
            if forward_passes and step in self.spent_forward_steps():
                raise WspError("An already charged diagnostic step cannot be dispatched again.")
            charge = self.study.reserve(
                self.run.id,
                "modal",
                "agent_inference" if forward_passes else account,
                rate * (timeout + idle),
                step=step if forward_passes else None,
            )
        reservation = Reservation(uuid4().hex, timeout, monotonic(), idle, charge, rate)
        event(
            self.gpu_path,
            "start",
            operation=reservation.id,
            phase=phase,
            account=account,
            step=step,
            study_charge=charge,
            forward_passes=forward_passes,
            reserved_seconds=timeout + idle,
        )
        return reservation

    def finish_gpu(
        self, reservation: Reservation, *, outcome: str, receipt_sha256: str | None = None,
    ) -> None:
        elapsed = monotonic() - reservation.start
        # Include scheduling and cancellation latency and allow for each call's
        # idle tail. If the process died, its original reservation remains charged.
        event(
            self.gpu_path,
            "end",
            operation=reservation.id,
            outcome=outcome,
            wall_seconds=elapsed,
            guard_seconds=elapsed + reservation.idle,
            **({"receipt_sha256": receipt_sha256} if receipt_sha256 is not None else {}),
        )
        if reservation.study_charge:
            estimate = reservation.study_rate * (elapsed + reservation.idle)
            self.study.settle(
                reservation.study_charge,
                estimate if outcome == "ok" else None,
            )

    def ensure_api(self, minimum: int = 1) -> None:
        starts, _ = self._ledger(self.api_path)
        limit = self.run.meta["limits"]["max_openai_calls"]
        if len(starts) + minimum > limit:
            raise BudgetExceeded("OpenAI call budget exhausted. Raise it explicitly to resume.")

    def begin_api(
        self,
        kind: str,
        model: str,
        *,
        audit: dict | None = None,
        rates: TokenRates | None = None,
        payload: dict | None = None,
    ) -> str:
        self.ensure_api()
        key = uuid4().hex
        charge = None
        if self.study:
            charge = self.study.reserve(
                self.run.id, "openai", kind, api_reservation(rates, payload)
            )
            self.pending_api[key] = charge
        event(
            self.api_path,
            "start",
            operation=key,
            kind=kind,
            model=model,
            audit=audit,
            study_charge=charge,
        )
        return key

    def finish_api(self, key: str, **metadata) -> None:
        event(self.api_path, "end", operation=key, **metadata)
        if self.study:
            self.study.settle(self.pending_api.pop(key), metadata.get("estimated_usd"))

    def usage(self) -> dict:
        totals = self._gpu_totals()
        starts, stops = self._ledger(self.api_path)
        tokens = {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "long_cache_write_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        }
        receipt_count = 0
        costs = []
        for item in stops.values():
            usage = item.get("usage")
            if usage:
                receipt_count += 1
                for field in tokens:
                    tokens[field] += usage.get(field, 0)
                rate_cost = item.get("estimated_usd")
                if rate_cost is not None:
                    costs.append(rate_cost)
        gpu = self.run.settings.modal
        gpu_rate = gpu.usd_per_gpu_second.get(gpu.gpu)
        gpu_cost = (
            totals["gpu_guard_seconds"] * gpu_rate
            if gpu_rate is not None
            else (0.0 if not totals["gpu_batches_attempted"] else None)
        )
        api_cost = sum(costs) if costs or not starts else None
        gpu_accounts = {}
        for group in ("diagnostic", "benchmark_inference", "other"):
            group_totals = self._gpu_totals(group)
            seconds = group_totals["gpu_guard_seconds"]
            gpu_accounts[group] = group_totals | {
                "estimated_gpu_only_usd": 0.0
                if not seconds
                else (seconds * gpu_rate if gpu_rate is not None else None),
            }
        judge_attempts = {k for k, r in starts.items() if r["kind"] == "alpaca-custom-judge"}
        judge_priced = [
            r["estimated_usd"]
            for k, r in stops.items()
            if k in judge_attempts and r.get("estimated_usd") is not None
        ]
        return totals | {
            "openai_attempts": len(starts),
            "openai_attempts_with_usage": receipt_count,
            **tokens,
            "estimated_gpu_only_usd": gpu_cost,
            "estimated_openai_usage_usd": api_cost,
            "estimated_total_usd": (
                gpu_cost + api_cost if gpu_cost is not None and api_cost is not None else None
            ),
            "estimate_includes_all_api_attempts": len(starts) == len(costs),
            "cost_by_workload": gpu_accounts
            | {
                "benchmark_judge": {
                    "openai_attempts": len(judge_attempts),
                    "estimated_api_usage_usd": (
                        sum(judge_priced) if judge_priced or not judge_attempts else None
                    ),
                    "estimate_includes_all_api_attempts": len(judge_priced) == len(judge_attempts),
                },
            },
        }
