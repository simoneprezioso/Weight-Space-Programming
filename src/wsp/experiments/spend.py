"""Transactional, study-wide reservations. Provider invoices remain authoritative."""

import sqlite3
from contextlib import contextmanager
from decimal import ROUND_CEILING, Decimal
from typing import Literal
from uuid import uuid4

from pydantic import Field

from wsp.errors import BudgetExceeded, WspError
from wsp.experiments.state import Run
from wsp.schemas import Checkpoint, Hardware, Schema
from wsp.utils.hashing import fingerprint
from wsp.utils.reproducibility import utc_now

MICROS = Decimal(1_000_000)
SOL_PILOT_KIND = "sol-pilot"
EXP8_KIND = "exp8"
STANDALONE_KINDS = {SOL_PILOT_KIND, EXP8_KIND}
Provider = Literal["openai", "modal"]


def micros(amount: float | Decimal) -> int:
    amount = Decimal(str(amount))
    if not amount.is_finite() or amount < 0:
        raise WspError("Cannot account for non-finite or negative prices.")
    return int((amount * MICROS).to_integral_value(rounding=ROUND_CEILING))


class SpendLimits(Schema):
    openai_usd: float = Field(gt=0, le=15)
    modal_usd: float = Field(gt=0, le=20)
    research_api_requests: int = Field(ge=1, le=351)
    agent_inference_calls: int = Field(ge=1, le=50)
    modal_unmetered_usd: float = Field(default=0, ge=0, lt=20)
    modal_cpu_core_per_second: float = Field(gt=0)
    modal_gib_per_second: float = Field(gt=0)


class StudySpend:
    def __init__(self, study: Run):
        self.study = study
        meta = study.meta
        if meta["spec"]["kind"] not in {"wsp10-study", *STANDALONE_KINDS}:
            raise WspError("The linked budget owner is not a registered study or Sol run.")
        self.limits = SpendLimits.model_validate(meta["spec"]["spend_limits"])
        if self.limits.modal_unmetered_usd >= self.limits.modal_usd:
            raise WspError("Modal overhead must leave a positive budget for metered work.")
        self.path = study.path / "logs/spend.sqlite3"

    @classmethod
    def for_run(cls, run: Run) -> "StudySpend | None":
        meta = run.meta
        if key := meta.get("study_id"):
            return cls(Run.open(run.path.parent.parent, key))
        return cls(run) if meta["spec"]["kind"] in STANDALONE_KINDS else None

    def initialize(self) -> None:
        # Exclusive creation; a missing ledger for an existing study is an error, not a reset.
        with self.path.open("xb"):
            pass
        with self._db(write=True, initialized=False) as db:
            db.execute("""
                CREATE TABLE charges (
                    id TEXT PRIMARY KEY, child TEXT NOT NULL, provider TEXT NOT NULL,
                    workload TEXT NOT NULL, reserved INTEGER NOT NULL, debit INTEGER NOT NULL,
                    state TEXT NOT NULL, created TEXT NOT NULL, settled TEXT, step INTEGER
                )
            """)
            db.execute("""
                CREATE UNIQUE INDEX diagnostic_dispatch
                ON charges (child, step) WHERE workload='agent_inference'
            """)
            db.execute("CREATE TABLE stages (stage TEXT PRIMARY KEY, child TEXT NOT NULL UNIQUE)")
            db.execute("CREATE TABLE identities (role TEXT PRIMARY KEY, digest TEXT NOT NULL)")
            db.execute("CREATE TABLE study (id TEXT NOT NULL, spec_sha256 TEXT NOT NULL)")
            db.execute(
                "INSERT INTO study VALUES (?, ?)", (self.study.id, self.study.meta["spec_sha256"])
            )

    @contextmanager
    def _db(self, *, write=False, initialized=True):
        if not self.path.is_file() or self.path.is_symlink():
            raise WspError("The study spending ledger is missing; refusing work.")
        uri = self.path.resolve().as_uri()
        try:
            with sqlite3.connect(uri + "?mode=rw", uri=True, timeout=20) as db:
                if write:
                    db.execute("PRAGMA synchronous=FULL")
                    db.execute("BEGIN IMMEDIATE")
                if initialized and write:
                    self._verify(db)
                yield db
        except sqlite3.Error:
            raise WspError("Cannot access the study spending ledger; refusing work.") from None
        finally:
            if "db" in locals():
                db.close()

    def _verify(self, db):
        if db.execute("SELECT id, spec_sha256 FROM study").fetchall() != [
            (self.study.id, self.study.meta["spec_sha256"])
        ]:
            raise WspError("The study spending ledger does not match its frozen owner.")

    def _cap(self, provider: Provider) -> int:
        if provider == "openai":
            return micros(self.limits.openai_usd)
        return micros(self.limits.modal_usd) - micros(self.limits.modal_unmetered_usd)

    def pin_checkpoint(self, role: str, proof: Checkpoint) -> None:
        self._pin_identity(f"checkpoint:{role}", fingerprint(proof.model_dump(mode="json")))

    def pin_hardware(self, phase: str, hardware: Hardware) -> None:
        self._pin_identity(f"hardware:{phase}", fingerprint(hardware.model_dump(mode="json")))

    def pin_research_model(self, model: str) -> None:
        self._pin_identity("openai:research", fingerprint(model))

    def _pin_identity(self, role: str, digest: str) -> None:
        with self._db(write=True) as db:
            row = db.execute("SELECT digest FROM identities WHERE role=?", (role,)).fetchone()
            if row is None:
                db.execute("INSERT INTO identities VALUES (?, ?)", (role, digest))
            elif row[0] != digest:
                raise WspError(f"The frozen study identity changed ({role}).")

    def diagnostic_steps(self, child: str) -> set[int]:
        with self._db() as db:
            self._verify(db)
            return {
                step
                for (step,) in db.execute(
                    "SELECT step FROM charges WHERE child=? AND workload='agent_inference'",
                    (child,),
                )
            }

    def metered_diagnostic_charge(self, child: str, step: int) -> str | None:
        with self._db() as db:
            self._verify(db)
            row = db.execute(
                "SELECT id FROM charges WHERE child=? AND step=? "
                "AND workload='agent_inference' AND state='metered'",
                (child, step),
            ).fetchone()
            return row[0] if row else None

    def ensure_count(self, workload: str) -> None:
        with self._db() as db:
            self._verify(db)
            self._check_counter(db, workload)

    def _check_counter(self, db, workload: str) -> None:
        limit = {
            "research": self.limits.research_api_requests,
            "agent_inference": self.limits.agent_inference_calls,
        }.get(workload)
        if limit is not None:
            used = db.execute(
                "SELECT COUNT(*) FROM charges WHERE workload=?",
                (workload,),
            ).fetchone()[0]
            if used >= limit:
                raise BudgetExceeded(f"Study-wide {workload} count limit reached ({limit}).")

    def reserve(
        self,
        child: str,
        provider: Provider,
        workload: str,
        usd: float,
        *,
        step: int | None = None,
    ) -> str:
        amount = micros(usd)
        if amount <= 0:
            raise WspError("A paid study operation needs a positive reservation.")
        if not (
            (
                workload == "agent_inference"
                and provider == "modal"
                and step is not None
                and step >= 1
            )
            or (workload != "agent_inference" and step is None)
        ):
            raise WspError("Diagnostic study forwards must reserve an identified step.")
        with self._db(write=True) as db:
            if not db.execute("SELECT 1 FROM stages WHERE child=?", (child,)).fetchone():
                raise WspError("Only registered study stages can spend from the ledger.")
            if db.execute("SELECT 1 FROM charges WHERE state='overrun' LIMIT 1").fetchone():
                raise BudgetExceeded("Study stopped after usage exceeded a reserved maximum.")
            self._check_counter(db, workload)
            total = db.execute(
                "SELECT COALESCE(SUM(debit),0) FROM charges WHERE provider=?",
                (provider,),
            ).fetchone()[0]
            if total + amount > self._cap(provider):
                raise BudgetExceeded(f"Study-wide {provider} spending limit would be exceeded.")
            key = uuid4().hex
            db.execute(
                "INSERT INTO charges VALUES (?, ?, ?, ?, ?, ?, 'reserved', ?, NULL, ?)",
                (key, child, provider, workload, amount, amount, utc_now(), step),
            )
        return key

    def settle(self, key: str, usd: float | None):
        overrun = False
        with self._db(write=True) as db:
            charge = db.execute(
                "SELECT reserved FROM charges WHERE id=? AND state='reserved'", (key,)
            ).fetchone()
            if charge is None:
                raise WspError("The study charge is already settled or unknown.")
            if usd is None:  # No reliable usage receipt: keep the reservation.
                db.execute(
                    "UPDATE charges SET state='unreceipted', settled=? WHERE id=?",
                    (utc_now(), key),
                )
            else:
                debit = micros(usd)
                overrun = debit > charge[0]
                db.execute(
                    "UPDATE charges SET state=?, debit=?, settled=? WHERE id=?",
                    ("overrun" if overrun else "metered", debit, utc_now(), key),
                )
        if overrun:
            raise BudgetExceeded("Study stopped after usage exceeded a reserved maximum.")

    def remaining(self, provider: Provider) -> float:
        with self._db() as db:
            self._verify(db)
            used = db.execute(
                "SELECT COALESCE(SUM(debit),0) FROM charges WHERE provider=?",
                (provider,),
            ).fetchone()[0]
        return max(0.0, (self._cap(provider) - used) / 1_000_000)

    def stage(self, stage: str) -> str | None:
        with self._db() as db:
            self._verify(db)
            row = db.execute("SELECT child FROM stages WHERE stage=?", (stage,)).fetchone()
        return row[0] if row else None

    def stage_for_child(self, child: str) -> str | None:
        with self._db() as db:
            self._verify(db)
            row = db.execute("SELECT stage FROM stages WHERE child=?", (child,)).fetchone()
        return row[0] if row else None

    def register(self, stage: str, child: str) -> None:
        with self._db(write=True) as db:
            db.execute("INSERT INTO stages VALUES (?, ?)", (stage, child))

    def report(self) -> dict:
        with self._db() as db:
            self._verify(db)
            stages = dict(db.execute("SELECT stage,child FROM stages ORDER BY stage"))
            groups = db.execute("""
                SELECT provider, workload, state, COUNT(*), SUM(debit)
                FROM charges GROUP BY provider, workload, state
                ORDER BY provider, workload, state
            """).fetchall()
        return {
            "limits": self.limits.model_dump(mode="json"),
            "stages": stages,
            "spending_stopped": any(state == "overrun" for _, _, state, _, _ in groups),
            "remaining_usd": {
                p: max(0, self._cap(p) - sum(a for provider, _, _, _, a in groups if provider == p))
                / 1_000_000
                for p in ("openai", "modal")
            },
            "spending": [
                {
                    "provider": p,
                    "workload": w,
                    "state": s,
                    "operations": n,
                    "accounted_usd": amount / 1_000_000,
                }
                for p, w, s, n, amount in groups
            ],
        }
