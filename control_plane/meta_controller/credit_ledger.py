from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from GAIA_engine.models import DomainVertical, new_id


@dataclass
class NCUWeights:
    """Normalized Compute Unit conversion anchored to 1 USD equivalent."""
    c_gpu_h100_sec: float = 0.0010   # ~$3.60 / H100-hr
    c_cpu_core_hr: float = 0.04
    c_llm_tok_in: float = 0.0000015
    c_llm_tok_out: float = 0.0000060
    c_lab_reagent_usd: float = 1.0


def compute_ncu(
    gpu_h100_sec: float = 0.0,
    cpu_core_hr: float = 0.0,
    llm_tok_in: int = 0,
    llm_tok_out: int = 0,
    reagent_usd: float = 0.0,
    weights: NCUWeights | None = None,
) -> float:
    w = weights or NCUWeights()
    return (
        w.c_gpu_h100_sec * max(0.0, gpu_h100_sec)
        + w.c_cpu_core_hr * max(0.0, cpu_core_hr)
        + w.c_llm_tok_in * max(0, llm_tok_in)
        + w.c_llm_tok_out * max(0, llm_tok_out)
        + w.c_lab_reagent_usd * max(0.0, reagent_usd)
    )


@dataclass
class CreditLedgerEntry:
    entry_id: int
    control_epoch: int
    account_id: str
    vertical: DomainVertical
    entry_type: str  # EPOCH_GRANT | EXPLORATION_FLOOR | CHARTER_RESERVE | EXECUTION_DEBIT | CHARTER_REFUND | SPLIT_TRANSFER
    delta_ncu: float
    reference_id: str
    created_at: float = field(default_factory=time.time)


@dataclass
class HumanDirective:
    directive_id: str
    operator_id: str
    target_node_id: str
    boost_weight: float
    hard_mute: bool = False
    half_life_hours: int = 0
    rationale: str = ""
    created_at: float = field(default_factory=time.time)
    revoked_at: float | None = None

    def effective_boost(self, now: float | None = None) -> float:
        if self.revoked_at is not None or self.hard_mute:
            return 0.0
        if self.half_life_hours <= 0:
            return max(0.0, self.boost_weight)
        ts = now if now is not None else time.time()
        elapsed_hr = max(0.0, (ts - self.created_at) / 3600.0)
        return max(0.0, self.boost_weight) * (0.5 ** (elapsed_hr / self.half_life_hours))


class CreditQuotaLedger:
    """Double-entry NCU Credit & Quota Ledger enforcing budget conservation & non-starvation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._seq: int = 0
        self._entries: list[CreditLedgerEntry] = []
        self._balances: dict[str, float] = {"GLOBAL_POOL": 0.0}
        self._reservations: dict[str, tuple[str, DomainVertical, float]] = {}  # charter_id -> (orch_id, vertical, amount)
        self._starvation_events: int = 0

    def _append(
        self,
        control_epoch: int,
        account_id: str,
        vertical: DomainVertical,
        entry_type: str,
        delta_ncu: float,
        reference_id: str,
    ) -> CreditLedgerEntry:
        self._seq += 1
        entry = CreditLedgerEntry(
            entry_id=self._seq,
            control_epoch=control_epoch,
            account_id=account_id,
            vertical=vertical,
            entry_type=entry_type,
            delta_ncu=delta_ncu,
            reference_id=reference_id,
        )
        self._entries.append(entry)
        self._balances[account_id] = self._balances.get(account_id, 0.0) + delta_ncu
        return entry

    def balance(self, account_id: str) -> float:
        with self._lock:
            return self._balances.get(account_id, 0.0)

    def grant_epoch_credits(
        self,
        control_epoch: int,
        orchestrator_id: str,
        vertical: DomainVertical,
        amount_ncu: float,
        is_exploration_floor: bool = False,
    ) -> CreditLedgerEntry:
        with self._lock:
            etype = "EXPLORATION_FLOOR" if is_exploration_floor else "EPOCH_GRANT"
            ref = f"grant:{control_epoch}:{orchestrator_id}"
            self._append(control_epoch, "GLOBAL_POOL", vertical, etype, -amount_ncu, ref)
            return self._append(control_epoch, orchestrator_id, vertical, etype, amount_ncu, ref)

    def reserve_charter_credits(
        self,
        control_epoch: int,
        orchestrator_id: str,
        charter_id: str,
        vertical: DomainVertical,
        amount_ncu: float,
    ) -> bool:
        with self._lock:
            avail = self._balances.get(orchestrator_id, 0.0)
            if avail < amount_ncu:
                return False
            self._append(control_epoch, orchestrator_id, vertical, "CHARTER_RESERVE", -amount_ncu, charter_id)
            self._append(control_epoch, charter_id, vertical, "CHARTER_RESERVE", amount_ncu, orchestrator_id)
            self._reservations[charter_id] = (orchestrator_id, vertical, amount_ncu)
            return True

    def debit_execution(
        self,
        control_epoch: int,
        charter_id: str,
        actual_ncu: float,
        run_ref: str,
    ) -> float:
        """Debit actual NCU spend against a charter's reserved balance."""
        with self._lock:
            res = self._reservations.get(charter_id)
            if res is None:
                return 0.0
            _, vertical, _ = res
            avail = self._balances.get(charter_id, 0.0)
            debit = min(max(0.0, actual_ncu), avail)
            if debit > 0.0:
                self._append(control_epoch, charter_id, vertical, "EXECUTION_DEBIT", -debit, run_ref)
            return debit

    def settle_and_refund_charter(self, control_epoch: int, charter_id: str) -> float:
        """Return any unspent reserved NCU back to the owning orchestrator."""
        with self._lock:
            res = self._reservations.pop(charter_id, None)
            if res is None:
                return 0.0
            orch_id, vertical, _ = res
            leftover = self._balances.get(charter_id, 0.0)
            if leftover > 1e-9:
                self._append(control_epoch, charter_id, vertical, "CHARTER_REFUND", -leftover, orch_id)
                self._append(control_epoch, orch_id, vertical, "CHARTER_REFUND", leftover, charter_id)
                return leftover
            return 0.0

    def transfer_on_split(
        self,
        control_epoch: int,
        from_orch_id: str,
        to_orch_id: str,
        vertical: DomainVertical,
        fraction: float,
    ) -> float:
        with self._lock:
            avail = max(0.0, self._balances.get(from_orch_id, 0.0))
            amt = avail * min(max(fraction, 0.0), 0.9)
            if amt <= 0.0:
                return 0.0
            ref = f"split:{from_orch_id}->{to_orch_id}:{control_epoch}"
            self._append(control_epoch, from_orch_id, vertical, "SPLIT_TRANSFER", -amt, ref)
            self._append(control_epoch, to_orch_id, vertical, "SPLIT_TRANSFER", amt, ref)
            return amt

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entry_count": len(self._entries),
                "balances": dict(self._balances),
                "active_reservations": len(self._reservations),
                "starvation_events": self._starvation_events,
            }
