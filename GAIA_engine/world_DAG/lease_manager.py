from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

from GAIA_engine.models import LeaseError, LeaseGrant, new_id, sha256_hex

if TYPE_CHECKING:
    from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG


class LeaseManager:
    """Linearizable Lease & Fencing Plane (etcd v3 Raft semantics).

    Keyspace:
      - /swarm/scouts/{baseline_id}/{contract_id}/{charter_id}  (TTL 600s, semaphore K_max)
      - /swarm/finisher/{lease_key}                             (TTL 1200s, mutual exclusion)
      - /swarm/reopen/{falsified_claim_id}                      (witness-validated mutual exclusion)
    """

    def __init__(
        self,
        dag: "EpistemicDAG",
        scout_ttl_s: float = 600.0,
        finisher_ttl_s: float = 1200.0,
    ):
        self.dag = dag
        self.scout_ttl_s = scout_ttl_s
        self.finisher_ttl_s = finisher_ttl_s
        self._lock = threading.RLock()
        self._mod_revision: int = 100
        self._scout_leases: dict[tuple[str, str], dict[str, LeaseGrant]] = {}  # (base, contract) -> {charter_id: grant}
        self._finisher_leases: dict[str, LeaseGrant] = {}  # lease_key -> grant
        self._reopen_leases: dict[str, LeaseGrant] = {}  # falsified_claim_id -> grant
        self._by_lease_id: dict[str, LeaseGrant] = {}
        self._revoked_tokens: set[tuple[str, int]] = set()
        self._bucket_locks: dict[str, tuple[str, float]] = {}  # /sds/bucket_lock/{vert}/{c} -> (proposal_id, expires_at)

    def _next_revision(self) -> int:
        self._mod_revision += 1
        return self._mod_revision

    def _purge_expired(self, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        for prefix_key, mapping in list(self._scout_leases.items()):
            for cid, grant in list(mapping.items()):
                if grant.expires_at <= ts:
                    del mapping[cid]
                    self._by_lease_id.pop(grant.lease_id, None)
            if not mapping:
                del self._scout_leases[prefix_key]
        for lkey, grant in list(self._finisher_leases.items()):
            if grant.expires_at <= ts:
                del self._finisher_leases[lkey]
                self._by_lease_id.pop(grant.lease_id, None)
        for fid, grant in list(self._reopen_leases.items()):
            if grant.expires_at <= ts:
                del self._reopen_leases[fid]
                self._by_lease_id.pop(grant.lease_id, None)
        for bkey, (_, exp) in list(self._bucket_locks.items()):
            if exp <= ts:
                del self._bucket_locks[bkey]

    @staticmethod
    def compute_finisher_lease_key(baseline_id: str, contract_id: str, mechanism_cluster_id: str) -> str:
        return sha256_hex(f"{baseline_id}|{contract_id}|{mechanism_cluster_id}")

    def acquire_scout_lease(
        self,
        baseline_id: str,
        contract_id: str,
        charter_id: str,
        k_max: int = 8,
        ttl_s: float | None = None,
    ) -> LeaseGrant:
        with self._lock:
            now = time.time()
            self._purge_expired(now)
            prefix = (baseline_id, contract_id)
            active = self._scout_leases.setdefault(prefix, {})
            if charter_id in active:
                return active[charter_id]
            if len(active) >= k_max:
                raise LeaseError(
                    f"SHARED_SCOUT concurrency cap K_max={k_max} reached for ({baseline_id}, {contract_id})"
                )
            token = self._next_revision()
            ttl = ttl_s or self.scout_ttl_s
            lease_key = sha256_hex(f"scout|{baseline_id}|{contract_id}|{charter_id}")
            grant = LeaseGrant(
                lease_id=new_id("lease_sc"),
                lease_key=lease_key,
                mode="SHARED_SCOUT",
                charter_id=charter_id,
                fencing_token=token,
                ttl_seconds=ttl,
                expires_at=now + ttl,
                baseline_id=baseline_id,
                contract_id=contract_id,
            )
            active[charter_id] = grant
            self._by_lease_id[grant.lease_id] = grant
            self.dag.upsert_fencing_watermark(lease_key, token, charter_id)
            return grant

    def acquire_finisher_lease(
        self,
        baseline_id: str,
        contract_id: str,
        mechanism_cluster_id: str,
        charter_id: str,
        ttl_s: float | None = None,
    ) -> LeaseGrant:
        with self._lock:
            now = time.time()
            self._purge_expired(now)
            lease_key = self.compute_finisher_lease_key(baseline_id, contract_id, mechanism_cluster_id)
            existing = self._finisher_leases.get(lease_key)
            if existing is not None:
                if existing.charter_id == charter_id:
                    return existing
                raise LeaseError(
                    f"EXCLUSIVE_FINISHER lease already held for key={lease_key[:12]} by {existing.charter_id}"
                )
            token = self._next_revision()
            ttl = ttl_s or self.finisher_ttl_s
            grant = LeaseGrant(
                lease_id=new_id("lease_fn"),
                lease_key=lease_key,
                mode="EXCLUSIVE_FINISHER",
                charter_id=charter_id,
                fencing_token=token,
                ttl_seconds=ttl,
                expires_at=now + ttl,
                baseline_id=baseline_id,
                contract_id=contract_id,
            )
            self._finisher_leases[lease_key] = grant
            self._by_lease_id[grant.lease_id] = grant
            # Synchronous fencing watermark write into Layer 1 (Invariant I4)
            self.dag.upsert_fencing_watermark(lease_key, token, charter_id)
            return grant

    def acquire_reopen_lease(
        self,
        falsified_claim_id: str,
        witness_id: str,
        charter_id: str,
        ttl_s: float | None = None,
    ) -> LeaseGrant:
        """Acquire REOPEN_LEASE after validating Witness Proof against Layer 1 PostgreSQL/SQLite."""
        with self._lock:
            now = time.time()
            self._purge_expired(now)
            if falsified_claim_id in self._reopen_leases:
                raise LeaseError(f"REOPEN_LEASE already active for falsified claim {falsified_claim_id}")
            if not self.dag.verify_reopen_witness(falsified_claim_id, witness_id):
                raise LeaseError(
                    f"Invalid reopen witness {witness_id} for falsified claim {falsified_claim_id}"
                )
            failed = self.dag.get_claim(falsified_claim_id)
            assert failed is not None
            token = self._next_revision()
            ttl = ttl_s or self.finisher_ttl_s
            lease_key = sha256_hex(f"reopen|{falsified_claim_id}")
            grant = LeaseGrant(
                lease_id=new_id("lease_ro"),
                lease_key=lease_key,
                mode="REOPEN_LEASE",
                charter_id=charter_id,
                fencing_token=token,
                ttl_seconds=ttl,
                expires_at=now + ttl,
                baseline_id=failed.target_baseline_id or falsified_claim_id,
                contract_id=failed.contract_id,
                witness_id=witness_id,
            )
            self._reopen_leases[falsified_claim_id] = grant
            self._by_lease_id[grant.lease_id] = grant
            self.dag.upsert_fencing_watermark(lease_key, token, charter_id)
            return grant

    def heartbeat(self, lease_id: str, fencing_token: int) -> tuple[bool, float]:
        with self._lock:
            now = time.time()
            self._purge_expired(now)
            if (lease_id, fencing_token) in self._revoked_tokens:
                return False, 0.0
            grant = self._by_lease_id.get(lease_id)
            if grant is None or grant.fencing_token != fencing_token:
                return False, 0.0
            grant.expires_at = now + grant.ttl_seconds
            return True, grant.expires_at

    def validate(self, lease_id: str, fencing_token: int) -> bool:
        with self._lock:
            self._purge_expired()
            if (lease_id, fencing_token) in self._revoked_tokens:
                return False
            grant = self._by_lease_id.get(lease_id)
            return grant is not None and grant.fencing_token == fencing_token

    def revoke_lease(self, lease_id: str) -> bool:
        """Force-revoke an active lease (e.g. preemption, DEDUP_KILL, or simulated partition expiry)."""
        with self._lock:
            grant = self._by_lease_id.pop(lease_id, None)
            if grant is None:
                return False
            self._revoked_tokens.add((grant.lease_id, grant.fencing_token))
            self._remove_grant_locked(grant)
            return True

    def release_lease(self, lease_id: str, fencing_token: int) -> bool:
        with self._lock:
            grant = self._by_lease_id.get(lease_id)
            if grant is None or grant.fencing_token != fencing_token:
                return False
            self._by_lease_id.pop(lease_id, None)
            self._remove_grant_locked(grant)
            return True

    def _remove_grant_locked(self, grant: LeaseGrant) -> None:
        if grant.mode == "SHARED_SCOUT":
            prefix = (grant.baseline_id, grant.contract_id)
            active = self._scout_leases.get(prefix)
            if active:
                active.pop(grant.charter_id, None)
                if not active:
                    self._scout_leases.pop(prefix, None)
        elif grant.mode == "EXCLUSIVE_FINISHER":
            curr = self._finisher_leases.get(grant.lease_key)
            if curr and curr.lease_id == grant.lease_id:
                del self._finisher_leases[grant.lease_key]
        elif grant.mode == "REOPEN_LEASE":
            for fid, curr in list(self._reopen_leases.items()):
                if curr.lease_id == grant.lease_id:
                    del self._reopen_leases[fid]

    # --- Provisional SDS Coarse Semantic Bucket Locks (Subsystem 2 Section 5.1) ---
    def acquire_bucket_locks(
        self, vertical: str, centroid_ids: list[int], proposal_id: str, ttl_s: float = 5.0
    ) -> bool:
        """Acquire sorted ascending centroid bucket locks atomically to avoid deadlocks."""
        with self._lock:
            now = time.time()
            self._purge_expired(now)
            sorted_keys = [f"/sds/bucket_lock/{vertical}/{cid}" for cid in sorted(set(centroid_ids))]
            for key in sorted_keys:
                holder = self._bucket_locks.get(key)
                if holder is not None and holder[0] != proposal_id:
                    return False
            for key in sorted_keys:
                self._bucket_locks[key] = (proposal_id, now + ttl_s)
            return True

    def release_bucket_locks(self, vertical: str, centroid_ids: list[int], proposal_id: str) -> None:
        with self._lock:
            for cid in sorted(set(centroid_ids)):
                key = f"/sds/bucket_lock/{vertical}/{cid}"
                holder = self._bucket_locks.get(key)
                if holder is not None and holder[0] == proposal_id:
                    del self._bucket_locks[key]

    def list_active_leases(self, baseline_id: str | None = None) -> list[LeaseGrant]:
        with self._lock:
            self._purge_expired()
            leases = list(self._by_lease_id.values())
            if baseline_id is not None:
                leases = [l for l in leases if l.baseline_id == baseline_id]
            return leases

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            self._purge_expired()
            scouts = sum(len(m) for m in self._scout_leases.values())
            return {
                "active_scouts": scouts,
                "active_finishers": len(self._finisher_leases),
                "active_reopens": len(self._reopen_leases),
                "mod_revision": self._mod_revision,
            }
