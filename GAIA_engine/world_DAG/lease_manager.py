from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from GAIA_engine.models import LeaseError, LeaseGrant, new_id, sha256_hex

if TYPE_CHECKING:
    from GAIA_engine.world_DAG.epistemic_dag import EpistemicDAG


class RaftLeaseBackend(Protocol):
    """Pluggable linearizable CP backend interface (SQLite ACID local / etcd v3 Raft distributed)."""

    def next_revision(self) -> int: ...
    def put_lease(self, grant: LeaseGrant) -> None: ...
    def get_lease(self, lease_id: str) -> LeaseGrant | None: ...
    def delete_lease(self, lease_id: str) -> None: ...
    def list_leases(self, now: float) -> list[LeaseGrant]: ...


class LeaseManager:
    """Durable Linearizable Lease & Fencing Plane (SQLite ACID Raft-compatible state machine).

    Persists monotonic mod_revision, active leases, revocations, and coarse IVF bucket locks
    durably in SQLite so restarts and multi-process workers never lose fencing authority.

    Keyspace semantics:
      - SHARED_SCOUT:       concurrency cap K_max per (baseline_id, contract_id), role='scout', stage='SUBSET'
      - EXCLUSIVE_FINISHER: mutual exclusion per lease_key, role='finisher', stages={'FULL_SET', 'ABLATION'}
      - VERIFIER_AUDIT:     atomic transactional handoff from Finisher bound to (bundle_digest, candidate_hash,
                            baseline_artifact_hash, contract_id), role='verifier', stages={'VERIFIER_SEALED', 'REBASE_HEAD_TO_HEAD'}
      - REOPEN_LEASE:       witness-validated mutual exclusion per falsified_claim_id
    """

    MODE_ALLOWED_STAGES: dict[str, set[str]] = {
        "SHARED_SCOUT": {"SUBSET"},
        "EXCLUSIVE_FINISHER": {"FULL_SET", "ABLATION"},
        "VERIFIER_AUDIT": {"VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD"},
        "REOPEN_LEASE": {"SUBSET", "FULL_SET", "ABLATION"},
    }

    def __init__(
        self,
        dag: "EpistemicDAG",
        scout_ttl_s: float = 600.0,
        finisher_ttl_s: float = 1200.0,
        verifier_ttl_s: float = 600.0,
        db_path: str | Path | None = None,
    ):
        self.dag = dag
        self.scout_ttl_s = scout_ttl_s
        self.finisher_ttl_s = finisher_ttl_s
        self.verifier_ttl_s = verifier_ttl_s
        self.db_path = Path(db_path) if db_path is not None else dag.db_path
        self._lock = threading.RLock()
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS lease_revision_seq (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    mod_revision INTEGER NOT NULL DEFAULT 100
                );
                INSERT OR IGNORE INTO lease_revision_seq (id, mod_revision) VALUES (1, 100);

                CREATE TABLE IF NOT EXISTS active_leases (
                    lease_id TEXT PRIMARY KEY,
                    lease_key TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    charter_id TEXT NOT NULL,
                    fencing_token INTEGER NOT NULL,
                    ttl_seconds REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    baseline_id TEXT NOT NULL,
                    contract_id TEXT NOT NULL,
                    witness_id TEXT,
                    role TEXT NOT NULL DEFAULT 'scout',
                    allowed_stage TEXT NOT NULL DEFAULT 'SUBSET',
                    bundle_digest TEXT,
                    candidate_artifact_hash TEXT,
                    baseline_artifact_hash TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_al_mode_key ON active_leases (mode, lease_key);
                CREATE INDEX IF NOT EXISTS idx_al_prefix ON active_leases (mode, baseline_id, contract_id);

                CREATE TABLE IF NOT EXISTS revoked_lease_tokens (
                    lease_id TEXT NOT NULL,
                    fencing_token INTEGER NOT NULL,
                    revoked_at REAL NOT NULL,
                    PRIMARY KEY (lease_id, fencing_token)
                );

                CREATE TABLE IF NOT EXISTS sds_bucket_locks (
                    bucket_key TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
                """
            )

    def _next_revision_tx(self, conn: sqlite3.Connection) -> int:
        conn.execute("UPDATE lease_revision_seq SET mod_revision = mod_revision + 1 WHERE id = 1")
        row = conn.execute("SELECT mod_revision FROM lease_revision_seq WHERE id = 1").fetchone()
        return int(row["mod_revision"])

    def _purge_expired_tx(self, conn: sqlite3.Connection, now: float) -> None:
        conn.execute("DELETE FROM active_leases WHERE expires_at <= ?", (now,))
        conn.execute("DELETE FROM sds_bucket_locks WHERE expires_at <= ?", (now,))

    @staticmethod
    def _row_to_grant(r: sqlite3.Row) -> LeaseGrant:
        return LeaseGrant(
            lease_id=r["lease_id"],
            lease_key=r["lease_key"],
            mode=r["mode"],
            charter_id=r["charter_id"],
            fencing_token=int(r["fencing_token"]),
            ttl_seconds=float(r["ttl_seconds"]),
            expires_at=float(r["expires_at"]),
            baseline_id=r["baseline_id"],
            contract_id=r["contract_id"],
            witness_id=r["witness_id"],
            role=r["role"],
            allowed_stage=r["allowed_stage"],
            bundle_digest=r["bundle_digest"],
            candidate_artifact_hash=r["candidate_artifact_hash"],
            baseline_artifact_hash=r["baseline_artifact_hash"],
        )

    @staticmethod
    def _insert_grant_tx(conn: sqlite3.Connection, g: LeaseGrant) -> None:
        conn.execute(
            """
            INSERT INTO active_leases (
                lease_id, lease_key, mode, charter_id, fencing_token, ttl_seconds, expires_at,
                baseline_id, contract_id, witness_id, role, allowed_stage,
                bundle_digest, candidate_artifact_hash, baseline_artifact_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                g.lease_id, g.lease_key, g.mode, g.charter_id, g.fencing_token, g.ttl_seconds,
                g.expires_at, g.baseline_id, g.contract_id, g.witness_id, g.role, g.allowed_stage,
                g.bundle_digest, g.candidate_artifact_hash, g.baseline_artifact_hash,
            ),
        )

    @staticmethod
    def _upsert_watermark_tx(conn: sqlite3.Connection, lease_key: str, token: int, charter_id: str, now: float) -> None:
        conn.execute(
            """
            INSERT INTO lease_fencing_watermarks (lease_key, max_fencing_token, active_charter_id, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(lease_key) DO UPDATE SET
                max_fencing_token = MAX(lease_fencing_watermarks.max_fencing_token, excluded.max_fencing_token),
                active_charter_id = CASE
                    WHEN excluded.max_fencing_token >= lease_fencing_watermarks.max_fencing_token
                    THEN excluded.active_charter_id
                    ELSE lease_fencing_watermarks.active_charter_id
                END,
                updated_at = excluded.updated_at
            """,
            (lease_key, token, charter_id, now),
        )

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
        baseline_artifact_hash: str | None = None,
    ) -> LeaseGrant:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._purge_expired_tx(conn, now)
                existing = conn.execute(
                    "SELECT * FROM active_leases WHERE mode = 'SHARED_SCOUT' AND baseline_id = ? AND contract_id = ? AND charter_id = ?",
                    (baseline_id, contract_id, charter_id),
                ).fetchone()
                if existing:
                    conn.execute("COMMIT")
                    return self._row_to_grant(existing)

                cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) AS c FROM active_leases WHERE mode = 'SHARED_SCOUT' AND baseline_id = ? AND contract_id = ?",
                        (baseline_id, contract_id),
                    ).fetchone()["c"]
                )
                if cnt >= k_max:
                    raise LeaseError(
                        f"SHARED_SCOUT concurrency cap K_max={k_max} reached for ({baseline_id}, {contract_id})"
                    )
                token = self._next_revision_tx(conn)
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
                    role="scout",
                    allowed_stage="SUBSET",
                    baseline_artifact_hash=baseline_artifact_hash,
                )
                self._insert_grant_tx(conn, grant)
                self._upsert_watermark_tx(conn, lease_key, token, charter_id, now)
                conn.execute("COMMIT")
                return grant
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def acquire_finisher_lease(
        self,
        baseline_id: str,
        contract_id: str,
        mechanism_cluster_id: str,
        charter_id: str,
        ttl_s: float | None = None,
        baseline_artifact_hash: str | None = None,
    ) -> LeaseGrant:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._purge_expired_tx(conn, now)
                lease_key = self.compute_finisher_lease_key(baseline_id, contract_id, mechanism_cluster_id)
                existing = conn.execute(
                    "SELECT * FROM active_leases WHERE mode = 'EXCLUSIVE_FINISHER' AND lease_key = ?",
                    (lease_key,),
                ).fetchone()
                if existing:
                    if existing["charter_id"] == charter_id:
                        conn.execute("COMMIT")
                        return self._row_to_grant(existing)
                    raise LeaseError(
                        f"EXCLUSIVE_FINISHER lease already held for key={lease_key[:12]} by {existing['charter_id']}"
                    )
                token = self._next_revision_tx(conn)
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
                    role="finisher",
                    allowed_stage="FULL_SET",
                    baseline_artifact_hash=baseline_artifact_hash,
                )
                self._insert_grant_tx(conn, grant)
                self._upsert_watermark_tx(conn, lease_key, token, charter_id, now)
                conn.execute("COMMIT")
                return grant
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def transfer_lease_to_verifier(
        self,
        finisher_lease_id: str,
        finisher_fencing_token: int,
        bundle_digest: str,
        candidate_artifact_hash: str,
        baseline_artifact_hash: str,
        contract_id: str,
        ttl_s: float | None = None,
    ) -> LeaseGrant:
        """Atomically transfer an active EXCLUSIVE_FINISHER lease into a VERIFIER_AUDIT lease.

        Solves the audit.md Lease Handoff Paradox:
          - Finisher cannot continue mutating after handoff (its token is revoked atomically).
          - Verifier receives a distinct monotonic fencing_token on the SAME lease_key, bound to
            (bundle_digest, candidate_artifact_hash, baseline_artifact_hash, contract_id),
            enabling strict fail-closed remote preflight WITHOUT any verifier exemption.
        """
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._purge_expired_tx(conn, now)
                row = conn.execute(
                    "SELECT * FROM active_leases WHERE lease_id = ? AND fencing_token = ? AND mode = 'EXCLUSIVE_FINISHER'",
                    (finisher_lease_id, finisher_fencing_token),
                ).fetchone()
                if row is None:
                    raise LeaseError(
                        f"Cannot transfer lease {finisher_lease_id} (token={finisher_fencing_token}): not an active EXCLUSIVE_FINISHER"
                    )
                if row["contract_id"] != contract_id:
                    raise LeaseError("Contract mismatch during Finisher -> Verifier lease transfer")

                # Revoke the Finisher lease atomically
                conn.execute("DELETE FROM active_leases WHERE lease_id = ?", (finisher_lease_id,))
                conn.execute(
                    "INSERT OR IGNORE INTO revoked_lease_tokens VALUES (?, ?, ?)",
                    (finisher_lease_id, finisher_fencing_token, now),
                )

                # Mint authoritative VERIFIER_AUDIT lease with strictly higher monotonic token on same lease_key
                new_token = self._next_revision_tx(conn)
                ttl = ttl_s or self.verifier_ttl_s
                grant = LeaseGrant(
                    lease_id=new_id("lease_vf"),
                    lease_key=row["lease_key"],
                    mode="VERIFIER_AUDIT",
                    charter_id=row["charter_id"],
                    fencing_token=new_token,
                    ttl_seconds=ttl,
                    expires_at=now + ttl,
                    baseline_id=row["baseline_id"],
                    contract_id=contract_id,
                    role="verifier",
                    allowed_stage="VERIFIER_SEALED",
                    bundle_digest=bundle_digest,
                    candidate_artifact_hash=candidate_artifact_hash,
                    baseline_artifact_hash=baseline_artifact_hash,
                )
                self._insert_grant_tx(conn, grant)
                self._upsert_watermark_tx(conn, grant.lease_key, new_token, grant.charter_id, now)
                conn.execute("COMMIT")
                return grant
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def acquire_reopen_lease(
        self,
        falsified_claim_id: str,
        witness_id: str,
        charter_id: str,
        ttl_s: float | None = None,
    ) -> LeaseGrant:
        if not self.dag.verify_reopen_witness(falsified_claim_id, witness_id):
            raise LeaseError(f"Invalid reopen witness {witness_id} for falsified claim {falsified_claim_id}")
        failed = self.dag.get_claim(falsified_claim_id)
        assert failed is not None
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._purge_expired_tx(conn, now)
                lease_key = sha256_hex(f"reopen|{falsified_claim_id}")
                existing = conn.execute(
                    "SELECT * FROM active_leases WHERE mode = 'REOPEN_LEASE' AND lease_key = ?",
                    (lease_key,),
                ).fetchone()
                if existing:
                    raise LeaseError(f"REOPEN_LEASE already active for falsified claim {falsified_claim_id}")
                token = self._next_revision_tx(conn)
                ttl = ttl_s or self.finisher_ttl_s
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
                    role="finisher",
                    allowed_stage="FULL_SET",
                )
                self._insert_grant_tx(conn, grant)
                self._upsert_watermark_tx(conn, lease_key, token, charter_id, now)
                conn.execute("COMMIT")
                return grant
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def heartbeat(self, lease_id: str, fencing_token: int) -> tuple[bool, float]:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._purge_expired_tx(conn, now)
                rev = conn.execute(
                    "SELECT 1 FROM revoked_lease_tokens WHERE lease_id = ? AND fencing_token = ?",
                    (lease_id, fencing_token),
                ).fetchone()
                if rev is not None:
                    conn.execute("COMMIT")
                    return False, 0.0
                row = conn.execute(
                    "SELECT ttl_seconds FROM active_leases WHERE lease_id = ? AND fencing_token = ?",
                    (lease_id, fencing_token),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return False, 0.0
                new_exp = now + float(row["ttl_seconds"])
                conn.execute(
                    "UPDATE active_leases SET expires_at = ? WHERE lease_id = ? AND fencing_token = ?",
                    (new_exp, lease_id, fencing_token),
                )
                conn.execute("COMMIT")
                return True, new_exp
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def validate(
        self,
        lease_id: str,
        fencing_token: int,
        expected_role: str | None = None,
        expected_stage: str | None = None,
        expected_contract_id: str | None = None,
        expected_candidate_hash: str | None = None,
    ) -> bool:
        """Authoritative fail-closed lease check bound to exact subject, role, stage, and token."""
        with self._lock, self._connect() as conn:
            now = time.time()
            rev = conn.execute(
                "SELECT 1 FROM revoked_lease_tokens WHERE lease_id = ? AND fencing_token = ?",
                (lease_id, fencing_token),
            ).fetchone()
            if rev is not None:
                return False
            row = conn.execute(
                "SELECT * FROM active_leases WHERE lease_id = ? AND fencing_token = ? AND expires_at > ?",
                (lease_id, fencing_token, now),
            ).fetchone()
            if row is None:
                return False
            if expected_role is not None and row["role"] != expected_role:
                return False
            if expected_stage is not None:
                allowed = self.MODE_ALLOWED_STAGES.get(row["mode"], set())
                if expected_stage not in allowed:
                    return False
            if expected_contract_id is not None and row["contract_id"] != expected_contract_id:
                return False
            if (
                expected_candidate_hash is not None
                and row["candidate_artifact_hash"] is not None
                and row["candidate_artifact_hash"] != expected_candidate_hash
            ):
                return False
            return True

    def get_lease(self, lease_id: str) -> LeaseGrant | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM active_leases WHERE lease_id = ?", (lease_id,)).fetchone()
            return self._row_to_grant(row) if row else None

    def revoke_lease(self, lease_id: str) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT fencing_token FROM active_leases WHERE lease_id = ?", (lease_id,)).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return False
                conn.execute("DELETE FROM active_leases WHERE lease_id = ?", (lease_id,))
                conn.execute(
                    "INSERT OR IGNORE INTO revoked_lease_tokens VALUES (?, ?, ?)",
                    (lease_id, int(row["fencing_token"]), time.time()),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_lease(self, lease_id: str, fencing_token: int) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "DELETE FROM active_leases WHERE lease_id = ? AND fencing_token = ?",
                    (lease_id, fencing_token),
                )
                conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # --- Durable Coarse Semantic Bucket Locks (Subsystem 2 Section 5.1) ---
    def acquire_bucket_locks(
        self, vertical: str, centroid_ids: list[int], proposal_id: str, ttl_s: float = 5.0
    ) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._purge_expired_tx(conn, now)
                sorted_keys = [f"/sds/bucket_lock/{vertical}/{cid}" for cid in sorted(set(centroid_ids))]
                for key in sorted_keys:
                    row = conn.execute(
                        "SELECT proposal_id FROM sds_bucket_locks WHERE bucket_key = ?", (key,)
                    ).fetchone()
                    if row is not None and row["proposal_id"] != proposal_id:
                        conn.execute("COMMIT")
                        return False
                for key in sorted_keys:
                    conn.execute(
                        "INSERT OR REPLACE INTO sds_bucket_locks (bucket_key, proposal_id, expires_at) VALUES (?, ?, ?)",
                        (key, proposal_id, now + ttl_s),
                    )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_bucket_locks(self, vertical: str, centroid_ids: list[int], proposal_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for cid in sorted(set(centroid_ids)):
                    key = f"/sds/bucket_lock/{vertical}/{cid}"
                    conn.execute(
                        "DELETE FROM sds_bucket_locks WHERE bucket_key = ? AND proposal_id = ?",
                        (key, proposal_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_active_leases(self, baseline_id: str | None = None) -> list[LeaseGrant]:
        with self._lock, self._connect() as conn:
            now = time.time()
            if baseline_id is None:
                rows = conn.execute("SELECT * FROM active_leases WHERE expires_at > ?", (now,)).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM active_leases WHERE expires_at > ? AND baseline_id = ?",
                    (now, baseline_id),
                ).fetchall()
            return [self._row_to_grant(r) for r in rows]

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            now = time.time()
            rows = conn.execute(
                "SELECT mode, COUNT(*) AS c FROM active_leases WHERE expires_at > ? GROUP BY mode", (now,)
            ).fetchall()
            by_mode = {r["mode"]: int(r["c"]) for r in rows}
            rev = int(conn.execute("SELECT mod_revision FROM lease_revision_seq WHERE id = 1").fetchone()["mod_revision"])
            return {
                "active_scouts": by_mode.get("SHARED_SCOUT", 0),
                "active_finishers": by_mode.get("EXCLUSIVE_FINISHER", 0),
                "active_verifiers": by_mode.get("VERIFIER_AUDIT", 0),
                "active_reopens": by_mode.get("REOPEN_LEASE", 0),
                "mod_revision": rev,
            }
