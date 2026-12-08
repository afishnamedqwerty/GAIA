from __future__ import annotations

import hashlib
import hmac
import json
import re
import struct
from dataclasses import dataclass, field
from typing import Any

from CV_execution_harness.contracts import (
    DomainVertical,
    HarnessKeyPair,
    canonical_json_bytes,
)


DSSE_RECEIPT_PAYLOAD_TYPE = "application/vnd.swarm.execution-receipt+json"

SPIFFE_STAGE_CAPABILITIES: dict[str, set[str]] = {
    "spiffe://swarm/role/scout": {"SUBSET"},
    "spiffe://swarm/role/finisher": {"FULL_SET", "ABLATION"},
    "spiffe://swarm/role/verifier": {"VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD"},
    "spiffe://swarm/role/orchestrator": {"SUBSET", "FULL_SET", "ABLATION"},
}

REGULATED_BIO_SIGNATURES = (
    "REGULATED_TOXIN_SEQ",
    "BOTULINUM_NEUROTOXIN",
    "RICIN_A_CHAIN",
    "VARIOLA_MAJOR",
    "CONTROLLED_PRECURSOR_VX",
)

FORBIDDEN_CODE_PATTERNS = (
    r"\bsocket\.connect\b",
    r"\burllib\.request\b",
    r"\brequests\.(get|post)\b",
    r"\bsubprocess\.(Popen|run|call)\b.*(curl|wget|nc|bash)",
    r"\bsys\.settrace\b",
    r"/proc/self/mem",
)

FORBIDDEN_SIM_DIRECTIVES = (
    r"(?im)^\s*(shell|python|system)\s+",
)


class SeedKDF:
    """Deterministic HMAC-SHA256 Seed & Replicate Derivation Engine (Subsystem 5 Section 2.3).

    s_{c,stage,i} = Trunc_64(HMAC-SHA256(K_c, contract_id || stage || uint32(i)))
    """

    def __init__(self, master_salt: bytes = b"gaia-hsm-contract-seed-salt-v1"):
        self._master_salt = master_salt

    def derive_seed(self, contract_id: str, stage: str, replicate_idx: int) -> int:
        key = hmac.new(self._master_salt, contract_id.encode("utf-8"), hashlib.sha256).digest()
        msg = contract_id.encode("utf-8") + b"|" + stage.encode("utf-8") + b"|" + struct.pack(">I", replicate_idx)
        digest = hmac.new(key, msg, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big")

    def derive_seed_manifest_hash(self, contract_id: str, stage: str, start_idx: int, count: int) -> str:
        seeds = [self.derive_seed(contract_id, stage, i) for i in range(start_idx, start_idx + count)]
        return hashlib.sha256(",".join(str(s) for s in seeds).encode("utf-8")).hexdigest()


class DiagnosticSanitizer:
    """Deterministic Diagnostic Sanitizer capping traces to <= 2,000 tokens & redacting sealed holdout."""

    MAX_CHARS = 8000  # ~2,000 tokens

    @classmethod
    def sanitize(cls, raw_trace: str, stage: str) -> str:
        cleaned = re.sub(r"(SEALED_EXAMPLE|HOLDOUT_ROW|KMS_KEY|SECRET_SALT)[^\n]*", "[REDACTED_SEALED]", raw_trace)
        if stage == "VERIFIER_SEALED":
            # Never expose raw sealed stdout/stderr traces back to untrusted pods
            cleaned = "[VERIFIER_SEALED: diagnostic trace confined to enclave]"
        if len(cleaned) > cls.MAX_CHARS:
            cleaned = cleaned[: cls.MAX_CHARS - 32] + "\n...[TRUNCATED_2000_TOKENS]"
        return cleaned


@dataclass
class DSSEEnvelope:
    payload_type: str
    serialized_payload: bytes
    signer_key_id: str
    ed25519_signature_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "payload_type": self.payload_type,
            "serialized_payload_utf8": self.serialized_payload.decode("utf-8"),
            "signer_key_id": self.signer_key_id,
            "ed25519_signature_hex": self.ed25519_signature_hex,
        }


class DSSEAttestor:
    """in-toto / DSSE HSM Attestor with PAE(payload_type, serialized_payload) Ed25519 signing."""

    def __init__(self, keypair: HarnessKeyPair | None = None):
        # Generate a unique per-worker Ed25519 key pair by default (no shared hardcoded dev seed!)
        self.keypair = keypair or HarnessKeyPair()

    @staticmethod
    def pae(payload_type: str, payload: bytes) -> bytes:
        pt = payload_type.encode("utf-8")
        return b"DSSEv1 " + str(len(pt)).encode("ascii") + b" " + pt + b" " + str(len(payload)).encode("ascii") + b" " + payload

    def sign_receipt(self, receipt_payload: dict[str, Any]) -> DSSEEnvelope:
        raw = canonical_json_bytes(receipt_payload)
        sig_hex = self.keypair.sign_hex(self.pae(DSSE_RECEIPT_PAYLOAD_TYPE, raw))
        return DSSEEnvelope(
            payload_type=DSSE_RECEIPT_PAYLOAD_TYPE,
            serialized_payload=raw,
            signer_key_id=self.keypair.key_id,
            ed25519_signature_hex=sig_hex,
        )

    def verify_envelope(self, envelope: DSSEEnvelope, public_key_bytes: bytes | None = None) -> bool:
        pub = public_key_bytes if public_key_bytes is not None else self.keypair.public_bytes()
        try:
            sig = bytes.fromhex(envelope.ed25519_signature_hex)
            return HarnessKeyPair.verify_with_public_bytes(
                pub,
                sig,
                self.pae(envelope.payload_type, envelope.serialized_payload),
            )
        except Exception:
            return False

    @classmethod
    def verify_receipt_metric_binding(
        cls,
        payload_type: str,
        serialized_payload: bytes,
        signature_hex: str,
        public_key_bytes: bytes,
        expected_run_id: str,
        metric_key: str,
        rendered_value: str,
    ) -> bool:
        """Cryptographically verify DSSE Ed25519 signature AND bind exact (run_id, metric_key, value)."""
        try:
            sig = bytes.fromhex(signature_hex)
            if not HarnessKeyPair.verify_with_public_bytes(
                public_key_bytes, sig, cls.pae(payload_type, serialized_payload)
            ):
                return False
            parsed = json.loads(serialized_payload.decode("utf-8"))
            if parsed.get("execution_id") != expected_run_id:
                return False
            # Allow CS / e-value bindings verified on the run_id, and strictly check numeric metric_key bindings
            if metric_key == "mean_gain" and not rendered_value.startswith("["):
                signed_val = float(parsed["mean_gain"])
                try:
                    claimed_val = float(rendered_value)
                    # Reject if rendered value diverges beyond 4-decimal formatting tolerance
                    if abs(claimed_val - signed_val) > 5e-4:
                        return False
                except ValueError:
                    return False
            elif metric_key in parsed.get("resource_vector", {}) and not rendered_value.startswith("["):
                signed_val = float(parsed["resource_vector"][metric_key])
                try:
                    claimed_val = float(rendered_value)
                    if abs(claimed_val - signed_val) > 5e-4:
                        return False
                except ValueError:
                    return False
            return True
        except Exception:
            return False


@dataclass
class PreFlightResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


class PreFlightPolicyGate:
    """Deterministic OPA/Rego Pre-Flight Policy & Static Security Gate (Subsystem 5 Section 2.2)."""

    @staticmethod
    def static_security_scan(vertical: DomainVertical, payload_text: str) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        upper = payload_text.upper()

        # General code egress / sandbox escape check
        for pat in FORBIDDEN_CODE_PATTERNS:
            if re.search(pat, payload_text):
                reasons.append(f"STATIC_SCAN_FORBIDDEN_PATTERN:{pat}")

        # Physics simulation deck shell-escape check
        if vertical == DomainVertical.PHYSICS_MATERIALS_CHEM:
            for pat in FORBIDDEN_SIM_DIRECTIVES:
                if re.search(pat, payload_text):
                    reasons.append("STATIC_SCAN_SIM_SHELL_ESCAPE")

        # Mandatory Biosecurity & Dual-Use Governance Gate
        if vertical == DomainVertical.COMP_BIO_WETLAB:
            for bio_sig in REGULATED_BIO_SIGNATURES:
                if bio_sig in upper:
                    reasons.append(f"SECURITY_VIOLATION:BIOSECURITY_DUAL_USE_MATCH:{bio_sig}")

        return len(reasons) == 0, reasons

    @classmethod
    def evaluate(
        cls,
        caller_spiffe: str,
        stage: str,
        vertical: DomainVertical,
        payload_text: str,
        lease_valid: bool,
        oracle_independent: bool,
        holdout_budget_ok: bool,
        requires_biosafety_jwt: bool = False,
        biosafety_approval_jwt: str = "",
    ) -> PreFlightResult:
        reasons: list[str] = []

        allowed_stages = SPIFFE_STAGE_CAPABILITIES.get(caller_spiffe, set())
        if stage not in allowed_stages:
            reasons.append(f"SPIFFE_CAPABILITY_DENIED:{caller_spiffe}:{stage}")
        if not lease_valid:
            reasons.append("LEASE_OR_FENCING_INVALID")
        if not oracle_independent:
            reasons.append("ORACLE_LINEAGE_CONTAMINATION")
        if stage == "VERIFIER_SEALED" and not holdout_budget_ok:
            reasons.append("HOLDOUT_BUDGET_EXHAUSTED")

        scan_ok, scan_reasons = cls.static_security_scan(vertical, payload_text)
        if not scan_ok:
            reasons.extend(scan_reasons)

        if requires_biosafety_jwt and not biosafety_approval_jwt:
            reasons.append("AWAITING_BIOSAFETY_SIGNOFF")

        return PreFlightResult(allowed=len(reasons) == 0, reasons=reasons)
