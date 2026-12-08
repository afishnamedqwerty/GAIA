from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from GAIA_engine.models import DomainVertical, canonical_json_bytes, new_id, sha256_hex


class LawProvenance(str, Enum):
    REPORTED = "REPORTED"
    DERIVED = "DERIVED"
    STANDARD = "STANDARD"
    ASSUMED = "ASSUMED"


class FeasibilityStatus(str, Enum):
    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"
    MISSING_DATA = "MISSING_DATA"


class ProofDisposition(str, Enum):
    VERIFIED = "VERIFIED"
    COUNTEREXAMPLE = "COUNTEREXAMPLE"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class TypedPort:
    """FormalGen typed physical/mathematical interface port.

    Equal units do NOT imply equivalent semantic meaning (e.g., shear stress vs. hydrostatic pressure
    both have Pa, but differ in quantity_id/meaning/frame). Composition requires exact semantic agreement
    or an explicit TypedAdapterMap.
    """
    port_id: str
    quantity_id: str
    semantic_meaning: str
    dimension: str  # e.g. "M L^-1 T^-2", "dimensionless", "L T^-1"
    unit: str       # e.g. "Pa", "N/m", "K", "1"
    shape: tuple[int, ...] = ()
    frame: str = "lab_cartesian"
    sign_convention: str = "positive_outward"
    domain_min: float | None = None
    domain_max: float | None = None
    representation: str = "real_scalar"

    def to_dict(self) -> dict[str, Any]:
        return {
            "port_id": self.port_id,
            "quantity_id": self.quantity_id,
            "semantic_meaning": self.semantic_meaning,
            "dimension": self.dimension,
            "unit": self.unit,
            "shape": list(self.shape),
            "frame": self.frame,
            "sign_convention": self.sign_convention,
            "domain_min": self.domain_min,
            "domain_max": self.domain_max,
            "representation": self.representation,
        }


@dataclass(frozen=True)
class ComponentLaw:
    law_id: str
    expression: str
    provenance: LawProvenance
    assumptions: tuple[str, ...] = ()
    source_span_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "law_id": self.law_id,
            "expression": self.expression,
            "provenance": self.provenance.value,
            "assumptions": list(self.assumptions),
            "source_span_id": self.source_span_id,
        }


@dataclass(frozen=True)
class TypedAdapterMap:
    """Explicit semantic/unit/frame transfer map between two TypedPorts."""
    adapter_id: str
    src_quantity_id: str
    dst_quantity_id: str
    src_unit: str
    dst_unit: str
    scale_factor: float = 1.0
    offset: float = 0.0
    frame_transform: str = "identity"
    justified_by_law: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "src_quantity_id": self.src_quantity_id,
            "dst_quantity_id": self.dst_quantity_id,
            "src_unit": self.src_unit,
            "dst_unit": self.dst_unit,
            "scale_factor": self.scale_factor,
            "offset": self.offset,
            "frame_transform": self.frame_transform,
            "justified_by_law": self.justified_by_law,
        }


@dataclass
class MechanismRevision:
    """Versioned FormalGen mechanism carrying typed ports, laws, parameter domains, and assumptions."""
    mechanism_id: str
    revision: int
    vertical: DomainVertical
    name: str
    source_work_id: str
    source_span_id: str
    input_ports: tuple[TypedPort, ...]
    output_ports: tuple[TypedPort, ...]
    component_laws: tuple[ComponentLaw, ...]
    parameter_domains: dict[str, tuple[float, float]] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    reference_model_digest: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def digest(self) -> str:
        return sha256_hex(
            canonical_json_bytes(
                {
                    "mechanism_id": self.mechanism_id,
                    "revision": self.revision,
                    "vertical": self.vertical.value,
                    "inputs": [p.to_dict() for p in self.input_ports],
                    "outputs": [p.to_dict() for p in self.output_ports],
                    "laws": [l.to_dict() for l in self.component_laws],
                    "parameter_domains": {k: list(v) for k, v in sorted(self.parameter_domains.items())},
                    "assumptions": list(self.assumptions),
                }
            )
        )


@dataclass
class CompositionRevision:
    """Checked composition of two or more MechanismRevisions with port wiring and feasibility witness."""
    composition_id: str
    parent_mechanism_digests: tuple[str, ...]
    wired_ports: tuple[tuple[str, str], ...]  # (src_port_id, dst_port_id)
    adapters_used: tuple[TypedAdapterMap, ...]
    shared_parameter_domains: dict[str, tuple[float, float]]
    feasibility_status: FeasibilityStatus
    feasibility_witness: dict[str, float] = field(default_factory=dict)
    incompatibility_reasons: tuple[str, ...] = ()
    omitted_nonlinear_constraints: tuple[str, ...] = ()
    mutation_lineage: str = "compose_serial"
    created_at: float = field(default_factory=time.time)

    @property
    def digest(self) -> str:
        return sha256_hex(
            canonical_json_bytes(
                {
                    "composition_id": self.composition_id,
                    "parents": list(self.parent_mechanism_digests),
                    "wired_ports": [list(x) for x in self.wired_ports],
                    "adapters": [a.to_dict() for a in self.adapters_used],
                    "status": self.feasibility_status.value,
                }
            )
        )


@dataclass
class ProofObligation:
    """Frozen mathematical proof obligation dispatched to an isolated Lean / formal checker."""
    obligation_id: str
    parent_composition_digest: str
    property_name: str
    frozen_statement: str
    model_definition_digest: str
    assumptions_digest: str
    toolchain_version: str = "lean4.12.0-formalgen-v1"
    allowed_axioms: tuple[str, ...] = ("propext", "Classical.choice", "Quot.sound")
    checker_capability_id: str = "lean-formal-checker"
    nonvacuous_domain_required: bool = True
    timeout_sec: int = 120
    created_at: float = field(default_factory=time.time)

    @property
    def digest(self) -> str:
        return sha256_hex(
            canonical_json_bytes(
                {
                    "obligation_id": self.obligation_id,
                    "composition": self.parent_composition_digest,
                    "property": self.property_name,
                    "statement": self.frozen_statement,
                    "model_def": self.model_definition_digest,
                    "assumptions": self.assumptions_digest,
                    "toolchain": self.toolchain_version,
                    "allowed_axioms": list(self.allowed_axioms),
                }
            )
        )


@dataclass
class ProofCertificate:
    """Replayable formal certificate scoped strictly to its exact statement, assumptions, and toolchain."""
    certificate_id: str
    obligation_id: str
    obligation_digest: str
    disposition: ProofDisposition
    proof_bytes_digest: str
    checker_identity: str
    toolchain_fingerprint: str
    axioms_used: tuple[str, ...]
    parent_certificate_ids: tuple[str, ...] = ()
    replay_receipt_signature: str = ""
    counterexample_witness: dict[str, Any] | None = None
    unresolved_reason: str = ""
    created_at: float = field(default_factory=time.time)


@dataclass
class PredictionEvaluationLink:
    """Separates a formal proof certificate from an independent empirical/simulation test of its prediction.

    A valid mathematical theorem under an approximate model can legitimately coexist with an empirical
    disagreement (falsified prediction) without invalidating the mathematical derivation or conflating
    proof with physical measurement.
    """
    link_id: str
    certificate_id: str
    empirical_claim_id: str
    prediction_summary: str
    protocol_id: str
    formal_disposition: ProofDisposition
    empirical_status: str  # VERIFIED_CLAIM | FALSIFIED_PATH | UNDERDETERMINED_STALLED
    model_mismatch_detected: bool
    calibration_notes: str = ""
    created_at: float = field(default_factory=time.time)


def check_port_compatibility(
    src_port: TypedPort,
    dst_port: TypedPort,
    adapter: TypedAdapterMap | None = None,
) -> tuple[bool, list[str], tuple[float | None, float | None]]:
    """Verify semantic, dimensional, unit, shape, frame, sign, and interval-domain compatibility."""
    reasons: list[str] = []

    if adapter is not None:
        if adapter.src_quantity_id != src_port.quantity_id or adapter.dst_quantity_id != dst_port.quantity_id:
            reasons.append(
                f"ADAPTER_QUANTITY_MISMATCH:{adapter.src_quantity_id}->{adapter.dst_quantity_id}"
            )
        if adapter.src_unit != src_port.unit or adapter.dst_unit != dst_port.unit:
            reasons.append(f"ADAPTER_UNIT_MISMATCH:{adapter.src_unit}->{adapter.dst_unit}")
    else:
        if src_port.quantity_id != dst_port.quantity_id:
            reasons.append(
                f"SEMANTIC_QUANTITY_MISMATCH:{src_port.quantity_id}!={dst_port.quantity_id} "
                f"(equal unit '{src_port.unit}' does not imply semantic equivalence)"
            )
        if src_port.dimension != dst_port.dimension:
            reasons.append(f"DIMENSION_MISMATCH:{src_port.dimension}!={dst_port.dimension}")
        if src_port.unit != dst_port.unit:
            reasons.append(f"UNIT_MISMATCH:{src_port.unit}!={dst_port.unit}")
        if src_port.frame != dst_port.frame:
            reasons.append(f"FRAME_MISMATCH:{src_port.frame}!={dst_port.frame}")
        if src_port.sign_convention != dst_port.sign_convention:
            reasons.append(f"SIGN_CONVENTION_MISMATCH:{src_port.sign_convention}!={dst_port.sign_convention}")

    if src_port.shape != dst_port.shape:
        reasons.append(f"SHAPE_MISMATCH:{src_port.shape}!={dst_port.shape}")

    # Transform source interval domain through adapter if provided, then intersect with destination domain
    lo = src_port.domain_min
    hi = src_port.domain_max
    if adapter is not None:
        if lo is not None:
            lo = adapter.scale_factor * lo + adapter.offset
        if hi is not None:
            hi = adapter.scale_factor * hi + adapter.offset
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo

    eff_lo = max(x for x in (lo, dst_port.domain_min) if x is not None) if (lo is not None or dst_port.domain_min is not None) else None
    eff_hi = min(x for x in (hi, dst_port.domain_max) if x is not None) if (hi is not None or dst_port.domain_max is not None) else None

    if eff_lo is not None and eff_hi is not None and eff_lo > eff_hi:
        reasons.append(f"PORT_DOMAIN_DISJOINT:[{lo},{hi}] cap [{dst_port.domain_min},{dst_port.domain_max}] = empty")

    return len(reasons) == 0, reasons, (eff_lo, eff_hi)


def compose_and_screen_mechanisms(
    upstream: MechanismRevision,
    downstream: MechanismRevision,
    port_wiring: Sequence[tuple[str, str]],
    adapters: Mapping[tuple[str, str], TypedAdapterMap] | None = None,
    linear_constraints: Sequence[tuple[str, float, float]] = (),
    omitted_nonlinear_constraints: Sequence[str] = (),
) -> CompositionRevision:
    """FormalGen compatibility + interval/linear feasibility screen before dispatching Lean or simulation."""
    adapters = adapters or {}
    up_ports = {p.port_id: p for p in upstream.output_ports}
    dn_ports = {p.port_id: p for p in downstream.input_ports}

    reasons: list[str] = []
    adapters_used: list[TypedAdapterMap] = []

    if not port_wiring:
        return CompositionRevision(
            composition_id=new_id("comp"),
            parent_mechanism_digests=(upstream.digest, downstream.digest),
            wired_ports=(),
            adapters_used=(),
            shared_parameter_domains={},
            feasibility_status=FeasibilityStatus.MISSING_DATA,
            incompatibility_reasons=("NO_PORT_WIRING_SPECIFIED",),
            omitted_nonlinear_constraints=tuple(omitted_nonlinear_constraints),
        )

    # 1. Typed port agreement
    for src_pid, dst_pid in port_wiring:
        if src_pid not in up_ports or dst_pid not in dn_ports:
            return CompositionRevision(
                composition_id=new_id("comp"),
                parent_mechanism_digests=(upstream.digest, downstream.digest),
                wired_ports=tuple(port_wiring),
                adapters_used=tuple(adapters_used),
                shared_parameter_domains={},
                feasibility_status=FeasibilityStatus.MISSING_DATA,
                incompatibility_reasons=(f"MISSING_PORT:{src_pid}->{dst_pid}",),
                omitted_nonlinear_constraints=tuple(omitted_nonlinear_constraints),
            )
        ad = adapters.get((src_pid, dst_pid))
        if ad is not None:
            adapters_used.append(ad)
        ok, port_reasons, _ = check_port_compatibility(up_ports[src_pid], dn_ports[dst_pid], adapter=ad)
        if not ok:
            reasons.extend(port_reasons)

    # 2. Shared parameter domain intersection + optional bounds constraints
    shared_domains: dict[str, tuple[float, float]] = {}
    all_params = set(upstream.parameter_domains.keys()) | set(downstream.parameter_domains.keys())
    for p_name in sorted(all_params):
        dom_u = upstream.parameter_domains.get(p_name)
        dom_d = downstream.parameter_domains.get(p_name)
        if dom_u and dom_d:
            lo = max(dom_u[0], dom_d[0])
            hi = min(dom_u[1], dom_d[1])
            if lo > hi:
                reasons.append(f"SHARED_PARAM_UNSAT:{p_name}:[{dom_u[0]},{dom_u[1]}] cap [{dom_d[0]},{dom_d[1]}] = empty")
            else:
                shared_domains[p_name] = (lo, hi)
        else:
            shared_domains[p_name] = dom_u or dom_d  # type: ignore[assignment]

    for p_name, c_lo, c_hi in linear_constraints:
        if p_name in shared_domains:
            lo = max(shared_domains[p_name][0], c_lo)
            hi = min(shared_domains[p_name][1], c_hi)
            if lo > hi:
                reasons.append(f"CONSTRAINT_UNSAT:{p_name}:[{lo},{hi}]")
            else:
                shared_domains[p_name] = (lo, hi)
        else:
            if c_lo > c_hi:
                reasons.append(f"CONSTRAINT_UNSAT:{p_name}:[{c_lo},{c_hi}]")
            else:
                shared_domains[p_name] = (c_lo, c_hi)

    if reasons:
        return CompositionRevision(
            composition_id=new_id("comp"),
            parent_mechanism_digests=(upstream.digest, downstream.digest),
            wired_ports=tuple(port_wiring),
            adapters_used=tuple(adapters_used),
            shared_parameter_domains=shared_domains,
            feasibility_status=FeasibilityStatus.UNSAT,
            incompatibility_reasons=tuple(reasons),
            omitted_nonlinear_constraints=tuple(omitted_nonlinear_constraints),
        )

    # Construct nonvacuous interior feasibility witness
    witness = {k: 0.5 * (lo + hi) for k, (lo, hi) in shared_domains.items() if math.isfinite(lo) and math.isfinite(hi)}
    status = FeasibilityStatus.UNKNOWN if omitted_nonlinear_constraints and not witness else FeasibilityStatus.SAT

    return CompositionRevision(
        composition_id=new_id("comp"),
        parent_mechanism_digests=(upstream.digest, downstream.digest),
        wired_ports=tuple(port_wiring),
        adapters_used=tuple(adapters_used),
        shared_parameter_domains=shared_domains,
        feasibility_status=status,
        feasibility_witness=witness,
        omitted_nonlinear_constraints=tuple(omitted_nonlinear_constraints),
    )
