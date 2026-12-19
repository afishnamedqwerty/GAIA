from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from CV_execution_harness.contracts import (
    DomainVertical,
    ElasticityClass,
    TrustTier,
    VERTICAL_ADAPTER_CATALOG,
    new_id,
    resolve_vertical_tokens,
)
from CV_execution_harness.gateway import (
    CrossVerticalExecutionHarness,
    HarnessHTTPServer,
    RemoteClusterPreFlightClient,
    run_epistemic_chaos_canary_suite,
)


async def register_with_cluster(
    cluster_url: str,
    harness_id: str,
    advertise_url: str,
    verticals: list[str],
    trust_tier: str,
    public_key_hex: str,
    signer_key_id: str,
    evidence_modes: dict[str, str],
    auth_token: str = "",
    capability_meta: dict[str, object] | None = None,
) -> bool:
    import aiohttp

    url = f"{cluster_url.rstrip('/')}/v1/harnesses/register"
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    payload: dict[str, object] = {
        "harness_id": harness_id,
        "endpoint_url": advertise_url,
        "verticals": verticals,
        "trust_tier": trust_tier,
        "public_key_hex": public_key_hex,
        "signer_key_id": signer_key_id,
        "evidence_modes": evidence_modes,
    }
    if capability_meta:
        payload.update(capability_meta)
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers, timeout=10) as resp:
                return resp.status == 200
    except Exception:
        return False


def _resolve_auth_token(args: argparse.Namespace) -> str:
    """Prefer secret file or environment variable over raw CLI argv."""
    if getattr(args, "auth_token_file", ""):
        return Path(args.auth_token_file).read_text(encoding="utf-8").strip()
    if getattr(args, "auth_token", ""):
        return str(args.auth_token).strip()
    return os.environ.get("GAIA_AUTH_TOKEN", "").strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Standalone GAIA Cross-Vertical Execution Harness (Subsystem 5)."
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    p.add_argument("--port", type=int, default=8765, help="Bind port.")
    p.add_argument(
        "--advertise-url",
        default="",
        help="Externally routable URL advertised to the cluster (required when binding 0.0.0.0 across hosts).",
    )
    p.add_argument("--harness-id", default="", help="Unique worker executor ID.")
    p.add_argument("--cluster-url", default="", help="Meta-Controller Swarm Cluster HTTP URL.")
    p.add_argument(
        "--verticals",
        default="",
        help="Comma-separated verticals or aliases: ml,physics,bio,systems,formal,all (default: all).",
    )
    p.add_argument(
        "--trust-tier",
        choices=[t.value for t in TrustTier],
        default=TrustTier.UNTRUSTED_WORKER.value,
        help="Worker trust tier: UNTRUSTED_WORKER (Scout/Finisher) or SEALED_VERIFIER (Tier 4C).",
    )
    p.add_argument("--capability-profile", default="", help="Explicit enrolled capability profile ID.")
    p.add_argument("--profile-version", type=int, default=1, help="Capability profile version.")
    p.add_argument("--hardware-class", default="cpu-standard", help="Advertised hardware class (e.g. gpu-h100, cpu-standard).")
    p.add_argument("--accelerator-class", default="none", help="Accelerator class (e.g. nvidia-h100, none).")
    p.add_argument("--isolation-class", default="python-isolated-subprocess", help="Sandbox isolation class.")
    p.add_argument("--memory-mib", type=int, default=4096, help="Available memory envelope in MiB.")
    p.add_argument("--cpu-cores", type=int, default=4, help="Available CPU cores.")
    p.add_argument("--max-concurrency", type=int, default=4, help="Maximum concurrent executions.")
    p.add_argument(
        "--elasticity-class",
        choices=[e.value for e in ElasticityClass],
        default="",
        help="Compute elasticity class: FUNGIBLE_ELASTIC (Class A), NON_FUNGIBLE_EXCLUSIVE (Class B), or SEALED_ONLY (Class C).",
    )
    p.add_argument("--gpu-count", type=int, default=0, help="Number of GPUs attached to this harness host.")
    p.add_argument("--gpu-vram-mib", type=int, default=0, help="Total GPU VRAM in MiB across attached GPUs.")
    p.add_argument(
        "--exclusive-device-lock",
        action="store_true",
        help="Enforce exclusive non-preemptible device lock (Class B: Franka arm, wet-lab assay, bare-metal perf).",
    )
    p.add_argument("--data-policy-id", default="public-benchmark-v1", help="Approved data access policy ID.")
    p.add_argument("--auth-token", default="", help="Bearer token (prefer --auth-token-file or GAIA_AUTH_TOKEN env var).")
    p.add_argument("--auth-token-file", default="", help="Path to file containing Bearer auth token.")
    p.add_argument("--enforce-remote-preflight", action="store_true", help="Enforce cluster-authoritative HTTP preflight.")
    p.add_argument(
        "--production-strict",
        action="store_true",
        help="Fail closed at startup if remote preflight, cluster URL, credentials, or routable advertise URL are missing.",
    )
    p.add_argument(
        "--real-ml-executor",
        action="store_true",
        help="Use RealPythonMLBenchmarkAdapter (MEASURED_REAL isolated subprocess) for ML_AI_SYSTEMS.",
    )
    p.add_argument(
        "--real-formal-executor",
        action="store_true",
        help="Use RealFormalProofAdapter (MEASURED_REAL / FORMAL_CERTIFICATE) for FORMAL_MATH_PROOFS.",
    )
    p.add_argument("--run-chaos-canaries", action="store_true", help="Run 6-canary Epistemic Chaos Suite and exit.")
    p.add_argument("--print-capability-manifest", action="store_true", help="Print JSON capability manifest for chosen vertical(s) and exit.")
    p.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    return p


async def run_server(args: argparse.Namespace) -> None:
    harness_id = args.harness_id or new_id("harness")
    cluster_url = args.cluster_url or None
    trust_tier = TrustTier(args.trust_tier)
    auth_token = _resolve_auth_token(args)
    enabled_verticals = resolve_vertical_tokens(args.verticals)

    # Auto-enable measured adapters when a single measured-capable vertical is installed/selected unless disabled
    real_ml = bool(args.real_ml_executor)
    real_formal = bool(args.real_formal_executor)

    preflight = (
        RemoteClusterPreFlightClient(cluster_url, auth_token=auth_token)
        if (cluster_url and args.enforce_remote_preflight)
        else None
    )
    el_class = ElasticityClass(args.elasticity_class) if args.elasticity_class else None
    harness = CrossVerticalExecutionHarness(
        preflight_provider=preflight,
        enforce_leases=bool(args.enforce_remote_preflight),
        executor_id=harness_id,
        trust_tier=trust_tier,
        enabled_verticals=enabled_verticals,
        enable_real_ml_executor=real_ml,
        enable_real_formal_executor=real_formal,
        profile_id=args.capability_profile,
        profile_version=args.profile_version,
        elasticity_class=el_class,
        gpu_count=args.gpu_count,
        gpu_vram_mib=args.gpu_vram_mib,
        exclusive_device_lock=bool(args.exclusive_device_lock),
    )

    if args.print_capability_manifest:
        tel = harness.telemetry_summary()
        manifest = {
            "harness_id": harness_id,
            "trust_tier": trust_tier.value,
            "elasticity_class": tel["elasticity_class"],
            "exclusive_device_lock": tel["exclusive_device_lock"],
            "gpu_count": tel["gpu_count"],
            "gpu_vram_mib": tel["gpu_vram_mib"],
            "profile_id": args.capability_profile or (
                VERTICAL_ADAPTER_CATALOG.get(args.verticals.strip().lower(), {}).get("default_profile_id", "multi-vertical-default")
            ),
            "profile_version": args.profile_version,
            "verticals": sorted(tel["adapters"].keys()),
            "evidence_modes": tel["adapters"],
            "hardware_class": args.hardware_class,
            "accelerator_class": args.accelerator_class,
            "isolation_class": args.isolation_class,
            "memory_mib": args.memory_mib,
            "cpu_cores": args.cpu_cores,
            "max_concurrency": args.max_concurrency,
            "data_policy_id": args.data_policy_id,
            "signer_key_id": tel["signer_key_id"],
            "signer_public_key_hex": tel["signer_public_key_hex"],
        }
        print(json.dumps(manifest, indent=2))
        return

    if args.run_chaos_canaries:
        report = run_epistemic_chaos_canary_suite(harness)
        print(json.dumps(report, indent=2))
        if not report["all_passed"]:
            sys.exit(1)
        return

    # Production strict startup gate (audit_revision.md §3.1 & §8)
    if args.production_strict:
        errors: list[str] = []
        if not cluster_url:
            errors.append("PRODUCTION_STRICT_ERROR: --cluster-url is required")
        if not args.enforce_remote_preflight:
            errors.append("PRODUCTION_STRICT_ERROR: --enforce-remote-preflight is required")
        if not auth_token:
            errors.append("PRODUCTION_STRICT_ERROR: auth token (--auth-token-file or GAIA_AUTH_TOKEN) is required")
        if args.host in ("0.0.0.0", "::") and not args.advertise_url:
            errors.append("PRODUCTION_STRICT_ERROR: --advertise-url is required when binding 0.0.0.0/::")
        if errors:
            for e in errors:
                print(f"[GAIA-HARNESS] {e}", file=sys.stderr)
            sys.exit(2)

    # Startup chaos canaries run on an isolated local policy clone so cold boot never deadlocks on cluster reachability
    startup_canaries = run_epistemic_chaos_canary_suite(harness)
    if not startup_canaries["all_passed"]:
        print(
            json.dumps({"error": "STARTUP_CHAOS_CANARY_FAILED", "report": startup_canaries}, indent=2),
            file=sys.stderr,
        )
        sys.exit(1)

    auth_map = {}
    if auth_token:
        role = "verifier" if trust_tier == TrustTier.SEALED_VERIFIER else "worker"
        auth_map[auth_token] = role

    server = HarnessHTTPServer(harness, host=args.host, port=args.port, auth_tokens=auth_map)
    bound_url = await server.start()
    advertise_url = args.advertise_url or (
        f"http://127.0.0.1:{args.port}" if args.host in ("0.0.0.0", "::") else bound_url
    )
    tel = harness.telemetry_summary()
    cap_meta = {
        "profile_id": args.capability_profile,
        "profile_version": args.profile_version,
        "hardware_class": args.hardware_class,
        "accelerator_class": args.accelerator_class,
        "isolation_class": args.isolation_class,
        "memory_mib": args.memory_mib,
        "cpu_cores": args.cpu_cores,
        "max_concurrency": args.max_concurrency,
        "data_policy_id": args.data_policy_id,
        "elasticity_class": tel["elasticity_class"],
        "gpu_count": tel["gpu_count"],
        "gpu_vram_mib": tel["gpu_vram_mib"],
        "exclusive_device_lock": tel["exclusive_device_lock"],
    }
    print(
        f"[GAIA-HARNESS] {harness_id} tier={trust_tier.value} bound={bound_url} advertise={advertise_url} "
        f"verticals={sorted(tel['adapters'].keys())} remote_preflight={bool(preflight)} "
        f"chaos_canary_catch={startup_canaries['catch_rate']*100:.1f}%",
        file=sys.stderr,
    )

    if cluster_url:
        ok = await register_with_cluster(
            cluster_url=cluster_url,
            harness_id=harness_id,
            advertise_url=advertise_url,
            verticals=sorted(tel["adapters"].keys()),
            trust_tier=trust_tier.value,
            public_key_hex=tel["signer_public_key_hex"],
            signer_key_id=tel["signer_key_id"],
            evidence_modes=tel["adapters"],
            auth_token=auth_token,
            capability_meta=cap_meta,
        )
        print(
            f"[GAIA-HARNESS] Cluster enrollment at {cluster_url}: {'CONNECTED' if ok else 'PENDING_RETRY'}",
            file=sys.stderr,
        )

    try:
        while True:
            await asyncio.sleep(args.heartbeat_interval_s)
            if cluster_url:
                await register_with_cluster(
                    cluster_url=cluster_url,
                    harness_id=harness_id,
                    advertise_url=advertise_url,
                    verticals=sorted(tel["adapters"].keys()),
                    trust_tier=trust_tier.value,
                    public_key_hex=tel["signer_public_key_hex"],
                    signer_key_id=tel["signer_key_id"],
                    evidence_modes=tel["adapters"],
                    auth_token=auth_token,
                    capability_meta=cap_meta,
                )
    except KeyboardInterrupt:
        print("\n[GAIA-HARNESS] Shutting down cleanly...", file=sys.stderr)
    finally:
        await server.stop()


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
