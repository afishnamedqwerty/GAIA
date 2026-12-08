from __future__ import annotations

import argparse
import asyncio
import json
import sys

from CV_execution_harness.contracts import DomainVertical, TrustTier, new_id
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
) -> bool:
    import aiohttp

    url = f"{cluster_url.rstrip('/')}/v1/harnesses/register"
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    payload = {
        "harness_id": harness_id,
        "endpoint_url": advertise_url,
        "verticals": verticals,
        "trust_tier": trust_tier,
        "public_key_hex": public_key_hex,
        "signer_key_id": signer_key_id,
        "evidence_modes": evidence_modes,
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers, timeout=10) as resp:
                return resp.status == 200
    except Exception:
        return False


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
        help="Comma-separated DomainVerticals supported on this host (default: all).",
    )
    p.add_argument(
        "--trust-tier",
        choices=[t.value for t in TrustTier],
        default=TrustTier.UNTRUSTED_WORKER.value,
        help="Worker trust tier: UNTRUSTED_WORKER (Scout/Finisher) or SEALED_VERIFIER (Tier 4C).",
    )
    p.add_argument("--auth-token", default="", help="Bearer token for cluster enrollment & request auth.")
    p.add_argument("--enforce-remote-preflight", action="store_true", help="Enforce cluster-authoritative HTTP preflight.")
    p.add_argument(
        "--real-ml-executor",
        action="store_true",
        help="Use RealPythonMLBenchmarkAdapter (MEASURED_REAL isolated subprocess) for ML_AI_SYSTEMS.",
    )
    p.add_argument("--run-chaos-canaries", action="store_true", help="Run 6-canary Epistemic Chaos Suite and exit.")
    p.add_argument("--heartbeat-interval-s", type=float, default=15.0)
    return p


async def run_server(args: argparse.Namespace) -> None:
    harness_id = args.harness_id or new_id("harness")
    cluster_url = args.cluster_url or None
    trust_tier = TrustTier(args.trust_tier)
    enabled_verticals = (
        [DomainVertical(v.strip()) for v in args.verticals.split(",") if v.strip()]
        if args.verticals
        else list(DomainVertical)
    )

    preflight = (
        RemoteClusterPreFlightClient(cluster_url, auth_token=args.auth_token)
        if (cluster_url and args.enforce_remote_preflight)
        else None
    )
    harness = CrossVerticalExecutionHarness(
        preflight_provider=preflight,
        enforce_leases=bool(args.enforce_remote_preflight),
        executor_id=harness_id,
        trust_tier=trust_tier,
        enabled_verticals=enabled_verticals,
        enable_real_ml_executor=bool(args.real_ml_executor),
    )

    if args.run_chaos_canaries:
        report = run_epistemic_chaos_canary_suite(harness)
        print(json.dumps(report, indent=2))
        if not report["all_passed"]:
            sys.exit(1)
        return

    # Startup chaos canaries run on an isolated local policy clone so cold boot never deadlocks on cluster reachability
    startup_canaries = run_epistemic_chaos_canary_suite(harness)
    if not startup_canaries["all_passed"]:
        print(
            json.dumps({"error": "STARTUP_CHAOS_CANARY_FAILED", "report": startup_canaries}, indent=2),
            file=sys.stderr,
        )
        sys.exit(1)

    auth_map = {}
    if args.auth_token:
        # Derive authoritative role from worker trust tier + bearer token
        role = "verifier" if trust_tier == TrustTier.SEALED_VERIFIER else "orchestrator"
        auth_map[args.auth_token] = role

    server = HarnessHTTPServer(harness, host=args.host, port=args.port, auth_tokens=auth_map)
    bound_url = await server.start()
    advertise_url = args.advertise_url or (
        f"http://127.0.0.1:{args.port}" if args.host in ("0.0.0.0", "::") else bound_url
    )
    tel = harness.telemetry_summary()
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
            auth_token=args.auth_token,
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
                    auth_token=args.auth_token,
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
