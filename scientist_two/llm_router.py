from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

from GAIA_engine.models import deterministic_embed


class AutonomousResearchLLMRouter:
    """Structured research LLM router for autonomous offline/simulation execution.

    Synthesizes realistic, domain-grounded limitations, orthogonal seed ideas,
    multi-component intervention patches, trace-driven evolutions, ablation prunings,
    macro-only LaTeX manuscripts, 4-persona peer reviews, rebuttals, and meta-reviews.
    Can be swapped with OpenAICompatibleLLMRouter when an external LLM endpoint is configured.
    """

    def __init__(self, seed: int = 42, token_cost_fast: float = 0.08, token_cost_coding: float = 0.25):
        self.seed = seed
        self.token_cost_fast = token_cost_fast
        self.token_cost_coding = token_cost_coding
        self._call_counter = 0

    def _next_idx(self) -> int:
        self._call_counter += 1
        return self._call_counter

    async def complete_json(
        self, tier: str, role: str, prompt: str, schema: dict[str, Any]
    ) -> tuple[dict[str, Any], float]:
        idx = self._next_idx()
        cost = self.token_cost_coding if tier == "MODEL_TIER_CODING" else self.token_cost_fast

        # Critic roles in SwarmCCRPrimitive
        if role.endswith("_critic"):
            return {"verdict": "accept", "feedback": "Grounded in AST targets and respects active assumptions."}, cost

        if role.startswith("limitation"):
            return {
                "limitations": [
                    {
                        "id": f"lim_{idx}_a",
                        "description": "High variance / suboptimal efficiency in core baseline operator under scaling.",
                        "ast_region": "core_operator",
                    },
                    {
                        "id": f"lim_{idx}_b",
                        "description": "Unexploited structural regularity in gradient/energy/protocol schedule.",
                        "ast_region": "adaptive_schedule",
                    },
                ]
            }, cost

        if role.startswith("seed_idea"):
            # Produce distinct orthogonal mechanisms across calls / exclusion retries
            variant_tag = hashlib.sha256(f"{self.seed}:{idx}:{prompt[:120]}".encode()).hexdigest()[:8]
            families = [
                ("adaptive_spectral_precond", "solver/preconditioner.py::AdaptivePrecond", ("spectral_norm", "residual_damping")),
                ("sparse_block_routing", "router/block_sparse.py::BlockRouter", ("topk_gate", "load_balancer")),
                ("variance_reduced_step", "optim/vr_stepper.py::VRStepper", ("control_variate", "adaptive_clip")),
                ("hierarchical_cache_plan", "runtime/cache_plan.py::HierCache", ("prefetch_ring", "numa_pin")),
                ("structured_lemma_decomp", "proofs/lemma_decomp.lean::decomp_main", ("monotonic_bound", "inductive_step")),
            ]
            # Pick a family not already excluded
            chosen = families[idx % len(families)]
            for fam in families:
                if fam[0] not in prompt:
                    chosen = fam
                    break
            name, target_sym, comps = chosen
            hyp = f"Apply {name}_{variant_tag} targeting {target_sym} to improve primary contract metric beyond ROPE"
            b_vec = deterministic_embed(f"bottleneck {prompt[:160]} {name}", dim=768)
            m_vec = deterministic_embed(f"mechanism {name} {variant_tag} {target_sym} {' '.join(comps)}", dim=768)
            return {
                "bottleneck_ref": f"lim_{idx}_a",
                "causal_hypothesis": hyp,
                "ast_targets": [f"{target_sym}_{variant_tag}"],
                "intervention_plan": f"Inject {comps[0]} and {comps[1]} into {target_sym} with deterministic seeding.",
                "expected_components": list(comps),
                "bottleneck_vec": b_vec,
                "mechanism_vec": m_vec,
            }, cost

        if role in ("subset_coder", "eng_repair", "fullset_repair", "meta_refiner", "method_pruner"):
            patch_id = hashlib.sha256(f"patch:{self.seed}:{idx}:{role}".encode()).hexdigest()[:10]
            remaining = []
            m = re.search(r"Strip redundant components \[([^\]]*)\]", prompt)
            if role == "method_pruner":
                remaining = ["core_signal_component"]
                return {
                    "patch": f"PATCH_V2_PRUNED:{patch_id}:components={','.join(remaining)}",
                    "remaining_components": remaining,
                }, cost
            return {
                "patch": f"PATCH_V1:{patch_id}:role={role}:signal=positive_mechanistic_gain",
            }, cost

        if role == "idea_evolver":
            # Propose one orthogonal sibling discovery to exercise the §3.3 Branch-Fork Hook
            fork_tag = hashlib.sha256(f"fork:{self.seed}:{idx}".encode()).hexdigest()[:8]
            return {
                "proposals": [
                    {
                        "bottleneck_ref": f"trace_bottleneck_{fork_tag}",
                        "causal_hypothesis": f"Orthogonal memory-layout compaction {fork_tag} discovered from full-set telemetry",
                        "ast_targets": [f"memory/arena_compactor.py::ArenaCompactor_{fork_tag}"],
                        "intervention_plan": "Compact scratchpad allocations independently of main algorithm.",
                        "expected_components": ["arena_slab", "zero_copy_view"],
                        "bottleneck_vec": deterministic_embed(f"memory arena compaction {fork_tag}", dim=768),
                        "mechanism_vec": deterministic_embed(f"orthogonal arena slab zero copy {fork_tag}", dim=768),
                    }
                ]
            }, cost

        if role == "manuscript_writer":
            # Extract signed run_ids and optional citation key from prompt
            run_ids = re.findall(r"run_[a-f0-9]+", prompt)
            primary_run = run_ids[0] if run_ids else "run_primary"
            cite_match = re.search(r"CitationKey:([a-zA-Z0-9_\-:\./]+)", prompt)
            cite_clause = f" building directly on \\cite{{{cite_match.group(1)}}}" if cite_match else ""
            tex = (
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "\\section{Abstract}\n"
                f"We introduce a causally verified intervention{cite_clause} achieving a mean paired improvement of "
                f"\\metric{{{primary_run}}}{{mean_gain}} with anytime-valid confidence sequence \\cs{{{primary_run}}}{{mean_gain}} "
                f"and e-value \\evalue{{{primary_run}}}{{mean_gain}}.\n"
                "\\section{Introduction}\n"
                "Autonomous frontier refinement requires strict statistical gating and ablation parsimony.\n"
                "\\section{Method}\n"
                "Our intervention isolates minimal toggleable components verified against active contract assumptions.\n"
                "\\section{Results}\n"
                f"On the full evaluation contract, the candidate obtains paired gain \\metric{{{primary_run}}}{{mean_gain}} "
                f"(CS \\cs{{{primary_run}}}{{mean_gain}}, e-value \\evalue{{{primary_run}}}{{mean_gain}}).\n"
                "\\section{Ablation}\n"
                "Leave-one-out ablation confirms causal attribution above the parsimony threshold and strips dead-weight components.\n"
                "\\section{Limitations}\n"
                "Validity is scoped strictly to the declared contract assumptions and bounded holdout regime.\n"
                "\\end{document}\n"
            )
            return {"tex_template": tex}, cost

        if role.startswith("reviewer_"):
            persona = role.replace("reviewer_", "")
            return {
                "score": 8.2,
                "critiques": [f"{persona}: Macro-grounded metrics and causal ablation satisfy contract invariants."],
                "needs_supplementary_check": False,
            }, cost

        if role == "rebuttal_agent":
            return {
                "response": "All reviewer critiques addressed; ablation and invariants verified within scope.",
                "run_supplementary": False,
            }, cost

        if role == "meta_reviewer":
            return {
                "disposition": "ACCEPT",
                "ast_edit_pct": 0.0,
                "critique": "All four independent peer reviewers, ablation attribution, and macro bindings passed.",
            }, cost

        return {"ok": True}, cost


class OpenAICompatibleLLMRouter:
    """Live LLM router speaking OpenAI-compatible /v1/chat/completions with strict provenance & fail-closed fallback.

    Audit fix:
      - When api_url is configured and allow_fixture_fallback=False (default for live research),
        provider failure raises RuntimeError instead of silently falling back to the offline fixture generator.
      - Every call records provenance (provider, model, prompt_hash, mode).
    """

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        fast_model: str | None = None,
        coding_model: str | None = None,
        fallback: AutonomousResearchLLMRouter | None = None,
        allow_fixture_fallback: bool = False,
    ):
        self.api_url = api_url if api_url is not None else os.environ.get("GAIA_LLM_API_URL", "")
        self.api_key = api_key if api_key is not None else os.environ.get("GAIA_LLM_API_KEY", "")
        self.fast_model = fast_model or os.environ.get("GAIA_MODEL_FAST", "gemini-2.5-flash")
        self.coding_model = coding_model or os.environ.get("GAIA_MODEL_CODING", "gemini-2.5-pro")
        self.fallback = fallback or AutonomousResearchLLMRouter()
        self.allow_fixture_fallback = allow_fixture_fallback
        self.last_provenance: dict[str, Any] = {}

    async def complete_json(
        self, tier: str, role: str, prompt: str, schema: dict[str, Any]
    ) -> tuple[dict[str, Any], float]:
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        if not self.api_url or not self.api_key:
            self.last_provenance = {
                "provider": "offline_fixture_router",
                "model": f"fixture_{tier}",
                "role": role,
                "prompt_hash": prompt_hash,
                "is_fixture": True,
            }
            return await self.fallback.complete_json(tier, role, prompt, schema)

        import aiohttp

        model = self.coding_model if tier == "MODEL_TIER_CODING" else self.fast_model
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": f"You are ScientistTwo role={role}. Return valid JSON matching schema: {json.dumps(schema)}",
                },
                {"role": "user", "content": prompt},
            ],
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.api_url, headers=headers, json=body, timeout=60) as resp:
                    if resp.status != 200:
                        if self.allow_fixture_fallback:
                            self.last_provenance = {"provider": "fixture_fallback", "model": model, "prompt_hash": prompt_hash, "is_fixture": True}
                            return await self.fallback.complete_json(tier, role, prompt, schema)
                        raise RuntimeError(f"LLM_PROVIDER_UNAVAILABLE: HTTP {resp.status} for role={role}")
                    data = await resp.json()
                    text = data["choices"][0]["message"]["content"]
                    parsed = json.loads(text)
                    usage = data.get("usage", {})
                    cost = (
                        usage.get("prompt_tokens", 500) * 1.5e-6
                        + usage.get("completion_tokens", 300) * 6.0e-6
                    )
                    self.last_provenance = {
                        "provider": self.api_url,
                        "model": model,
                        "role": role,
                        "prompt_hash": prompt_hash,
                        "is_fixture": False,
                    }
                    return parsed, max(0.01, float(cost))
        except Exception as exc:
            if self.allow_fixture_fallback:
                self.last_provenance = {"provider": "fixture_fallback", "model": model, "prompt_hash": prompt_hash, "is_fixture": True}
                return await self.fallback.complete_json(tier, role, prompt, schema)
            raise RuntimeError(f"LLM_PROVIDER_UNAVAILABLE: {exc}") from exc
