package swarm.harness.preflight

default allow := false

# Capability matrix bound to SPIFFE identity
stage_allowed {
    input.caller_spiffe == "spiffe://swarm/role/scout"
    input.request.stage == "SUBSET"
}
stage_allowed {
    input.caller_spiffe == "spiffe://swarm/role/finisher"
    input.request.stage in {"FULL_SET", "ABLATION"}
}
stage_allowed {
    input.caller_spiffe == "spiffe://swarm/role/verifier"
    input.request.stage in {"VERIFIER_SEALED", "REBASE_HEAD_TO_HEAD"}
}

# Enforce Oracle Independence Invariant: A*(candidate) intersect O(contract) == empty
oracle_independent {
    cand_ancestors := {h | h := input.lineage.candidate_transitive_hashes[_]}
    oracle_ancestors := {h | h := input.contract.oracle_lineage_hashes[_]}
    count(cand_ancestors & oracle_ancestors) == 0
}

# Enforce sealed holdout query cap
holdout_budget_ok {
    input.request.stage != "VERIFIER_SEALED"
}
holdout_budget_ok {
    input.request.stage == "VERIFIER_SEALED"
    input.contract.holdout_queries_used < input.contract.holdout_query_budget
}

allow {
    stage_allowed
    oracle_independent
    holdout_budget_ok
    input.lease.valid == true
    input.lease.fencing_token == input.request.fencing_token
    input.static_scan.passed == true
}
