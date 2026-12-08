from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Iterator

from GAIA_engine.models import (
    DomainVertical,
    RepoSnapshot,
    SourceOrigin,
    SpanNode,
    WorkRecord,
    compute_repo_merkle_digest,
    compute_span_id,
    deterministic_embed,
    sha256_hex,
)

PINNED_PARSER_OCI_DIGEST = "sha256:grobid-0.8.1-nougat-0.1.17-marker-pinned"


def extract_ast_symbol_manifest(files: dict[str, str], primary_language: str = "python") -> dict[str, Any]:
    """Extract deterministic AST symbol & interface manifest (Tree-sitter equivalent for Python/DSL)."""
    symbols: list[str] = []
    interfaces: list[str] = []
    entry_points: list[str] = []

    for rel_path, content in sorted(files.items()):
        norm_path = rel_path.replace("\\", "/").lstrip("./")
        if norm_path.endswith(".py"):
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef):
                        symbols.append(f"{norm_path}::{node.name}")
                        for item in node.body:
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                symbols.append(f"{norm_path}::{node.name}.{item.name}")
                                args = [a.arg for a in item.args.args]
                                interfaces.append(f"{node.name}.{item.name}({','.join(args)})")
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        # Top-level functions only check by checking col_offset == 0
                        if getattr(node, "col_offset", 1) == 0:
                            symbols.append(f"{norm_path}::{node.name}")
                            args = [a.arg for a in node.args.args]
                            interfaces.append(f"{node.name}({','.join(args)})")
                            if node.name in ("main", "train", "evaluate", "run", "simulate"):
                                entry_points.append(f"{norm_path}::{node.name}")
            except SyntaxError:
                symbols.append(f"{norm_path}::module_unparsed")
        elif norm_path.endswith(".lean"):
            for m in re.finditer(r"\b(theorem|lemma|def)\s+([A-Za-z0-9_']+)", content):
                symbols.append(f"{norm_path}::{m.group(2)}")
                interfaces.append(f"{m.group(1)} {m.group(2)}")
        elif norm_path.endswith((".in", ".lmp", ".json", ".yaml", ".yml")):
            symbols.append(f"{norm_path}::config_block")
            interfaces.append(f"config:{norm_path}")
        else:
            symbols.append(f"{norm_path}::file_unit")

    return {
        "primary_language": primary_language,
        "files": sorted(files.keys()),
        "symbols": sorted(set(symbols)),
        "interfaces": sorted(set(interfaces)),
        "entry_points": sorted(set(entry_points)),
    }


def build_span_tree(
    canonical_work_id: str,
    work_content_digest: str,
    sections: dict[str, str],
    parser_oci_digest: str = PINNED_PARSER_OCI_DIGEST,
) -> list[SpanNode]:
    """Deterministically segment full-text sections into content-addressed SpanNodes."""
    spans: list[SpanNode] = []
    offset = 0
    for sec_path in sorted(sections.keys()):
        body = sections[sec_path]
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for idx, para in enumerate(paragraphs):
            raw_bytes = para.encode("utf-8")
            start = offset
            end = offset + len(raw_bytes)
            offset = end + 2
            kind = "paragraph"
            if "$$" in para or "\\begin{equation}" in para:
                kind = "equation"
            elif "Algorithm" in para or "\\begin{algorithm}" in para:
                kind = "algorithm"
            elif "\\begin{table}" in para or "|" in para and "---" in para:
                kind = "table"
            full_sec = f"{sec_path}/p{idx}"
            sid = compute_span_id(work_content_digest, parser_oci_digest, full_sec, start, end)
            spans.append(
                SpanNode(
                    span_id=sid,
                    canonical_work_id=canonical_work_id,
                    section_path=full_sec,
                    byte_start=start,
                    byte_end=end,
                    text=para,
                    span_kind=kind,
                    parser_oci_digest=parser_oci_digest,
                )
            )
    return spans


def build_repo_snapshot(raw_repo: dict[str, Any]) -> RepoSnapshot:
    files: dict[str, str] = dict(raw_repo.get("files", {}))
    if not files:
        files = {
            "main.py": raw_repo.get(
                "code",
                "def evaluate(seed=0):\n    return 0.5\n",
            ),
            "pyproject.toml": raw_repo.get(
                "lockfile",
                "[project]\nname = 'baseline'\nversion = '0.1.0'\n",
            ),
        }
    primary_lang = raw_repo.get("primary_language", "python")
    merkle = compute_repo_merkle_digest(files)
    lock_content = (
        files.get("pyproject.toml")
        or files.get("environment.yml")
        or files.get("Cargo.lock")
        or files.get("lakefile.lean")
        or merkle
    )
    lockfile_hash = sha256_hex(lock_content)
    manifest = extract_ast_symbol_manifest(files, primary_lang)
    code_text = " ".join(manifest["symbols"]) + " " + " ".join(manifest["interfaces"])
    code_vec = deterministic_embed(code_text, dim=768)
    commit_sha = raw_repo.get("commit_sha") or merkle[:40]
    repo_uri = raw_repo.get("repo_uri") or f"https://github.com/gaia-corpus/{merkle[:12]}"
    return RepoSnapshot(
        repo_id=f"repo_{merkle[:16]}",
        repo_uri=repo_uri,
        commit_sha=commit_sha,
        merkle_digest=merkle,
        primary_language=primary_lang,
        lockfile_hash=lockfile_hash,
        symbol_manifest=manifest,
        files=files,
        tarball_cas_uri=f"cas://repos/{merkle}.tar.zst",
        code_mech_vec=code_vec,
    )


def _infer_vertical(raw: dict[str, Any]) -> DomainVertical:
    v = raw.get("vertical")
    if v:
        try:
            return DomainVertical(v)
        except ValueError:
            pass
    text = f"{raw.get('title', '')} {raw.get('abstract', '')} {raw.get('topic_id', '')}".lower()
    if any(k in text for k in ("lean", "theorem", "coq", "proof", "formalization")):
        return DomainVertical.FORMAL_MATH_PROOFS
    if any(k in text for k in ("protein", "assay", "wet-lab", "crispr", "drug", "cell", "bio")):
        return DomainVertical.COMP_BIO_WETLAB
    if any(k in text for k in ("dft", "molecular dynamics", "lammps", "catalyst", "quantum", "crystal", "material")):
        return DomainVertical.PHYSICS_MATERIALS_CHEM
    if any(k in text for k in ("consensus", "lock-free", "distributed", "raft", "tail latency", "cache", "scheduler")):
        return DomainVertical.ALGORITHMS_DISTRIBUTED_SYS
    if any(k in text for k in ("transformer", "attention", "llm", "neural", "quantization", "training", "diffusion")):
        return DomainVertical.ML_AI_SYSTEMS
    return DomainVertical.OTHER_EMPIRICAL


def normalize_raw_record(raw: dict[str, Any], default_origin: SourceOrigin = SourceOrigin.OPENALEX) -> WorkRecord:
    """Normalize heterogeneous OpenAlex / S2ORC / arXiv / bioRxiv / GitHub / Swarm JSON into WorkRecord."""
    origin_str = raw.get("source_origin") or default_origin.value
    try:
        origin = SourceOrigin(origin_str)
    except ValueError:
        origin = default_origin

    vertical = _infer_vertical(raw)
    repo_snap = build_repo_snapshot(raw["repo"]) if raw.get("repo") else None

    sections = dict(raw.get("full_text_sections", {}))
    if not sections:
        sections = {
            "1_abstract": raw.get("abstract", ""),
            "2_methodology": raw.get("methodology_summary") or raw.get("abstract", ""),
        }

    citations_raw = raw.get("citations", [])
    citations: list[dict[str, str]] = []
    for c in citations_raw:
        if isinstance(c, str):
            citations.append({"target_id": c, "intent": "background"})
        elif isinstance(c, dict) and c.get("target_id"):
            citations.append({"target_id": str(c["target_id"]), "intent": str(c.get("intent", "methodology"))})

    return WorkRecord(
        raw_id=str(raw.get("raw_id") or raw.get("id") or sha256_hex(raw.get("title", ""))[:16]),
        source_origin=origin,
        title=str(raw.get("title", "Untitled Work")),
        abstract=str(raw.get("abstract", "")),
        authors=list(raw.get("authors", ["Unknown Author"])),
        pub_year=int(raw.get("pub_year", 2026)),
        vertical=vertical,
        openalex_domain_id=str(raw.get("openalex_domain_id", f"DOM_{vertical.value[:6]}")),
        openalex_topic_id=str(raw.get("openalex_topic_id") or raw.get("topic_id") or f"TOPIC_{vertical.value}"),
        doi=raw.get("doi"),
        arxiv_id_versioned=raw.get("arxiv_id_versioned") or raw.get("arxiv_id"),
        pmcid=raw.get("pmcid"),
        s2_corpus_id=raw.get("s2_corpus_id"),
        openalex_id=raw.get("openalex_id"),
        methodology_summary=str(raw.get("methodology_summary", "")),
        full_text_sections=sections,
        citations=citations,
        repo_snapshot=repo_snap,
        reported_metrics=dict(raw.get("reported_metrics", {})),
        assumptions=list(raw.get("assumptions", [])),
        metadata=dict(raw.get("metadata", {})),
    )


class StorageBlobConnector:
    """Reads scientific corpus batches from a local/placeholder storage blob directory or JSON/JSONL files."""

    def __init__(self, blob_root: str | Path):
        self.blob_root = Path(blob_root)

    def iter_work_records(
        self,
        source_path: str | Path | None = None,
        default_origin: SourceOrigin = SourceOrigin.OPENALEX,
    ) -> Iterator[WorkRecord]:
        target = Path(source_path) if source_path is not None else self.blob_root
        if not target.exists():
            raise FileNotFoundError(f"Storage blob path not found: {target}")

        files: list[Path]
        if target.is_file():
            files = [target]
        else:
            files = sorted(
                p for p in target.rglob("*")
                if p.is_file() and p.suffix in (".jsonl", ".json")
            )

        for fpath in files:
            if fpath.suffix == ".jsonl":
                with fpath.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        raw = json.loads(line)
                        yield normalize_raw_record(raw, default_origin=default_origin)
            else:
                with fpath.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                if isinstance(payload, list):
                    for raw in payload:
                        yield normalize_raw_record(raw, default_origin=default_origin)
                elif isinstance(payload, dict):
                    items = payload.get("works") or payload.get("records") or [payload]
                    for raw in items:
                        yield normalize_raw_record(raw, default_origin=default_origin)
