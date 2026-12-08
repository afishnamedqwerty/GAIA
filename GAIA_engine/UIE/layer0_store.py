from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from GAIA_engine.models import (
    CanonicalWork,
    DomainVertical,
    RepoSnapshot,
    SourceOrigin,
    SpanNode,
    WorkRecord,
    canonical_json_bytes,
    cosine_similarity,
    deterministic_embed,
    sha256_hex,
)
from GAIA_engine.UIE.connectors import build_span_tree
from GAIA_engine.UIE.entity_resolution import BitemporalEntityResolver, EntityMergeRecord

INTENT_TO_FLAG = {
    "background": 1,
    "methodology": 2,
    "result": 4,
    "extends": 8,
}


class CSRCitationGraph:
    """Compact CSR (Compressed Sparse Row) citation graph for sub-10ms 2-hop traversal & SpMV."""

    def __init__(self) -> None:
        self.node_to_idx: dict[str, int] = {}
        self.idx_to_node: list[str] = []
        self.indptr: np.ndarray = np.zeros(1, dtype=np.uint64)
        self.indices: np.ndarray = np.zeros(0, dtype=np.uint32)
        self.edge_flags: np.ndarray = np.zeros(0, dtype=np.uint8)
        self._raw_edges: list[tuple[str, str, int]] = []
        self._dirty: bool = True

    def add_node(self, node_id: str) -> None:
        if node_id not in self.node_to_idx:
            self.node_to_idx[node_id] = len(self.idx_to_node)
            self.idx_to_node.append(node_id)
            self._dirty = True

    def add_edge(self, src_id: str, dst_id: str, intent: str = "background") -> None:
        self.add_node(src_id)
        self.add_node(dst_id)
        flag = INTENT_TO_FLAG.get(intent, 1)
        self._raw_edges.append((src_id, dst_id, flag))
        self._dirty = True

    def compact(self) -> None:
        n = len(self.idx_to_node)
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for src, dst, flag in self._raw_edges:
            u = self.node_to_idx[src]
            v = self.node_to_idx[dst]
            adj[u].append((v, flag))

        indptr = np.zeros(n + 1, dtype=np.uint64)
        indices_list: list[int] = []
        flags_list: list[int] = []
        for u in range(n):
            # Deduplicate while OR-ing intent flags
            merged: dict[int, int] = {}
            for v, fl in adj[u]:
                merged[v] = merged.get(v, 0) | fl
            for v in sorted(merged.keys()):
                indices_list.append(v)
                flags_list.append(merged[v])
            indptr[u + 1] = len(indices_list)

        self.indptr = indptr
        self.indices = np.asarray(indices_list, dtype=np.uint32)
        self.edge_flags = np.asarray(flags_list, dtype=np.uint8)
        self._dirty = False

    def _ensure_compact(self) -> None:
        if self._dirty:
            self.compact()

    def out_neighbors(self, node_id: str) -> list[tuple[str, int]]:
        self._ensure_compact()
        if node_id not in self.node_to_idx:
            return []
        u = self.node_to_idx[node_id]
        start, end = int(self.indptr[u]), int(self.indptr[u + 1])
        return [
            (self.idx_to_node[int(self.indices[k])], int(self.edge_flags[k]))
            for k in range(start, end)
        ]

    def two_hop_neighborhood(self, seed_id: str, limit: int = 64) -> set[str]:
        self._ensure_compact()
        if seed_id not in self.node_to_idx:
            return set()
        visited: set[str] = {seed_id}
        hop1 = [nbr for nbr, _ in self.out_neighbors(seed_id)]
        for h1 in hop1:
            visited.add(h1)
            if len(visited) >= limit:
                return visited
        for h1 in hop1:
            for h2, _ in self.out_neighbors(h1):
                visited.add(h2)
                if len(visited) >= limit:
                    return visited
        return visited

    def in_degrees(self) -> dict[str, int]:
        self._ensure_compact()
        counts = np.zeros(len(self.idx_to_node), dtype=np.int64)
        if len(self.indices) > 0:
            np.add.at(counts, self.indices, 1)
        return {self.idx_to_node[i]: int(counts[i]) for i in range(len(self.idx_to_node))}

    def spmv_transition(self, vec: np.ndarray) -> np.ndarray:
        """Compute P^T @ vec using CSR out-edges (row-normalized transition)."""
        self._ensure_compact()
        n = len(self.idx_to_node)
        out = np.zeros(n, dtype=np.float64)
        for u in range(n):
            start, end = int(self.indptr[u]), int(self.indptr[u + 1])
            deg = end - start
            if deg > 0 and vec[u] != 0.0:
                share = vec[u] / deg
                for k in range(start, end):
                    out[int(self.indices[k])] += share
        return out


class ContentAddressedObjectStore:
    """Content-Addressed Storage (CAS) backing immutable Layer 0/1 blobs (code, PDFs, traces)."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, namespace: str = "blobs", ext: str = "bin") -> tuple[str, str]:
        digest = sha256_hex(data)
        sub = self.root / namespace / digest[:2]
        sub.mkdir(parents=True, exist_ok=True)
        path = sub / f"{digest}.{ext}"
        if not path.exists():
            path.write_bytes(data)
        return digest, f"cas://{namespace}/{digest[:2]}/{digest}.{ext}"

    def put_json(self, obj: Any, namespace: str = "json") -> tuple[str, str]:
        return self.put_bytes(canonical_json_bytes(obj), namespace=namespace, ext="json")

    def resolve_path(self, uri: str) -> Path:
        if not uri.startswith("cas://"):
            return Path(uri)
        rel = uri[len("cas://") :]
        return self.root / rel

    def get_bytes(self, uri: str) -> bytes:
        return self.resolve_path(uri).read_bytes()


class Layer0Lakehouse:
    """Layer 0 Universal Ingestion Substrate: bitemporal SQLite/Iceberg-style store + CAS + CSR + Dual Vectors."""

    def __init__(self, storage_dir: str | Path):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_dir / "layer0_lakehouse.sqlite"
        self.cas = ContentAddressedObjectStore(self.storage_dir / "cas")
        self.resolver = BitemporalEntityResolver()
        self.csr = CSRCitationGraph()
        self._lock = threading.RLock()
        self._works_cache: dict[str, CanonicalWork] = {}
        self._last_snapshot_id: int = 0
        self._init_db()
        self._hydrate_memory()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS raw_records (
                    raw_record_id TEXT PRIMARY KEY,
                    source_origin TEXT NOT NULL,
                    canonical_work_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    tx_from REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS canonical_works (
                    canonical_work_id TEXT PRIMARY KEY,
                    work_family_id TEXT NOT NULL,
                    source_origin TEXT NOT NULL,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    pub_year INTEGER NOT NULL,
                    vertical TEXT NOT NULL,
                    openalex_domain_id TEXT NOT NULL,
                    openalex_topic_id TEXT NOT NULL,
                    doi TEXT,
                    arxiv_id_versioned TEXT,
                    pmcid TEXT,
                    s2_corpus_id TEXT,
                    openalex_id TEXT,
                    content_digest TEXT NOT NULL,
                    bib_vec_json TEXT NOT NULL,
                    code_mech_vec_json TEXT NOT NULL,
                    repo_snapshot_json TEXT,
                    reported_metrics_json TEXT NOT NULL,
                    assumptions_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    valid_from REAL NOT NULL,
                    valid_to REAL,
                    tx_from REAL NOT NULL,
                    tx_to REAL
                );
                CREATE INDEX IF NOT EXISTS idx_l0_topic ON canonical_works (openalex_topic_id, pub_year);
                CREATE INDEX IF NOT EXISTS idx_l0_vertical ON canonical_works (vertical);

                CREATE TABLE IF NOT EXISTS parsed_spans (
                    span_id TEXT PRIMARY KEY,
                    canonical_work_id TEXT NOT NULL,
                    section_path TEXT NOT NULL,
                    byte_start INTEGER NOT NULL,
                    byte_end INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    span_kind TEXT NOT NULL,
                    parser_oci_digest TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_l0_spans_work ON parsed_spans (canonical_work_id);

                CREATE TABLE IF NOT EXISTS entity_merges (
                    merge_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    alias_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    tx_from REAL NOT NULL,
                    tx_to REAL
                );
                CREATE INDEX IF NOT EXISTS idx_l0_merges_alias ON entity_merges (alias_id);

                CREATE TABLE IF NOT EXISTS citation_edges (
                    src_work_id TEXT NOT NULL,
                    dst_work_id TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    tx_from REAL NOT NULL,
                    PRIMARY KEY (src_work_id, dst_work_id, intent)
                );

                CREATE TABLE IF NOT EXISTS lakehouse_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_snapshot_id INTEGER,
                    manifest_digest TEXT NOT NULL,
                    works_added INTEGER NOT NULL,
                    total_works INTEGER NOT NULL,
                    tx_time REAL NOT NULL
                );
                """
            )

    def _hydrate_memory(self) -> None:
        with self._connect() as conn:
            merges = [
                EntityMergeRecord(
                    alias_id=r["alias_id"],
                    target_id=r["target_id"],
                    reason=r["reason"],
                    tx_from=r["tx_from"],
                    tx_to=r["tx_to"],
                )
                for r in conn.execute("SELECT * FROM entity_merges ORDER BY merge_seq ASC")
            ]
            span_by_work: dict[str, list[SpanNode]] = {}
            for sr in conn.execute("SELECT * FROM parsed_spans"):
                span_by_work.setdefault(sr["canonical_work_id"], []).append(
                    SpanNode(
                        span_id=sr["span_id"],
                        canonical_work_id=sr["canonical_work_id"],
                        section_path=sr["section_path"],
                        byte_start=sr["byte_start"],
                        byte_end=sr["byte_end"],
                        text=sr["text"],
                        span_kind=sr["span_kind"],
                        parser_oci_digest=sr["parser_oci_digest"],
                    )
                )

            works: list[CanonicalWork] = []
            for row in conn.execute("SELECT * FROM canonical_works"):
                repo_raw = json.loads(row["repo_snapshot_json"]) if row["repo_snapshot_json"] else None
                repo_snap = RepoSnapshot(**repo_raw) if repo_raw else None
                cw = CanonicalWork(
                    canonical_work_id=row["canonical_work_id"],
                    work_family_id=row["work_family_id"],
                    source_origin=SourceOrigin(row["source_origin"]),
                    title=row["title"],
                    abstract=row["abstract"],
                    authors=json.loads(row["authors_json"]),
                    pub_year=row["pub_year"],
                    vertical=DomainVertical(row["vertical"]),
                    openalex_domain_id=row["openalex_domain_id"],
                    openalex_topic_id=row["openalex_topic_id"],
                    doi=row["doi"],
                    arxiv_id_versioned=row["arxiv_id_versioned"],
                    pmcid=row["pmcid"],
                    s2_corpus_id=row["s2_corpus_id"],
                    openalex_id=row["openalex_id"],
                    content_digest=row["content_digest"],
                    bib_vec=json.loads(row["bib_vec_json"]),
                    code_mech_vec=json.loads(row["code_mech_vec_json"]),
                    spans=span_by_work.get(row["canonical_work_id"], []),
                    repo_snapshot=repo_snap,
                    reported_metrics=json.loads(row["reported_metrics_json"]),
                    assumptions=json.loads(row["assumptions_json"]),
                    valid_from=row["valid_from"],
                    valid_to=row["valid_to"],
                    tx_from=row["tx_from"],
                    tx_to=row["tx_to"],
                    metadata=json.loads(row["metadata_json"]),
                )
                works.append(cw)
                self._works_cache[cw.canonical_work_id] = cw
                self.csr.add_node(cw.canonical_work_id)

            for er in conn.execute("SELECT src_work_id, dst_work_id, intent FROM citation_edges"):
                self.csr.add_edge(er["src_work_id"], er["dst_work_id"], er["intent"])

            self.resolver.hydrate_from_existing(works, merges)
            self.csr.compact()
            snap_row = conn.execute("SELECT COALESCE(MAX(snapshot_id), 0) AS s FROM lakehouse_snapshots").fetchone()
            self._last_snapshot_id = int(snap_row["s"]) if snap_row else 0

    def current_snapshot_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(snapshot_id), 0) AS s FROM lakehouse_snapshots").fetchone()
            return int(row["s"]) if row else 0

    def _record_snapshot(self, works_added: int) -> int:
        with self._connect() as conn:
            prev = conn.execute("SELECT COALESCE(MAX(snapshot_id), 0) AS s FROM lakehouse_snapshots").fetchone()
            parent_id = int(prev["s"]) if prev else 0
            total = int(conn.execute("SELECT COUNT(*) AS c FROM canonical_works").fetchone()["c"])
            digest = sha256_hex(f"snap:{parent_id}:{works_added}:{total}:{time.time()}")
            cur = conn.execute(
                "INSERT INTO lakehouse_snapshots (parent_snapshot_id, manifest_digest, works_added, total_works, tx_time) VALUES (?, ?, ?, ?, ?)",
                (parent_id, digest, works_added, total, time.time()),
            )
            self._last_snapshot_id = int(cur.lastrowid or parent_id + 1)
            return self._last_snapshot_id

    def _sync_if_stale(self) -> None:
        """Multi-process Iceberg watermark check: refresh if another process committed a newer snapshot."""
        with self._lock:
            db_snap = self.current_snapshot_id()
            if db_snap > self._last_snapshot_id:
                self._works_cache.clear()
                self.resolver = BitemporalEntityResolver()
                self.csr = CSRCitationGraph()
                self._hydrate_memory()
            else:
                # Also check direct single-work inserts that happened outside batch snapshots
                with self._connect() as conn:
                    db_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM canonical_works").fetchone()["c"])
                if db_cnt != len(self._works_cache):
                    self._works_cache.clear()
                    self.resolver = BitemporalEntityResolver()
                    self.csr = CSRCitationGraph()
                    self._hydrate_memory()

    def ingest_work(self, work: WorkRecord) -> tuple[CanonicalWork, bool]:
        """Ingest a single WorkRecord through Bitemporal Entity Resolution into Layer 0.

        Returns (canonical_work, was_merged_duplicate).
        """
        with self._lock:
            tx_now = time.time()
            bib_text = f"{work.title} {work.abstract} {work.methodology_summary}"
            bib_vec = deterministic_embed(bib_text, dim=768)
            code_vec = (
                work.repo_snapshot.code_mech_vec
                if (work.repo_snapshot and work.repo_snapshot.code_mech_vec)
                else deterministic_embed(work.methodology_summary or work.title, dim=768)
            )

            canonical_id, family_id, is_dup, new_merges = self.resolver.resolve_or_mint(
                work, bib_vec, tx_time=tx_now
            )

            # Persist raw source record immutably
            raw_rec_id = f"raw_{sha256_hex(f'{work.source_origin.value}:{work.raw_id}:{tx_now}')[:20]}"

            if is_dup and canonical_id in self._works_cache:
                existing = self._works_cache[canonical_id]
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO raw_records VALUES (?, ?, ?, ?, ?)",
                        (raw_rec_id, work.source_origin.value, canonical_id, json.dumps(work.metadata), tx_now),
                    )
                    for m in new_merges:
                        conn.execute(
                            "INSERT INTO entity_merges (alias_id, target_id, reason, tx_from, tx_to) VALUES (?, ?, ?, ?, ?)",
                            (m.alias_id, m.target_id, m.reason, m.tx_from, m.tx_to),
                        )
                    for cit in work.citations:
                        dst = self.resolver.resolve_alias(cit["target_id"])
                        conn.execute(
                            "INSERT OR IGNORE INTO citation_edges VALUES (?, ?, ?, ?)",
                            (canonical_id, dst, cit.get("intent", "background"), tx_now),
                        )
                        self.csr.add_edge(canonical_id, dst, cit.get("intent", "background"))
                return existing, True

            content_digest = sha256_hex(
                canonical_json_bytes(
                    {
                        "title": work.title,
                        "abstract": work.abstract,
                        "sections": work.full_text_sections,
                    }
                )
            )
            spans = build_span_tree(canonical_id, content_digest, work.full_text_sections)

            # Archive repo snapshot bundle into CAS if present
            if work.repo_snapshot is not None:
                _, cas_uri = self.cas.put_json(
                    {
                        "repo_uri": work.repo_snapshot.repo_uri,
                        "commit_sha": work.repo_snapshot.commit_sha,
                        "merkle_digest": work.repo_snapshot.merkle_digest,
                        "files": work.repo_snapshot.files,
                    },
                    namespace="repos",
                )
                work.repo_snapshot.tarball_cas_uri = cas_uri

            cw = CanonicalWork(
                canonical_work_id=canonical_id,
                work_family_id=family_id,
                source_origin=work.source_origin,
                title=work.title,
                abstract=work.abstract,
                authors=list(work.authors),
                pub_year=work.pub_year,
                vertical=work.vertical,
                openalex_domain_id=work.openalex_domain_id,
                openalex_topic_id=work.openalex_topic_id,
                doi=work.doi,
                arxiv_id_versioned=work.arxiv_id_versioned,
                pmcid=work.pmcid,
                s2_corpus_id=work.s2_corpus_id,
                openalex_id=work.openalex_id,
                content_digest=content_digest,
                bib_vec=bib_vec,
                code_mech_vec=code_vec,
                spans=spans,
                repo_snapshot=work.repo_snapshot,
                reported_metrics=dict(work.reported_metrics),
                assumptions=list(work.assumptions),
                valid_from=work.valid_from,
                valid_to=work.valid_to,
                tx_from=tx_now,
                metadata=dict(work.metadata),
            )

            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO raw_records VALUES (?, ?, ?, ?, ?)",
                    (raw_rec_id, work.source_origin.value, canonical_id, json.dumps(work.metadata), tx_now),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO canonical_works VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        cw.canonical_work_id,
                        cw.work_family_id,
                        cw.source_origin.value,
                        cw.title,
                        cw.abstract,
                        json.dumps(cw.authors),
                        cw.pub_year,
                        cw.vertical.value,
                        cw.openalex_domain_id,
                        cw.openalex_topic_id,
                        cw.doi,
                        cw.arxiv_id_versioned,
                        cw.pmcid,
                        cw.s2_corpus_id,
                        cw.openalex_id,
                        cw.content_digest,
                        json.dumps(cw.bib_vec),
                        json.dumps(cw.code_mech_vec),
                        json.dumps(cw.repo_snapshot.__dict__) if cw.repo_snapshot else None,
                        json.dumps(cw.reported_metrics),
                        json.dumps(cw.assumptions),
                        json.dumps(cw.metadata),
                        cw.valid_from,
                        cw.valid_to,
                        cw.tx_from,
                        cw.tx_to,
                    ),
                )
                for sp in spans:
                    conn.execute(
                        "INSERT OR IGNORE INTO parsed_spans VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            sp.span_id,
                            sp.canonical_work_id,
                            sp.section_path,
                            sp.byte_start,
                            sp.byte_end,
                            sp.text,
                            sp.span_kind,
                            sp.parser_oci_digest,
                        ),
                    )
                for m in new_merges:
                    conn.execute(
                        "INSERT INTO entity_merges (alias_id, target_id, reason, tx_from, tx_to) VALUES (?, ?, ?, ?, ?)",
                        (m.alias_id, m.target_id, m.reason, m.tx_from, m.tx_to),
                    )
                for cit in work.citations:
                    dst = self.resolver.resolve_alias(cit["target_id"])
                    conn.execute(
                        "INSERT OR IGNORE INTO citation_edges VALUES (?, ?, ?, ?)",
                        (canonical_id, dst, cit.get("intent", "background"), tx_now),
                    )
                    self.csr.add_edge(canonical_id, dst, cit.get("intent", "background"))

            self._works_cache[canonical_id] = cw
            self.csr.add_node(canonical_id)
            return cw, False

    def ingest_batch(self, works: Iterable[WorkRecord]) -> dict[str, Any]:
        return self.ingest_stream(works, batch_size=250)

    def ingest_stream(self, works: Iterable[WorkRecord], batch_size: int = 250) -> dict[str, Any]:
        """Stream ingestion in bounded micro-batches with Iceberg-style snapshot watermarks."""
        ingested = 0
        merged = 0
        canonical_ids: list[str] = []
        chunk = 0
        for w in works:
            cw, was_dup = self.ingest_work(w)
            canonical_ids.append(cw.canonical_work_id)
            if was_dup:
                merged += 1
            else:
                ingested += 1
            chunk += 1
            if chunk >= batch_size:
                self.csr.compact()
                self._record_snapshot(ingested)
                chunk = 0
        self.csr.compact()
        snap_id = self._record_snapshot(ingested)
        return {
            "ingested_count": ingested,
            "merged_count": merged,
            "snapshot_id": snap_id,
            "total_layer0_works": len(self._works_cache),
            "canonical_work_ids": canonical_ids,
        }

    def get_work(self, work_id: str, as_of_tx: float | None = None) -> CanonicalWork | None:
        self._sync_if_stale()
        resolved = self.resolver.resolve_alias(work_id, as_of_tx=as_of_tx)
        return self._works_cache.get(resolved)

    def has_citation_key(self, key: str) -> bool:
        self._sync_if_stale()
        if key in self._works_cache:
            return True
        resolved = self.resolver.resolve_alias(key)
        if resolved in self._works_cache:
            return True
        low = key.lower().strip()
        for cw in self._works_cache.values():
            if (cw.doi and cw.doi.lower() == low) or (cw.arxiv_id_versioned and cw.arxiv_id_versioned.lower() == low):
                return True
            if cw.openalex_id and cw.openalex_id.lower() == low:
                return True
        return False

    def list_works(self, topic_id: str | None = None, vertical: DomainVertical | None = None) -> list[CanonicalWork]:
        self._sync_if_stale()
        results = list(self._works_cache.values())
        if topic_id is not None:
            results = [w for w in results if w.openalex_topic_id == topic_id]
        if vertical is not None:
            results = [w for w in results if w.vertical == vertical]
        return results

    def search_dual_space(
        self,
        query_text: str,
        top_k: int = 10,
        vertical: DomainVertical | None = None,
        topic_id: str | None = None,
        alpha_bib: float = 0.65,
    ) -> list[tuple[CanonicalWork, float]]:
        self._sync_if_stale()
        q_vec = deterministic_embed(query_text, dim=768)
        candidates = self.list_works(topic_id=topic_id, vertical=vertical)
        scored: list[tuple[CanonicalWork, float]] = []
        for cw in candidates:
            s_bib = cosine_similarity(q_vec, cw.bib_vec)
            s_code = cosine_similarity(q_vec, cw.code_mech_vec)
            score = alpha_bib * s_bib + (1.0 - alpha_bib) * s_code
            scored.append((cw, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def rank_frontier_works(self, topic_id: str, top_n: int = 5) -> list[CanonicalWork]:
        """Rank code-backed or formal-proof-backed works in a topic by citation centrality + recency."""
        self._sync_if_stale()
        in_deg = self.csr.in_degrees()
        works = self.list_works(topic_id=topic_id)
        scored: list[tuple[float, CanonicalWork]] = []
        for w in works:
            has_artifact = 1.0 if (w.repo_snapshot is not None or w.vertical == DomainVertical.FORMAL_MATH_PROOFS) else 0.2
            centrality = float(in_deg.get(w.canonical_work_id, 0))
            recency = max(0.0, (w.pub_year - 2015) / 15.0)
            score = has_artifact * (1.0 + 0.5 * np.log1p(centrality) + 0.3 * recency)
            scored.append((score, w))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [w for _, w in scored[:top_n]]

    def project_autonomous_work(
        self,
        claim_id: str,
        title: str,
        abstract: str,
        topic_id: str,
        vertical: DomainVertical,
        manuscript_tex: str,
        code_files: dict[str, str],
        metrics: dict[str, float],
        cited_work_ids: list[str],
        assumptions: list[dict[str, Any]],
        status_tag: str = "VERIFIED_CLAIM",
        evidence_mode: str = "MEASURED_REAL",
    ) -> CanonicalWork:
        """Project a committed ScientistTwo discovery back into Layer 0 with explicit origin & evidence_mode."""
        work = WorkRecord(
            raw_id=f"swarm_{claim_id}",
            source_origin=SourceOrigin.AUTONOMOUS_SWARM,
            title=title,
            abstract=abstract,
            authors=["ScientistTwo Autonomous Swarm"],
            pub_year=2026,
            vertical=vertical,
            openalex_topic_id=topic_id,
            methodology_summary=abstract,
            full_text_sections={"1_manuscript": manuscript_tex},
            citations=[{"target_id": cid, "intent": "extends"} for cid in cited_work_ids],
            repo_snapshot=None,
            reported_metrics=metrics,
            assumptions=assumptions,
            metadata={"claim_id": claim_id, "epistemic_status": status_tag, "evidence_mode": evidence_mode},
        )
        if code_files:
            from GAIA_engine.UIE.connectors import build_repo_snapshot
            work.repo_snapshot = build_repo_snapshot(
                {
                    "repo_uri": f"cas://swarm-repos/{claim_id}",
                    "files": code_files,
                    "primary_language": "lean" if vertical == DomainVertical.FORMAL_MATH_PROOFS else "python",
                }
            )
        cw, _ = self.ingest_work(work)
        self.csr.compact()
        self._record_snapshot(1)
        return cw
