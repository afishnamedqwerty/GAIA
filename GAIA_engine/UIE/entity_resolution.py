from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Iterable

from GAIA_engine.models import (
    CanonicalWork,
    WorkRecord,
    cosine_similarity,
    sha256_hex,
)


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.strip() or None


def split_arxiv_version(arxiv_id: str | None) -> tuple[str | None, str | None]:
    """Return (base_id, full_versioned_id). Pinning version preserves distinct text versions."""
    if not arxiv_id:
        return None, None
    cleaned = arxiv_id.strip().lower()
    if cleaned.startswith("arxiv:"):
        cleaned = cleaned[6:]
    m = re.match(r"^([a-z\-]+/\d+|\d{4}\.\d{4,5})(v\d+)?$", cleaned)
    if not m:
        return cleaned, cleaned
    base = m.group(1)
    ver = m.group(2) or "v1"
    return base, f"{base}{ver}"


def title_trigrams(title: str) -> set[str]:
    norm = re.sub(r"[^a-z0-9\s]", "", title.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if len(norm) < 3:
        return {norm} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def author_phonetic_key(authors: list[str]) -> str:
    """Simple Soundex-like phonetic key for first author's surname."""
    if not authors:
        return "UNKNOWN"
    first = authors[0].strip()
    surname = first.split()[-1] if first else "unknown"
    surname = re.sub(r"[^a-z]", "", surname.lower())
    if not surname:
        return "UNKNOWN"
    head = surname[0]
    mapping = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    }
    digits: list[str] = []
    prev = mapping.get(head, "")
    for ch in surname[1:]:
        code = mapping.get(ch, "")
        if code and code != prev:
            digits.append(code)
        prev = code
    return (head + "".join(digits) + "000")[:4].upper()


@dataclass(frozen=True)
class EntityMergeRecord:
    alias_id: str
    target_id: str
    reason: str
    tx_from: float
    tx_to: float | None = None


class BitemporalEntityResolver:
    """Bitemporal Entity Resolution Algebra with append-only equivalence-class union-find.

    Priority Lattice:
      DOI_norm > arXiv_base+ver > PMCID > S2_CorpusID > OpenAlex_ID > TitleAuthorYear_LSH
    """

    def __init__(self, jaccard_threshold: float = 0.90, cosine_threshold: float = 0.94):
        self.jaccard_threshold = jaccard_threshold
        self.cosine_threshold = cosine_threshold
        self._id_to_canonical: dict[str, str] = {}
        self._merges: list[EntityMergeRecord] = []
        self._redirect_map: dict[str, str] = {}
        self._lsh_buckets: dict[tuple[str, int], list[tuple[str, set[str], list[float]]]] = {}

    def resolve_alias(self, work_id: str, as_of_tx: float | None = None) -> str:
        """Dereference work_id through append-only entity_merges (optionally bitemporally)."""
        curr = work_id
        visited: set[str] = set()
        if as_of_tx is None:
            while curr in self._redirect_map and curr not in visited:
                visited.add(curr)
                curr = self._redirect_map[curr]
            return curr

        # Point-in-time dereference at transaction time as_of_tx
        while curr not in visited:
            visited.add(curr)
            nxt = None
            for rec in self._merges:
                if rec.alias_id == curr and rec.tx_from <= as_of_tx and (rec.tx_to is None or as_of_tx < rec.tx_to):
                    nxt = rec.target_id
            if nxt is None:
                break
            curr = nxt
        return curr

    def _extract_exact_keys(self, work: WorkRecord) -> list[tuple[int, str, str]]:
        """Return ordered list of (priority_rank, key_str, family_seed)."""
        keys: list[tuple[int, str, str]] = []
        doi = normalize_doi(work.doi)
        if doi:
            keys.append((1, f"doi:{doi}", f"doi:{doi}"))
        arxiv_base, arxiv_ver = split_arxiv_version(work.arxiv_id_versioned)
        if arxiv_ver:
            keys.append((2, f"arxiv:{arxiv_ver}", f"arxiv_family:{arxiv_base}"))
        if work.pmcid:
            pmcid = work.pmcid.strip().upper()
            keys.append((3, f"pmcid:{pmcid}", f"pmcid:{pmcid}"))
        if work.s2_corpus_id:
            s2 = str(work.s2_corpus_id).strip()
            keys.append((4, f"s2:{s2}", f"s2:{s2}"))
        if work.openalex_id:
            oa = work.openalex_id.strip().lower()
            keys.append((5, f"oa:{oa}", f"oa:{oa}"))
        return keys

    def resolve_or_mint(
        self, work: WorkRecord, bib_vec: list[float], tx_time: float | None = None
    ) -> tuple[str, str, bool, list[EntityMergeRecord]]:
        """Resolve WorkRecord to (canonical_work_id, work_family_id, is_duplicate, new_merges).

        Preserves distinct canonical_work_id digests for distinct arXiv versions while linking
        them under the same work_family_id. Appends redirect records rather than mutating history.
        """
        now = tx_time if tx_time is not None else time.time()
        exact_keys = self._extract_exact_keys(work)
        new_merges: list[EntityMergeRecord] = []

        # 1. Exact-Key Priority Lattice check
        matched_ids: list[tuple[int, str]] = []
        for rank, key_str, _ in exact_keys:
            if key_str in self._id_to_canonical:
                canon = self.resolve_alias(self._id_to_canonical[key_str])
                matched_ids.append((rank, canon))

        if matched_ids:
            # Highest priority (lowest rank number) wins as canonical target
            matched_ids.sort(key=lambda item: item[0])
            primary_id = matched_ids[0][1]
            # If multiple previously distinct canonical IDs matched, append union-find redirects
            seen_targets = {primary_id}
            for _, other_id in matched_ids[1:]:
                if other_id not in seen_targets:
                    seen_targets.add(other_id)
                    merge_rec = EntityMergeRecord(
                        alias_id=other_id,
                        target_id=primary_id,
                        reason="EXACT_KEY_LATTICE_MERGE",
                        tx_from=now,
                    )
                    self._merges.append(merge_rec)
                    self._redirect_map[other_id] = primary_id
                    new_merges.append(merge_rec)

            for _, key_str, _ in exact_keys:
                self._id_to_canonical[key_str] = primary_id
            family_id = self._compute_family_id(work, exact_keys, primary_id)
            return primary_id, family_id, True, new_merges

        # 2. Fuzzy Fallback Resolution (MinHash/LSH bucket + Jaccard >= 0.90 + SPECTER2 cos >= 0.94)
        # Skip fuzzy collapsing if work has a distinct versioned arXiv ID (versions stay distinct!)
        arxiv_base, arxiv_ver = split_arxiv_version(work.arxiv_id_versioned)
        trigrams = title_trigrams(work.title)
        phonetic = author_phonetic_key(work.authors)

        if not arxiv_ver:
            for yr in (work.pub_year - 1, work.pub_year, work.pub_year + 1):
                for cand_id, cand_trigrams, cand_vec in self._lsh_buckets.get((phonetic, yr), []):
                    jacc = jaccard_similarity(trigrams, cand_trigrams)
                    if jacc >= self.jaccard_threshold:
                        cos = cosine_similarity(bib_vec, cand_vec)
                        if cos >= self.cosine_threshold:
                            target = self.resolve_alias(cand_id)
                            for _, key_str, _ in exact_keys:
                                self._id_to_canonical[key_str] = target
                            family_id = self._compute_family_id(work, exact_keys, target)
                            return target, family_id, True, new_merges

        # 3. Mint new deterministic canonical_work_id
        if exact_keys:
            primary_seed = exact_keys[0][1]
        else:
            primary_seed = f"lsh:{phonetic}:{work.pub_year}:{work.title.strip().lower()}"
        canonical_work_id = f"cw_{sha256_hex(primary_seed)[:24]}"
        family_id = self._compute_family_id(work, exact_keys, canonical_work_id)

        for _, key_str, _ in exact_keys:
            self._id_to_canonical[key_str] = canonical_work_id
        self._lsh_buckets.setdefault((phonetic, work.pub_year), []).append(
            (canonical_work_id, trigrams, bib_vec)
        )
        return canonical_work_id, family_id, False, new_merges

    def _compute_family_id(
        self, work: WorkRecord, exact_keys: list[tuple[int, str, str]], fallback_id: str
    ) -> str:
        arxiv_base, _ = split_arxiv_version(work.arxiv_id_versioned)
        if arxiv_base:
            return f"wf_{sha256_hex(f'arxiv_family:{arxiv_base}')[:20]}"
        if exact_keys:
            return f"wf_{sha256_hex(exact_keys[0][2])[:20]}"
        return f"wf_{sha256_hex(fallback_id)[:20]}"

    def merge_canonical_ids(self, alias_id: str, target_id: str, reason: str = "MANUAL_AUDIT") -> EntityMergeRecord:
        now = time.time()
        resolved_target = self.resolve_alias(target_id)
        rec = EntityMergeRecord(
            alias_id=alias_id,
            target_id=resolved_target,
            reason=reason,
            tx_from=now,
        )
        self._merges.append(rec)
        self._redirect_map[alias_id] = resolved_target
        return rec

    @property
    def merge_log(self) -> list[EntityMergeRecord]:
        return list(self._merges)

    def hydrate_from_existing(self, works: Iterable[CanonicalWork], merges: Iterable[EntityMergeRecord]) -> None:
        for rec in merges:
            self._merges.append(rec)
            self._redirect_map[rec.alias_id] = rec.target_id
        for w in works:
            dummy = WorkRecord(
                raw_id=w.canonical_work_id,
                source_origin=w.source_origin,
                title=w.title,
                abstract=w.abstract,
                authors=w.authors,
                pub_year=w.pub_year,
                vertical=w.vertical,
                doi=w.doi,
                arxiv_id_versioned=w.arxiv_id_versioned,
                pmcid=w.pmcid,
                s2_corpus_id=w.s2_corpus_id,
                openalex_id=w.openalex_id,
            )
            for _, key_str, _ in self._extract_exact_keys(dummy):
                self._id_to_canonical[key_str] = w.canonical_work_id
            phonetic = author_phonetic_key(w.authors)
            self._lsh_buckets.setdefault((phonetic, w.pub_year), []).append(
                (w.canonical_work_id, title_trigrams(w.title), w.bib_vec)
            )
