from __future__ import annotations

import hashlib
import re
from typing import Any

from scientist_two.types_and_guards import (
    ClaimToLogBinding,
    DAGCommitClient,
    MetricHallucinationError,
    SAVIGateResult,
    SignedExperimentRun,
)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_latex_to_pdf_bytes(title: str, hydrated_tex: str) -> bytes:
    """Pure-Python deterministic multi-page PDF 1.4 artifact renderer (valid xref, multi-page pagination)."""
    plain = re.sub(r"\\(documentclass|usepackage|begin|end)\{[^}]*\}", "", hydrated_tex)
    plain = re.sub(r"\\section\{([^}]*)\}", r"\n=== \1 ===\n", plain)
    plain = re.sub(r"\\cite\{([^}]*)\}", r"[\1]", plain)
    plain = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", plain)
    lines: list[str] = [title, "-" * min(72, len(title))]
    for raw_line in plain.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        while len(stripped) > 84:
            lines.append(stripped[:84])
            stripped = stripped[84:]
        lines.append(stripped)

    lines_per_page = 46
    pages_lines = [lines[i : i + lines_per_page] for i in range(0, max(1, len(lines)), lines_per_page)]
    num_pages = len(pages_lines)

    # Object numbering: 1=Catalog, 2=Pages, 3=Font, then per page (page_obj_id, content_obj_id)
    page_obj_ids: list[int] = []
    page_objs: list[bytes] = []
    next_id = 4
    for p_idx, p_lines in enumerate(pages_lines):
        p_id = next_id
        c_id = next_id + 1
        next_id += 2
        page_obj_ids.append(p_id)

        stream_ops = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
        footer = f"-- Page {p_idx + 1} of {num_pages} --"
        for idx, ln in enumerate(p_lines + ["", footer]):
            esc = _pdf_escape(ln.encode("ascii", errors="replace").decode("ascii"))
            if idx == 0:
                stream_ops.append(f"({esc}) Tj")
            else:
                stream_ops.append(f"T* ({esc}) Tj")
        stream_ops.append("ET")
        stream_data = "\n".join(stream_ops).encode("latin-1")

        page_objs.append(
            f"{p_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {c_id} 0 R /Resources << /Font << /F1 3 0 R >> >> >> endobj\n".encode("latin-1")
        )
        page_objs.append(
            f"{c_id} 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1") + stream_data + b"\nendstream endobj\n"
        )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        f"2 0 obj << /Type /Pages /Kids [{kids_str}] /Count {num_pages} >> endobj\n".encode("latin-1"),
        b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ] + page_objs

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(buf)


class GroundedManuscriptCompiler:
    """Deterministic Macro-Hydrated LaTeX Compiler & PDF Generator (Zero Metric Hallucination)."""

    MACRO_PATTERN = re.compile(r"\\(metric|cs|evalue)\{([a-zA-Z0-9_\-]+)\}\{([a-zA-Z0-9_\-\.]+)\}")
    CITE_PATTERN = re.compile(r"\\cite\{([a-zA-Z0-9_,\-\s\.:/]+)\}")
    RESULTS_SECTION_PATTERN = re.compile(
        r"\\section\{(Results|Ablation|Experiments|Abstract)\}(.*?)(?=\\section\{|\\end\{document\}|$)", re.S
    )
    TABLE_PATTERN = re.compile(r"\\begin\{table\}(.*?)\\end\{table\}", re.S)
    RAW_FLOAT_PATTERN = re.compile(r"(?<!\{)\b\d+\.\d{2,}\b(?!\})")

    def __init__(self, dag_client: DAGCommitClient):
        self.dag_client = dag_client

    async def compile_and_verify(
        self,
        raw_tex_template: str,
        signed_runs: dict[str, SignedExperimentRun],
        savi_map: dict[str, SAVIGateResult],
        title: str = "Autonomous Research Discovery",
    ) -> tuple[str, bytes, str, tuple[ClaimToLogBinding, ...]]:
        """Lint ungrounded floats, validate Layer 0 citations, hydrate macros, and compile PDF."""
        # 1. Verify zero raw ungrounded floats inside Results/Ablation/Experiments/Abstract/Tables
        for match in self.RESULTS_SECTION_PATTERN.finditer(raw_tex_template):
            body_without_macros = self.MACRO_PATTERN.sub("", match.group(2))
            if self.RAW_FLOAT_PATTERN.search(body_without_macros):
                raise MetricHallucinationError(
                    f"Unbound numeric literal detected in section '{match.group(1)}'. Use \\metric, \\cs, or \\evalue macros."
                )
        for tmatch in self.TABLE_PATTERN.finditer(raw_tex_template):
            body_without_macros = self.MACRO_PATTERN.sub("", tmatch.group(1))
            if self.RAW_FLOAT_PATTERN.search(body_without_macros):
                raise MetricHallucinationError(
                    "Unbound numeric literal detected inside table block. Use \\metric, \\cs, or \\evalue macros."
                )

        # 2. Verify all citations resolve in Layer 0 canonical works
        cited_keys: list[str] = []
        for m in self.CITE_PATTERN.finditer(raw_tex_template):
            cited_keys.extend(k.strip() for k in m.group(1).split(",") if k.strip())
        if cited_keys:
            missing = await self.dag_client.verify_layer0_citations(sorted(set(cited_keys)))
            if missing:
                raise ValueError(f"Hallucinated or unindexed Layer 0 citations: {missing}")

        # 3. Deterministically hydrate macros from signed Harness artifacts
        bindings: list[ClaimToLogBinding] = []

        def _replace(match: re.Match[str]) -> str:
            macro_type, run_id, key = match.group(1), match.group(2), match.group(3)
            if run_id not in signed_runs:
                raise KeyError(f"Macro references unknown signed run_id '{run_id}'")
            run = signed_runs[run_id]
            savi = savi_map.get(run_id)
            if macro_type == "metric":
                if key == "mean_gain":
                    val = f"{run.mean_gain:.4f}"
                elif key in run.resource_vector:
                    val = f"{run.resource_vector[key]:.4f}"
                else:
                    raise KeyError(f"Unknown metric key '{key}' for run '{run_id}'")
            elif macro_type == "cs":
                assert savi is not None, f"Missing SAVI result for run '{run_id}'"
                val = f"[{savi.cs_lower:.4f}, {savi.cs_upper:.4f}]"
            else:
                assert savi is not None, f"Missing SAVI result for run '{run_id}'"
                val = f"{savi.e_value:.2f}" if savi.e_value < 1e12 else "inf"
            binding_key = key if macro_type == "metric" else f"{macro_type}:{key}"
            bindings.append(ClaimToLogBinding(match.group(0), run_id, binding_key, val, run.harness_signature))
            return val

        hydrated_tex = self.MACRO_PATTERN.sub(_replace, raw_tex_template)
        pdf_bytes = render_latex_to_pdf_bytes(title, hydrated_tex)
        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()
        return hydrated_tex, pdf_bytes, pdf_hash, tuple(bindings)
