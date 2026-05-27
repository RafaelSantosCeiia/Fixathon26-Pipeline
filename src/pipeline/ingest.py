"""Content-based ingestion of raw PDFs and JSONs into panel bundles.

The classifier never trusts filenames. Every PDF page is opened and
fingerprinted by its text markers:

  - "BILL OF MATERIALS"  -> BOM page
  - "DESENHO TÉCNICO"    -> CAD page (currently informational only)
  - header "ID / Operação / Descrição" + opNNN rows -> operation dictionary

Panel identity comes from the `PID-...` token on the page; the JSON
`OP_*.json` files are the spine that link a panel to its real operation
sequence and durations.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from .config import BOMItem, OpDictEntry, PanelBundle, PanelOperation


PANEL_ID_RE = re.compile(r"PID-[A-Z0-9]+-\d+x\d+")
OP_ID_RE = re.compile(r"\bop\d{3}\b")
OP_ID_FULL_RE = re.compile(r"^op\d{3}$")
OP_PRODUCAO_RE = re.compile(r"OP-\d{4}-\d{3}")
PT_TYPE_RE = re.compile(r"\bPT[1-9]\b")
DIMS_RE = re.compile(r"(\d+)[×x](\d+)(?:[×x](\d+))?\s*mm")

BOM_MARKER = "BILL OF MATERIALS"
CAD_MARKER = "DESENHO TÉCNICO"


# --- public dataclasses ----------------------------------------------------


@dataclass
class PageRecord:
    pdf_path: Path
    page_num: int
    doc_type: str  # "bom" | "cad" | "op_dict" | "unknown"
    text: str


@dataclass
class Ingested:
    """Panel bundles keyed by `op_producao` (e.g. 'OP-2026-001').

    Each production order is one run with its own logged durations even when
    the underlying panel_id (e.g. 'PID-PT1-400x500') is shared across orders.
    """
    panels: dict[str, PanelBundle] = field(default_factory=dict)
    op_dicts: dict[str, list[OpDictEntry]] = field(default_factory=dict)  # by panel_tipo
    unknown_pages: list[PageRecord] = field(default_factory=list)


# --- classifiers / parsers -------------------------------------------------


def classify_page(text: str) -> str:
    if BOM_MARKER in text:
        return "bom"
    if CAD_MARKER in text:
        return "cad"
    if "Operação" in text and "Descrição" in text and len(OP_ID_RE.findall(text)) >= 5:
        return "op_dict"
    return "unknown"


def _extract_panel_attrs(text: str) -> dict:
    attrs: dict = {}
    m = PANEL_ID_RE.search(text)
    if m:
        attrs["panel_id"] = m.group(0)
    m = PT_TYPE_RE.search(text)
    if m:
        attrs["panel_tipo"] = m.group(0)
    m = OP_PRODUCAO_RE.search(text)
    if m:
        attrs["op_producao"] = m.group(0)
    m = re.search(r"Cat:\s*([A-Z])", text)
    if m:
        attrs["categoria"] = m.group(1)
    m = re.search(r"Cladding:\s*([^\n|]+)", text)
    if m:
        attrs["cladding_material"] = m.group(1).strip()
    m = DIMS_RE.search(text)
    if m:
        attrs["largura_mm"] = int(m.group(1))
        attrs["altura_mm"] = int(m.group(2))
        if m.group(3):
            attrs["espessura_mm"] = int(m.group(3))
    return attrs


def parse_bom_rows(text: str) -> list[BOMItem]:
    """The BOM table prints, after a `# Item Material Especificação Qtd Un`
    header, one row at a time. Each row starts with a numeric line (`1`, `2`...);
    the trailing four lines of the row are always `material, espec, qtd, un`.
    The `item` field can span 1+ lines (e.g. "Parafuso de\\nmontagem").
    """
    lines = [ln.strip() for ln in text.splitlines()]
    # locate header "#" followed by "Item"
    start = None
    for i, ln in enumerate(lines):
        if ln == "#" and i + 5 < len(lines) and lines[i + 1] == "Item":
            start = i + 6
            break
    if start is None:
        return []

    # locate digit-only lines from `start` onward that look like row numbers
    row_starts: list[int] = []
    expected = 1
    for j in range(start, len(lines)):
        if lines[j].isdigit() and int(lines[j]) == expected:
            row_starts.append(j)
            expected += 1
    if not row_starts:
        return []

    out: list[BOMItem] = []
    for k, rs in enumerate(row_starts):
        end = row_starts[k + 1] if k + 1 < len(row_starts) else len(lines)
        # walk back from `end` to find the last 4 non-empty lines for
        # material / espec / qtd / un. allow trailing footer noise.
        block = [ln for ln in lines[rs + 1:end] if ln]
        # find qtd: scan from the tail for a numeric-castable line
        # whose successor is a short unit (un / rolo / kg / ...).
        qtd_idx = None
        for t in range(len(block) - 2, 0, -1):
            try:
                float(block[t].replace(",", "."))
            except ValueError:
                continue
            if 1 <= len(block[t + 1]) <= 6 and not block[t + 1].replace(".", "").isdigit():
                qtd_idx = t
                break
        if qtd_idx is None or qtd_idx < 2:
            continue
        un = block[qtd_idx + 1]
        try:
            qtd = float(block[qtd_idx].replace(",", "."))
        except ValueError:
            continue
        especificacao = block[qtd_idx - 1]
        material = block[qtd_idx - 2]
        item = " ".join(block[: qtd_idx - 2])
        out.append(BOMItem(
            idx=int(lines[rs]),
            item=item,
            material=material,
            especificacao=especificacao,
            qtd=qtd,
            un=un,
        ))
    return out


def parse_op_dict(text: str) -> list[OpDictEntry]:
    """Parse a `PT*` page into ordered op-dictionary entries.

    We treat everything between two `opNNN` lines as one combined
    operation/description blob — splitting reliably with column boundaries
    would require bbox inspection and is not needed downstream yet.
    """
    lines = text.splitlines()
    positions: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if OP_ID_FULL_RE.match(s):
            positions.append((i, s))
    out: list[OpDictEntry] = []
    for order, (idx, op_id) in enumerate(positions):
        next_idx = positions[order + 1][0] if order + 1 < len(positions) else len(lines)
        block = " ".join(ln.strip() for ln in lines[idx + 1:next_idx] if ln.strip())
        out.append(OpDictEntry(op_id=op_id, descricao=block, order=order))
    return out


# --- ingestion driver ------------------------------------------------------


def ingest(raw_dir: Path) -> Ingested:
    out = Ingested()
    pdfs = sorted(raw_dir.rglob("*.pdf"))
    jsons = sorted(raw_dir.rglob("*.json"))

    # phase 1: classify every page; collect candidates per type
    pages: list[PageRecord] = []
    for pdf in pdfs:
        try:
            doc = fitz.open(pdf)
        except Exception:
            continue
        for pno, page in enumerate(doc):
            text = page.get_text()
            doc_type = classify_page(text)
            pages.append(PageRecord(pdf, pno, doc_type, text))

    def _get(op_producao: str, panel_id: str | None = None) -> PanelBundle:
        if op_producao not in out.panels:
            out.panels[op_producao] = PanelBundle(panel_id=panel_id or "")
            out.panels[op_producao].op_producao = op_producao
        b = out.panels[op_producao]
        if panel_id and not b.panel_id:
            b.panel_id = panel_id
        return b

    # phase 2: BOM pages -> panel bundles keyed by op_producao
    for pr in pages:
        if pr.doc_type != "bom":
            continue
        attrs = _extract_panel_attrs(pr.text)
        op_prod = attrs.get("op_producao")
        if not op_prod:
            out.unknown_pages.append(pr)
            continue
        b = _get(op_prod, attrs.get("panel_id"))
        for k in ("panel_tipo", "categoria", "cladding_material",
                  "largura_mm", "altura_mm", "espessura_mm"):
            v = attrs.get(k)
            if v is not None and getattr(b, k) is None:
                setattr(b, k, v)
        if not b.bom_items:
            b.bom_items = parse_bom_rows(pr.text)
        b.source_files.append(f"{pr.pdf_path.name}#p{pr.page_num}")

    # phase 3: CAD pages -> fill missing attrs (informational)
    for pr in pages:
        if pr.doc_type != "cad":
            continue
        attrs = _extract_panel_attrs(pr.text)
        op_prod = attrs.get("op_producao")
        if not op_prod:
            continue
        b = _get(op_prod, attrs.get("panel_id"))
        for k in ("panel_tipo", "categoria", "cladding_material",
                  "largura_mm", "altura_mm", "espessura_mm"):
            v = attrs.get(k)
            if v is not None and getattr(b, k) is None:
                setattr(b, k, v)
        b.source_files.append(f"{pr.pdf_path.name}#p{pr.page_num}")

    # phase 4: JSONs are the operational ground truth (one per op_producao)
    for jp in jsons:
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        op_prod = data.get("ordem_producao")
        if not op_prod:
            continue
        b = _get(op_prod, data.get("painel_id"))
        b.panel_tipo = b.panel_tipo or data.get("painel_tipo")
        b.categoria = b.categoria or data.get("categoria")
        dims = data.get("dimensoes") or {}
        b.largura_mm = b.largura_mm or dims.get("largura_mm")
        b.altura_mm = b.altura_mm or dims.get("altura_mm")
        b.espessura_mm = b.espessura_mm or dims.get("espessura_mm")
        b.total_seg = data.get("total_seg")
        ops = []
        for order, o in enumerate(data.get("operacoes", [])):
            ops.append(PanelOperation(
                op_id=o["op_id"],
                duracao_seg=float(o["duracao_seg"]),
                timestamp_inicio=float(o["timestamp_inicio"]),
                timestamp_fim=float(o["timestamp_fim"]),
                order=order,
            ))
        b.operations = ops
        b.source_files.append(jp.name)

    # phase 5: op_dict pages -> bind to panel_tipo by op-set overlap with JSONs
    op_dict_candidates: list[tuple[PageRecord, list[OpDictEntry]]] = []
    for pr in pages:
        if pr.doc_type != "op_dict":
            continue
        entries = parse_op_dict(pr.text)
        if entries:
            op_dict_candidates.append((pr, entries))

    # known op-sets per panel_tipo from observed JSONs
    type_to_ops: dict[str, set[str]] = {}
    for b in out.panels.values():
        if not b.panel_tipo:
            continue
        type_to_ops.setdefault(b.panel_tipo, set()).update(o.op_id for o in b.operations)

    for pr, entries in op_dict_candidates:
        entry_ops = {e.op_id for e in entries}
        # try op-set match first
        best_tipo, best_score = None, 0.0
        for tipo, ops in type_to_ops.items():
            if not ops:
                continue
            inter = len(entry_ops & ops)
            score = inter / max(1, len(ops))
            if score > best_score:
                best_tipo, best_score = tipo, score
        # filename hint as fallback
        if best_score < 0.6:
            m = PT_TYPE_RE.search(pr.pdf_path.stem)
            if m:
                best_tipo = m.group(0)
        if best_tipo:
            out.op_dicts.setdefault(best_tipo, entries)
        else:
            out.unknown_pages.append(pr)

    return out
