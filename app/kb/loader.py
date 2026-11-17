"""Build the knowledge base from the dataset folder.

Three record types come out of here:

documents  one per source file (PDF, TXT, structured CSV) with bucket and source entity
facts      one per Parameter/Value/Unit row (PDF tables, xlsx sheets, structured CSVs) and
           per revision statement; this is what the *lookup* pattern queries
passages   short evidence texts (fact sentences + prose sections) that the keyword and
           vector patterns search and the NLI model reads

The bucket is one of the three the project abstract defines.  Unstructured procedures and
policies are Foxconn-internal documents, so they go to ``internal_departments``; their
original folder is kept in ``source_folder``.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.kb.sources import EXTERNAL_FOLDERS, canonical_department
from app.kb.text_utils import canonical_unit, normalize_value_text, parse_number
from app.services.chunking import clean_text, parse_header_metadata, parse_parameter_table

BUCKETS = ("product_specs", "internal_departments", "external_bodies")
PRODUCT_ID = "IP17"
PRODUCT_NAME = "iPhone 17"

# structured CSV -> (bucket, default source entity, mirrored document)
STRUCTURED_TABLES = {
    "component_specs": ("product_specs", "R&D"),
    "quality_metrics": ("internal_departments", None),
    "manufacturing_records": ("internal_departments", "Manufacturing"),
    "defect_records": ("internal_departments", "Manufacturing"),
    "supplier_records": ("external_bodies", "Component Suppliers"),
    "test_results": ("product_specs", "Testing"),
    "product_master": ("product_specs", "Data Management"),
}
# traceability and claim_evidence describe links/labels, not product facts.


@dataclass
class KnowledgeBase:
    documents: dict[str, dict] = field(default_factory=dict)
    facts: list[dict] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)

    def stats(self) -> dict:
        by_bucket = defaultdict(int)
        for d in self.documents.values():
            by_bucket[d["bucket"]] += 1
        return {
            "documents": len(self.documents),
            "documents_by_bucket": dict(by_bucket),
            "facts": len(self.facts),
            "passages": len(self.passages),
        }


def humanize(text: Optional[str]) -> str:
    if not text:
        return ""
    text = text.replace("_", " ").replace("QA QC", "QA/QC").strip()
    return re.sub(r"\s+", " ", text)


def _subject(topic: str, bucket: str, source_entity: str) -> str:
    """What the facts in a document are *about* (battery, camera, packaging operations...)."""
    root = (topic or "").split("_")[0]
    if bucket == "product_specs":
        return root
    return humanize(topic) or source_entity


def _value_fields(value: str, unit: str) -> dict:
    num = parse_number(value)
    text = normalize_value_text(value)
    # "6-core", "4K", "f/1.6", "AQL 1.0", "2622 × 1206": keep the number but remember that
    # the value is not a plain quantity, so a string comparison is also attempted.
    plain_number = bool(re.fullmatch(r"[-+±]?\d[\d,]*(\.\d+)?", value.strip().replace(" ", "")))
    return {
        "value": value.strip(),
        "value_norm": text,
        "value_num": num,
        "value_is_number": plain_number,
        "unit": unit.strip(),
        "unit_canonical": canonical_unit(unit) or canonical_unit(re.sub(r"^[\d.,\s]+", "", value)) ,
    }


def fact_sentence(fact: dict) -> str:
    unit = fact["unit"]
    unit_txt = ""
    if canonical_unit(unit) and unit.lower() not in fact["value"].lower():
        unit_txt = f" {unit}"
    scope = fact["scope"]
    return (f"{PRODUCT_NAME} {scope}: {fact['attribute']} is {fact['value']}{unit_txt} "
            f"(source: {fact['source_entity']}, {fact['document_id']}).")


# ---------------------------------------------------------------------------
# document readers
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> str:
    from app.services.ingestion_service import extract_text

    return extract_text(path)


def _title_from_pdf(text: str) -> str:
    for line in text.splitlines()[:6]:
        if "—" in line and "iPhone" in line:
            return line.strip()
    return ""


def _document_record(path: Path, root: Path, text: str) -> dict:
    rel = path.relative_to(root).as_posix()
    folder = rel.split("/")[0]
    meta = parse_header_metadata(text, path, folder)
    doc_id = meta["document_id"].strip()
    raw_dept = (meta.get("department") or "").strip()
    if folder == "external_bodies":
        source_entity = EXTERNAL_FOLDERS.get(rel.split("/")[1], "External body")
    else:
        source_entity = canonical_department(raw_dept) or "Unknown"
    bucket = folder if folder in BUCKETS else "internal_departments"
    topic = meta.get("topic") or meta.get("category") or ""
    title = _title_from_pdf(text) or (re.search(r"(?m)^Title:\s*(.+)$", text) or [None, ""])[1]
    doc_type = humanize(meta.get("document_type")) or title
    return {
        "document_id": doc_id,
        "product_id": PRODUCT_ID,
        "product": PRODUCT_NAME,
        "bucket": bucket,
        "source_folder": folder,
        "subfolder": rel.split("/")[1] if "/" in rel else "",
        "source_entity": source_entity,
        "department_raw": raw_dept,
        "document_type": doc_type,
        "title": title.replace("(Synthetic)", "").strip() or doc_type,
        "topic": topic,
        "revision": (meta.get("revision") or "1.0").strip(),
        "date": meta.get("date"),
        "status": "active",
        "relative_path": rel,
        "file_type": path.suffix.lower().lstrip("."),
    }


def _make_fact(doc: dict, row: dict, origin: str, idx: int, section: str = "") -> dict:
    attribute = row["parameter"].strip()
    is_step = bool(re.match(r"(?i)^step \d+$", attribute))
    scope = doc["document_type"] + (f" - {section}" if section else "")
    fact = {
        "fact_id": f"{doc['document_id']}::{origin}::{idx:03d}",
        "kind": "step" if is_step else "spec",
        "product_id": PRODUCT_ID,
        "document_id": doc["document_id"],
        "bucket": doc["bucket"],
        "source_entity": doc["source_entity"],
        "topic": doc["topic"],
        "subject": _subject(doc["topic"], doc["bucket"], doc["source_entity"]),
        "document_type": doc["document_type"],
        "section": section,
        "scope": scope,
        "attribute": attribute,
        "attribute_aliases": [],
        "origin": origin,
        "revision": doc["revision"],
        "is_current": True,
        "status": "active",
        **_value_fields(row["value"], row.get("unit", "")),
    }
    fact["sentence"] = fact_sentence(fact)
    return fact


def _prose_passages(doc: dict, text: str) -> list[dict]:
    """Numbered sections / evidence blocks of a TXT document, and trailing prose of PDFs."""
    body = text
    # drop the header block
    body = re.sub(r"(?s)^.*?(?=\n\s*1\.\s+[A-Z])", "", body, count=1) if re.search(r"\n\s*1\.\s+[A-Z]", body) else body
    parts = re.split(r"(?m)^(?=\d+\.\s+[A-Z][A-Z /&-]{3,}$|DOCUMENT-SPECIFIC EVIDENCE MODEL$|SYNTHETIC SCENARIO$|"
                     r"DISTINCTIVE EVIDENCE FIELDS$|Acceptance (?:Rule|Criteria)$)", body)
    out = []
    for i, part in enumerate(p.strip() for p in parts):
        if not part or len(part.split()) < 6:
            continue
        lines = part.splitlines()
        heading = lines[0].strip()
        content = " ".join(l.strip() for l in lines[1:] if l.strip()) or heading
        if re.search(r"(?i)research use|dataset note|public grounding", heading):
            continue
        if doc["file_type"] == "pdf" and not heading.lower().startswith("acceptance"):
            continue  # PDF tables are already facts; only their acceptance prose is new evidence
        content = re.split(r"\s*Dataset Note\b|\s*This document is synthetic research data", content)[0].strip()
        if content:
            out.append({"heading": re.sub(r"^\d+\.\s+", "", heading).title(), "text": content})
    return out


def _structured_rows(root: Path) -> list[tuple[str, dict]]:
    out = []
    base = root / "structured_data"
    for table in STRUCTURED_TABLES:
        path = base / table / f"{table}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                out.append((table, row))
    return out


def _xlsx_rows(path: Path) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True)
        header = [str(h or "").strip() for h in next(it, [])]
        for values in it:
            rec = {h: ("" if v is None else str(v)) for h, v in zip(header, values)}
            if rec.get("Attribute"):
                rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def build_knowledge_base(dataset_root: Path) -> KnowledgeBase:
    kb = KnowledgeBase()
    texts: dict[str, str] = {}

    # 1. text documents (PDF/TXT)
    for path in sorted(dataset_root.rglob("*")):
        if path.suffix.lower() not in {".pdf", ".txt"} or not path.is_file():
            continue
        rel = path.relative_to(dataset_root).as_posix()
        if rel.split("/")[0] not in {"product_specs", "internal_departments", "external_bodies", "unstructured"}:
            continue
        if path.name.upper().startswith("PUBLIC_"):
            continue
        text = clean_text(_read_text(path))
        if not text.strip():
            continue
        doc = _document_record(path, dataset_root, text)
        kb.documents[doc["document_id"]] = doc
        texts[doc["document_id"]] = text

    # documents without a Department header take the majority source of their folder
    by_folder = defaultdict(list)
    for d in kb.documents.values():
        by_folder[d["relative_path"].rsplit("/", 1)[0]].append(d)
    for d in kb.documents.values():
        if d["source_entity"] == "Unknown":
            siblings = [s["source_entity"] for s in by_folder[d["relative_path"].rsplit("/", 1)[0]]
                        if s["source_entity"] != "Unknown"]
            if siblings:
                d["source_entity"] = max(set(siblings), key=siblings.count)

    # 2. table facts from PDFs
    for doc_id, text in texts.items():
        doc = kb.documents[doc_id]
        for i, row in enumerate(parse_parameter_table(text)):
            kb.facts.append(_make_fact(doc, row, "pdf", i, row.get("section", "")))

    # 3. xlsx mirrors: same fact under another name becomes an alias; new facts are added
    index = defaultdict(list)
    for f in kb.facts:
        index[f["document_id"]].append(f)
    for path in sorted(dataset_root.rglob("*.xlsx")):
        if path.parent.parent.name not in {"product_specs", "internal_departments", "external_bodies"}:
            continue
        for k, row in enumerate(_xlsx_rows(path)):
            target = row.get("Source_Document_ID", "").strip()
            if target not in kb.documents:
                continue
            attr, value, unit = row["Attribute"].strip(), row.get("Value", ""), row.get("Unit", "")
            same_name = [f for f in index[target] if f["attribute"].lower() == attr.lower()]
            if same_name:
                continue
            v = _value_fields(value, unit)
            same_value = [f for f in index[target]
                          if (v["value_num"] is not None and f["value_num"] == v["value_num"]
                              and (canonical_unit(unit) or "x") in {f["unit_canonical"] or "x", canonical_unit(unit) or "x"})
                          or (v["value_num"] is None and f["value_norm"] == v["value_norm"])]
            if len(same_value) == 1:
                same_value[0]["attribute_aliases"].append(attr)
                continue
            fact = _make_fact(kb.documents[target], {"parameter": attr, "value": value, "unit": unit}, "xlsx", k)
            kb.facts.append(fact)
            index[target].append(fact)

    # 4. structured CSV tables (their own SD-* documents)
    for table, row in _structured_rows(dataset_root):
        bucket, default_src = STRUCTURED_TABLES[table]
        doc_id = f"SD-IP17-{table.upper()}-CSV-001"
        ref = (row.get("source_reference") or "").strip()
        src = canonical_department(ref) if ref and ref.lower() not in {"synthetic", "synthetic_dataset"} else None
        if table == "test_results":
            src = "Testing"
        source_entity = src if src in _KNOWN_SOURCES else (default_src or "Data Management")
        if table == "quality_metrics" and source_entity == "Data Management":
            source_entity = "QA/QC"
        if doc_id not in kb.documents:
            kb.documents[doc_id] = {
                "document_id": doc_id, "product_id": PRODUCT_ID, "product": PRODUCT_NAME, "bucket": bucket,
                "source_folder": "structured_data", "subfolder": table, "source_entity": default_src or "Data Management",
                "department_raw": "Data_Management", "document_type": f"Structured {humanize(table).title()}",
                "title": f"Structured {humanize(table).title()} table", "topic": table, "revision": "1.0",
                "date": "2026-07-05", "status": "active",
                "relative_path": f"structured_data/{table}/{table}.csv", "file_type": "csv",
            }
        doc = dict(kb.documents[doc_id], source_entity=source_entity)
        attr = humanize(row["attribute_or_type"])
        value, unit = row["value"], row["unit_or_status"]
        if table == "test_results":          # "Functional_Validation | PASS | 487 units | Processor"
            attr = f"{ref} {attr.lower()} result"
            value, unit = f"{row['value']} ({row['unit_or_status']} passed)", ""
            doc["topic"] = ref.lower()
        f = _make_fact(doc, {"parameter": attr, "value": value, "unit": unit}, "csv", len(kb.facts))
        kb.facts.append(f)

    # 5. revision-history statements (temporal / outdated evidence)
    for doc_id, text in texts.items():
        revs = re.findall(r"(?m)^Revision (\d+\.\d+):\s*(.+)$", text)
        current = re.search(r"Current active revision:\s*(\d+\.\d+)", text)
        if not revs:
            continue
        doc = kb.documents[doc_id]
        control = re.sub(r"^Revision History\s*[—-]\s*", "", doc["title"])
        for i, (rev, statement) in enumerate(revs):
            f = _make_fact(doc, {"parameter": f"{control} requirement", "value": statement.rstrip("."), "unit": ""},
                           "revision", i, "")
            f.update(kind="revision", revision=rev, is_current=bool(current and current.group(1) == rev),
                     scope=control)
            f["sentence"] = (f"{control}, revision {rev}{' (current)' if f['is_current'] else ' (superseded)'}: "
                             f"{statement}")
            kb.facts.append(f)

    # 6. passages: one per fact sentence + prose sections
    for f in kb.facts:
        doc = kb.documents[f["document_id"]]
        kb.passages.append(_passage(doc, f"{f['fact_id']}", f["sentence"], "fact", f.get("scope", ""),
                                    fact_id=f["fact_id"], revision=f["revision"], is_current=f["is_current"]))
    for doc_id, text in texts.items():
        doc = kb.documents[doc_id]
        if re.search(r"Revision \d+\.\d+:", text):
            continue  # covered by revision facts
        for j, p in enumerate(_prose_passages(doc, text)):
            kb.passages.append(_passage(doc, f"{doc_id}::prose::{j:02d}", p["text"], "prose", p["heading"]))
    return kb


_KNOWN_SOURCES = {"R&D", "QA/QC", "Testing", "Design Engineering", "Industrial Engineering", "Manufacturing",
                  "Packaging", "Procurement", "Compliance", "Logistics", "Component Suppliers"}


def context_prefix(doc: dict) -> str:
    return " | ".join(x for x in (doc["document_type"], doc["source_entity"], humanize(doc["topic"])) if x)


def _passage(doc: dict, pid: str, text: str, kind: str, heading: str, **extra) -> dict:
    return {
        "passage_id": pid,
        "kind": kind,
        "document_id": doc["document_id"],
        "bucket": doc["bucket"],
        "source_entity": doc["source_entity"],
        "document_type": doc["document_type"],
        "topic": doc["topic"],
        "heading": heading,
        "text": text,
        "search_text": f"{context_prefix(doc)} | {heading}\n{text}",
        "revision": extra.get("revision", doc["revision"]),
        "is_current": extra.get("is_current", True),
        "status": "active",
        "fact_id": extra.get("fact_id"),
    }
