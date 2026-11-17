import re
from pathlib import Path
from typing import Optional

STOP_HEADERS = ("dataset note", "synthetic data")
SECTION_RE = re.compile(r"(?m)^(\d+)\.\s+([A-Z][^\n]{2,80})\s*$")
HEADER_FIELDS = [
    "Document ID",
    "Product",
    "Domain",
    "Department",
    "Document Type",
    "Category",
    "Revision",
    "Status",
]


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_header_metadata(text: str, path: Path, bucket: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for field in HEADER_FIELDS:
        match = re.search(rf"(?im)^{re.escape(field)}:\s*(.+?)\s*$", text)
        if match:
            metadata[field.lower().replace(" ", "_")] = match.group(1).strip()

    # PDF-style lowercase keys
    for field in (
        "document_id",
        "product",
        "domain",
        "organization",
        "department",
        "document_type",
        "revision",
        "date",
        "topic",
        "file_path",
        "status",
    ):
        if field in metadata:
            continue
        match = re.search(rf"(?im)^{re.escape(field)}:\s*(.+?)\s*$", text)
        if match:
            metadata[field] = match.group(1).strip()

    metadata.setdefault("file_name", path.name)
    metadata.setdefault("relative_path", "/".join(path.parts[-3:]))  # never store absolute local paths
    metadata.setdefault("bucket", bucket)
    metadata.setdefault("source_type", "unstructured" if bucket == "unstructured" else bucket)
    if "document_id" not in metadata:
        metadata["document_id"] = path.stem
    return metadata


def parse_parameter_table(text: str) -> list[dict[str, str]]:
    """Parse every Parameter/Value/Unit table in a document.

    Documents can hold several tables (e.g. "Validation Summary" followed by
    "Failure Categories").  Each row carries the title of its table in
    ``section`` (empty when the line before the table is metadata).
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    def is_header(i: int) -> bool:
        return (
            i + 2 < len(lines)
            and lines[i].lower() == "parameter"
            and lines[i + 1].lower() == "value"
            and lines[i + 2].lower() == "unit"
        )

    rows: list[dict[str, str]] = []
    index = 0
    while index < len(lines):
        if not is_header(index):
            index += 1
            continue
        section = lines[index - 1] if index > 0 else ""
        if ":" in section or section.lower() in {"parameter", "value", "unit"}:
            section = ""
        index += 3
        while index + 2 < len(lines):
            parameter = lines[index]
            if parameter.lower().startswith(STOP_HEADERS):
                return rows
            if is_header(index + 1):  # parameter is the next table's title
                break
            value, unit = lines[index + 1], lines[index + 2]
            if value.lower().startswith(STOP_HEADERS) or unit.lower().startswith(STOP_HEADERS):
                return rows
            if len(value.split()) > 12 or len(unit.split()) > 12:  # prose after the table, not a row
                break
            rows.append({"parameter": parameter, "value": value, "unit": unit, "section": section})
            index += 3
    return rows


def header_chunk_text(metadata: dict[str, str], title_hint: Optional[str] = None) -> str:
    parts = [
        title_hint or "",
        f"Document {metadata.get('document_id')}",
        f"product {metadata.get('product')}",
        f"bucket {metadata.get('bucket')}",
        f"department {metadata.get('department')}",
        f"topic {metadata.get('topic')}",
        f"type {metadata.get('document_type')}",
    ]
    return " | ".join(part for part in parts if part and "None" not in part)


def spec_row_chunks(metadata: dict[str, str], rows: list[dict[str, str]]) -> list[dict[str, str]]:
    chunks = []
    document_id = metadata.get("document_id", "")
    product = metadata.get("product", "the product")
    for row in rows:
        unit = row["unit"]
        unit_text = ""
        if unit and unit not in {"-", "synthetic label"}:
            if unit.lower() not in row["value"].lower():
                unit_text = f" {unit}"
        section = row.get("section") or ""
        label = f"{section} - {row['parameter']}" if section else row["parameter"]
        content = (
            f"{product} {label} is {row['value']}{unit_text} "
            f"[{document_id}]."
        )
        chunks.append({
            "content": content,
            "chunk_kind": "spec_row",
            "parameter": row["parameter"],
        })
    return chunks



def section_chunks(
    text: str,
    max_words: int = 350,
    overlap: int = 40,
) -> list[dict[str, str]]:
    matches = list(SECTION_RE.finditer(text))

    # Also recognize document-specific headings that may not match SECTION_RE.
    extra_heading_re = re.compile(
        r"(?im)^[ \t]*"
        r"(DOCUMENT-SPECIFIC EVIDENCE MODEL|"
        r"SYNTHETIC SCENARIO|"
        r"DISTINCTIVE EVIDENCE FIELDS)"
        r"[ \t]*$"
    )

    # Merge the existing section matches with the extra headings.
    existing_spans = {
        (match.start(), match.end(), match.group(2).strip())
        for match in matches
    }

    for match in extra_heading_re.finditer(text):
        existing_spans.add(
            (match.start(), match.end(), match.group(1).strip())
        )

    headings = sorted(existing_spans, key=lambda item: item[0])

    if not headings:
        return word_window_chunks(
            text,
            max_words=max_words,
            overlap=overlap,
        )

    spans: list[tuple[str, str]] = []

    for index, (heading_start, heading_end, title) in enumerate(headings):
        end = (
            headings[index + 1][0]
            if index + 1 < len(headings)
            else len(text)
        )
        body = text[heading_end:end].strip()
        spans.append((title, body))

    chunks: list[dict[str, str]] = []

    for title, body in spans:
        words = body.split()

        # Avoid empty chunks for headings without a body.
        if not words:
            continue

        if len(words) <= max_words:
            chunks.append({
                "content": f"{title}. {body}".strip(),
                "chunk_kind": "section",
                "parameter": title,
            })
            continue

        start = 0

        while start < len(words):
            end = min(start + max_words, len(words))
            window = " ".join(words[start:end])

            chunks.append({
                "content": f"{title}. {window}".strip(),
                "chunk_kind": "section",
                "parameter": title,
            })

            if end == len(words):
                break

            start = max(end - overlap, start + 1)

    return chunks



def word_window_chunks(text: str, max_words: int = 300, overlap: int = 50) -> list[dict[str, str]]:
    words = text.split()
    if not words:
        return []
    chunks: list[dict[str, str]] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append({
            "content": " ".join(words[start:end]),
            "chunk_kind": "word_window",
            "parameter": None,
        })
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(
    text: str,
    metadata: dict[str, str],
    strategy: str = "table_section",
    word_size: int = 300,
    overlap: int = 50,
) -> list[dict[str, str]]:
    cleaned = clean_text(text)
    chunks: list[dict[str, str]] = []
    header = header_chunk_text(metadata)
    if header:
        chunks.append({"content": header, "chunk_kind": "header", "parameter": None})

    rows = parse_parameter_table(cleaned)

    
    if strategy in {"table_section", "table_row"} and rows:
        # Preserve individual parameter/value/unit facts.
        chunks.extend(spec_row_chunks(metadata, rows))

        # table_row intentionally returns only table-row chunks.
        if strategy == "table_row":
            return chunks

        # table_section preserves both table facts and prose sections.
        chunks.extend(
            section_chunks(
                cleaned,
                max_words=word_size,
                overlap=overlap,
            )
        )

    elif strategy in {"table_section", "section"}:
        chunks.extend(
            section_chunks(
                cleaned,
                max_words=word_size,
                overlap=overlap,
            )
        )

    return chunks
