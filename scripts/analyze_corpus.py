
import sys
import csv
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from collections import Counter
from app.services.dataset import resolve_dataset_root
from app.services.ingestion_service import iter_source_files, extract_text
from app.services.chunking import chunk_document, parse_header_metadata

root = resolve_dataset_root()
rows = []
kind_counts = Counter()
errors = []

for path, bucket in iter_source_files(root):
    try:
        text = extract_text(path)
        if not text.strip():
            continue

        metadata = parse_header_metadata(text, path, bucket)
        chunks = chunk_document(
            text,
            metadata,
            strategy="table_section",
        )

        kinds = Counter(
            chunk.get("chunk_kind", "unknown")
            for chunk in chunks
        )

        rows.append({
            "file": path.relative_to(root).as_posix(),
            "bucket": bucket,
            "document_id": metadata["document_id"],
            "chunks": len(chunks),
            "chunk_kinds": ", ".join(
                f"{kind}={count}"
                for kind, count in sorted(kinds.items())
            ),
        })

        kind_counts.update(kinds)

    except Exception as exc:
        errors.append((str(path), str(exc)))

print("\nSOURCE FILE -> BUCKET -> CHUNK COUNT")
print("=" * 120)
print(f"{'SOURCE FILE':65} {'BUCKET':23} {'DOCUMENT ID':22} {'CHUNKS':>7}")
print("-" * 120)

for row in rows:
    print(
        f"{row['file'][:65]:65} "
        f"{row['bucket'][:23]:23} "
        f"{row['document_id'][:22]:22} "
        f"{row['chunks']:>7}"
    )

bucket_files = Counter(row["bucket"] for row in rows)
bucket_chunks = Counter()

for row in rows:
    bucket_chunks[row["bucket"]] += row["chunks"]

output_path = (
    PROJECT_ROOT / "experiments" / "retrieval" / "results"
    / "corpus_audit.csv"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "file",
            "bucket",
            "document_id",
            "chunks",
            "chunk_kinds",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nCorpus audit saved to: {output_path}")

print("\nBUCKET SUMMARY")
print("=" * 65)
print(f"{'BUCKET':30} {'FILES':>10} {'CHUNKS':>10}")
print("-" * 65)

for bucket in (
    "product_specs",
    "internal_departments",
    "external_bodies",
    "unstructured",
):
    print(
        f"{bucket:30} "
        f"{bucket_files[bucket]:>10} "
        f"{bucket_chunks[bucket]:>10}"
    )

print("-" * 65)
print(f"{'TOTAL':30} {len(rows):>10} {sum(bucket_chunks.values()):>10}")

print("\nCHUNK-KIND SUMMARY")
print("=" * 50)
for kind, count in sorted(kind_counts.items()):
    print(f"{kind:25} {count:>10}")

print(f"\nEmpty/unreadable files skipped: {len(errors)}")
for path, error in errors:
    print(f"ERROR: {path} -> {error}")
