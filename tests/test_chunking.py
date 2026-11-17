"""Regression tests for parse_parameter_table (multi-table PDFs were being garbled)."""
from app.services.chunking import parse_parameter_table, spec_row_chunks

TWO_TABLES = """
document_id: PSP-IP17-PRC-002
topic: processor_validation
Validation Summary
Parameter
Value
Unit
Units tested
500
units
Functional pass rate
97.4
%
Failure Categories
Parameter
Value
Unit
Boot sequence failure
4
units
Thermal threshold failure
3
units
Dataset Note
These measurements are synthetic examples.
"""

PROSE_AFTER_TABLE = """
Test Sequence
Parameter
Value
Unit
Step 1
Power on
pass/fail
Acceptance Criteria
A display unit is marked PASS only when all mandatory display tests meet the defined synthetic acceptance
thresholds. Any mandatory failure results in an overall FAIL.
"""


def test_second_table_is_parsed_not_garbled():
    rows = parse_parameter_table(TWO_TABLES)
    assert [(r["parameter"], r["value"], r["unit"]) for r in rows] == [
        ("Units tested", "500", "units"),
        ("Functional pass rate", "97.4", "%"),
        ("Boot sequence failure", "4", "units"),
        ("Thermal threshold failure", "3", "units"),
    ]
    assert [r["section"] for r in rows] == ["Validation Summary"] * 2 + ["Failure Categories"] * 2


def test_prose_after_table_is_not_a_row():
    rows = parse_parameter_table(PROSE_AFTER_TABLE)
    assert [r["parameter"] for r in rows] == ["Step 1"]


def test_spec_row_chunk_text_carries_table_title():
    rows = parse_parameter_table(TWO_TABLES)
    texts = [c["content"] for c in spec_row_chunks({"document_id": "X", "product": "iPhone 17"}, rows)]
    assert "iPhone 17 Failure Categories - Boot sequence failure is 4 units [X]." in texts
