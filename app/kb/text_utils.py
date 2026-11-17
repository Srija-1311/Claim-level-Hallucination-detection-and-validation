"""Tokenisation, number parsing and unit normalisation shared by the KB loader and the verifier."""

from __future__ import annotations

import re
from typing import Optional

STOPWORDS = {
    "a", "an", "the", "of", "for", "to", "in", "on", "at", "by", "with", "and", "or", "is", "are",
    "was", "were", "be", "been", "has", "have", "had", "its", "it", "this", "that", "these", "those",
    "as", "from", "per", "which", "what", "who", "does", "do", "did", "than", "into", "about", "s",
    "iphone", "17", "ip17", "device", "phone", "product", "according", "states", "stated", "reports",
    "reported", "says", "said", "lists", "listed", "shows", "gives", "given", "value", "recorded",
    "record", "records", "document", "documents", "report", "uses", "use", "using", "features",
    "feature", "comes", "come", "offers", "offer", "provides", "provide", "there", "their", "they",
    "will", "would", "can", "could", "should", "must", "set", "at", "rated", "specified", "specifies",
}

# Light stemming: enough to match "inspected"/"inspection", "cores"/"core", "rates"/"rate".
_SUFFIXES = ("ations", "ation", "ions", "ion", "ings", "ing", "ers", "er", "ed", "es", "s")

WORD_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def stem(token: str) -> str:
    if token.isdigit() or len(token) <= 3:
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    out = []
    for tok in WORD_RE.findall((text or "").lower().replace("‑", "-")):
        for part in re.split(r"[-/]", tok) if not re.match(r"^[\d.]+$", tok) else [tok]:
            if not part or (drop_stop and part in STOPWORDS):
                continue
            out.append(stem(part))
    return out


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if not re.match(r"^[\d.]+$", t)}


# words that say little about *what* a sentence is about; excluded when measuring key-term overlap
_GENERIC_WORDS = ("support supports supported include includes included offer offers offered feature features "
                  "provide provides provided allow allows allowed need needs needed may must should only all any "
                  "each every not no also more most less than when then before after until unless whether "
                  "make makes made get gets keep keeps kept take takes")
GENERIC_TERMS = {stem(w) for w in _GENERIC_WORDS.split()}


def key_terms(text: str) -> set[str]:
    return content_tokens(text) - GENERIC_TERMS


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

# canonical unit -> spellings
UNIT_ALIASES = {
    "mah": ["mah", "milliampere-hours", "milliamp hours", "milliampere hours"],
    "v": ["v", "volt", "volts"],
    "w": ["w", "watt", "watts"],
    "mp": ["mp", "megapixel", "megapixels"],
    "inch": ["inch", "inches", "in", '"', "-inch"],
    "hz": ["hz", "hertz"],
    "nits": ["nits", "nit", "cd/m2", "cd/m²"],
    "bit": ["bit", "bits", "-bit"],
    "gb": ["gb", "gigabyte", "gigabytes"],
    "mt/s": ["mt/s", "mts", "megatransfers per second"],
    "nm": ["nm", "nanometer", "nanometers", "nanometre", "nanometres", "-nanometer"],
    "ghz": ["ghz", "gigahertz"],
    "mm": ["mm", "millimeter", "millimeters", "millimetre", "millimetres"],
    "g": ["g", "gram", "grams"],
    "m": ["m", "meter", "meters", "metre", "metres"],
    "%": ["%", "percent", "per cent", "pct"],
    "°c": ["°c", "c", "degrees celsius", "degree celsius", "celsius", "deg c"],
    "cores": ["cores", "core", "-core"],
    "units": ["units", "unit", "devices", "phones"],
    "cases": ["cases", "case", "test cases"],
    "lots": ["lots", "lot"],
    "items": ["items", "item"],
    "records": ["records", "record"],
    "packages": ["packages", "package"],
    "stations": ["stations", "station", "workstations", "workstation"],
    "samples": ["samples", "sample"],
    "suppliers": ["suppliers", "supplier"],
    "years": ["years", "year", "yrs"],
    "days": ["days", "day"],
    "hours": ["hours", "hour", "hrs", "h"],
    "seconds": ["seconds", "second", "secs", "sec", "s"],
    "cycles": ["cycles", "cycle"],
    "builds": ["builds", "build"],
    "gates": ["gates", "gate"],
    "changes": ["changes", "change"],
    "findings": ["findings", "finding"],
    "failures": ["failures", "failure"],
    "defects": ["defects", "defect"],
    "variants": ["variants", "variant", "colors", "colours", "color options", "colour options"],
    "channels": ["channels", "channel"],
    "units/day": ["units/day", "units per day", "per day", "a day", "daily"],
    "units/hour": ["units/hour", "units per hour", "per hour", "an hour"],
    "n·m": ["n·m", "nm torque", "newton-metres", "newton meters", "n-m", "n m"],
    "pixels": ["pixels", "pixel", "px"],
}
_UNIT_LOOKUP = {alias: canon for canon, aliases in UNIT_ALIASES.items() for alias in aliases}

# Units that only count things; a mismatch between them is not a contradiction signal.
COUNT_UNITS = {"units", "cases", "lots", "items", "records", "packages", "stations", "samples",
               "suppliers", "builds", "gates", "changes", "findings", "failures", "defects"}

# multiplicative conversions to the canonical unit of the same dimension
CONVERSIONS = {
    ("mhz", "ghz"): 0.001, ("ghz", "mhz"): 1000.0,
    ("cm", "mm"): 10.0, ("mm", "cm"): 0.1,
    ("kg", "g"): 1000.0, ("g", "kg"): 0.001,
    ("tb", "gb"): 1024.0, ("gb", "tb"): 1 / 1024.0,
    ("minutes", "seconds"): 60.0, ("hours", "minutes"): 60.0,
    ("months", "years"): 1 / 12.0, ("years", "months"): 12.0,
    ("cm", "m"): 0.01, ("m", "cm"): 100.0,
}


def canonical_unit(unit: Optional[str]) -> str:
    if not unit:
        return ""
    u = unit.strip().lower().replace("&", "").rstrip(".;")
    if u in {"-", "—", "", "synthetic label", "type", "status", "standard", "interface", "version",
             "rating", "material", "mode", "category", "plan", "resolution", "package", "stage",
             "cadence", "cycle", "boolean", "pass/fail", "year"}:
        return ""
    return _UNIT_LOOKUP.get(u, u)


# ---------------------------------------------------------------------------
# Numbers and values
# ---------------------------------------------------------------------------

NUM_RE = re.compile(r"(?<![\w.])[-+±]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+±]?\d+(?:\.\d+)?")

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "sixteen": 16, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100, "single": 1, "dual": 2, "triple": 3,
    "quad": 4, "no": 0, "none": 0,
}


def parse_number(text: str) -> Optional[float]:
    """First number in ``text`` (handles 1,200 / 6-core / ±0.08 / f/1.6)."""
    if text is None:
        return None
    m = NUM_RE.search(str(text).replace("±", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "").replace("+", ""))
    except ValueError:
        return None


def normalize_value_text(value: str) -> str:
    v = (value or "").lower().strip()
    v = v.replace("×", "x").replace("‑", "-").replace("–", "-")
    v = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "x", v)   # "2622 x 1206" -> "2622x1206", but not "lpddr5x ram"
    v = re.sub(r"[^a-z0-9.%/x+\- ]", " ", v)
    return re.sub(r"\s+", " ", v).strip()


def decimals_in(text: str) -> int:
    m = NUM_RE.search(str(text).replace(",", ""))
    if not m or "." not in m.group(0):
        return 0
    return len(m.group(0).split(".")[1])


def numbers_match(claim: float, kb: float, claim_decimals: int) -> bool:
    """True when the KB value rounds to the claimed value at the claim's own precision.

    96.7 matches 96.67 and 98 matches 97.8 (a rounded restatement), but 97 does not
    match 97.8 and 3500 does not match 3600.  Integers above 100 must match exactly
    unless the claim itself is a round figure (e.g. "about 1,000" vs 1000).
    """
    if abs(claim - kb) < 1e-9:
        return True
    if claim_decimals == 0 and abs(kb) >= 100:
        return False
    return abs(claim - kb) <= 0.5 * 10 ** (-claim_decimals) + 1e-9


def convert(value: float, from_unit: str, to_unit: str) -> Optional[float]:
    if from_unit == to_unit:
        return value
    factor = CONVERSIONS.get((from_unit, to_unit))
    return value * factor if factor is not None else None
