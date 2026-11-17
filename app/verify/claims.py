"""Split an LLM response into atomic, independently verifiable claims.

Rule-based and deterministic, so evaluation is reproducible and no API key is needed:

1. sentence split (decimal points, "f/1.6", "e.g." and bullet lines handled);
2. drop non-factual sentences (greetings, offers of help, questions, disclaimers);
3. split a sentence at value boundaries: each number (with its unit) becomes its own claim,
   carrying the sentence's lead-in ("According to QA/QC, the battery report lists ...");
4. split coordinated clauses without numbers when both sides name a KB attribute
   ("uses an OLED display and an aluminum alloy body").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from app.kb.sources import asserted_document_ids, asserted_sources

NON_FACTUAL = re.compile(
    r"^(sure|certainly|of course|great question|here (is|are)|i hope|let me know|feel free|"
    r"in summary|to summari[sz]e|overall,? (the|this) (iphone|device|phone) (is|offers) (a )?(great|solid)|"
    r"note that (these|this|all)|please note|disclaimer|as an ai|i (can|cannot|can't|don't|do not))\b",
    re.I,
)

# number + optional unit word(s); ranges and dimensions ("2622 x 1206", "0 to 45") stay together
VALUE_RE = re.compile(
    r"(?<![\w.])(?:f/)?[-+±]?\d[\d,]*(?:\.\d+)?(?:\s*(?:x|×|by)\s*\d[\d,]*)?(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?"
    r"(?:\s*-?\s*(?:%|percent|mah|v\b|volts?|w\b|watts?|mp\b|megapixels?|-?inch(?:es)?|hz|nits|-?bit|gb|tb|"
    r"mt/s|nm\b|-?nanometers?|ghz|mhz|mm\b|g\b|grams?|kg|m\b|°c|degrees(?: celsius)?|-?cores?|units?|cases|"
    r"lots?|items?|records?|packages?|stations?|samples?|suppliers?|years?|days?|hours?|seconds?|cycles?|"
    r"builds?|gates?|changes?|findings?|failures?|defects?|variants?|colou?rs?|channels?|k\b|x\b))?",
    re.I,
)

OWN_VERB = re.compile(r"\b(?:is|are|was|were|has|have|had|came|comes|stands|reached|totall?ed|lasted|"
                      r"passed|failed|accepted|rejected|reviewed|tested|inspected|delivered|shipped)\b", re.I)
CLAUSE_VERBS = (r"is|are|was|were|has|have|supports?|includes?|uses?|comes?|runs?|weighs?|offers?|features?|"
                r"ships?|requires?|carries|packs?|keeps?|reviews?|delivers?|holds?|can|must|should|may|"
                r"reviewed|tested|inspected|accepted|rejected|delivered|shipped|recorded|reported|found|produced|"
                r"built|ran|passed|failed|executed|studied|logged|measured|approved")
_FINITE = r"(?:is|are|was|were|should|must|may|can|will|has|have|does|do|requires?|needs?)"
_CLAUSE_SPLIT = re.compile(
    rf",?\s+and\s+(?=(?:it\s+|also\s+)?(?:{CLAUSE_VERBS})\b)"            # "... and is backed by ..."
    rf"|,\s+and\s+(?=(?:a|an|the|its|their|this|these|each|every|any|no)\s+(?:[\w-]+\s+){{0,4}}{_FINITE}\b)",
    re.I)                                                                 # ", and a repeated exception should ..."
_FIRST_VERB = re.compile(rf"\b(?:{CLAUSE_VERBS}|[a-z]+ed)\b", re.I)


def split_clauses(sentence: str) -> list[str]:
    """'X comes in 4 colors and is backed by a warranty' -> two sentences with the same subject."""
    parts = _CLAUSE_SPLIT.split(sentence)
    if len(parts) == 1:
        return [sentence]
    m = _FIRST_VERB.search(parts[0])
    subject = parts[0][:m.start()].strip() if m else ""
    out = [parts[0].strip()]
    for p in parts[1:]:
        p = re.sub(r"^(?:it\s+|also\s+)", "", p.strip(), flags=re.I)
        own_subject = re.match(r"(?i)^(?:a|an|the|its|their|this|these|each|every|any|no)\s", p)
        out.append(f"{subject} {p}".strip() if subject and not own_subject else p[:1].upper() + p[1:])
    return out


SPLIT_SEPARATORS = ["; ", ", and ", ", while ", ", whereas ", ", but ", ", with ", ", plus ", " and ", " with ",
                    " plus ", ", ", " rated at ", " running at ", " clocked at ", " through ", " over ", " across "]
ARTICLES = ("a ", "an ", "the ")


@dataclass
class Claim:
    claim_id: str
    text: str
    sentence: str
    sentence_index: int
    asserted_sources: list[str] = field(default_factory=list)
    asserted_document_ids: list[str] = field(default_factory=list)
    has_value: bool = False

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def split_sentences(text: str) -> list[str]:
    text = text.replace("\r", "")
    lines = []
    for raw in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", raw).strip()
        if line:
            lines.append(line)
    sentences = []
    for line in lines:
        # split on . ! ? followed by space + capital/digit, but not after decimals or common abbreviations
        parts = re.split(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\betc)(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line)
        sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


def is_factual(sentence: str) -> bool:
    s = sentence.strip()
    if s.endswith("?") or NON_FACTUAL.search(s):
        return False
    words = re.findall(r"[A-Za-z0-9]+", s)
    return len(words) >= 3


def value_spans(sentence: str) -> list[tuple[int, int]]:
    spans = []
    for m in VALUE_RE.finditer(sentence):
        token = m.group(0).strip()
        # ignore the model number in "iPhone 17", years in dates, and step ordinals
        before = sentence[max(0, m.start() - 8): m.start()].lower()
        if before.rstrip().endswith(("iphone", "ip", "step", "revision", "rev", "wi-fi", "wifi", "bluetooth",
                                     "ip6", "lpddr", "a1", "usb", "-")) and not re.search(r"[a-z%]", token[2:], re.I):
            continue
        if re.fullmatch(r"(19|20)\d\d", token):
            continue
        spans.append((m.start(), m.end()))
    return spans


def _split_on_values(sentence: str) -> list[str]:
    spans = value_spans(sentence)
    if len(spans) <= 1:
        return [sentence]
    cuts = []
    for (s1, e1), (s2, _e2) in zip(spans, spans[1:]):
        region = sentence[e1:s2]
        for sep in SPLIT_SEPARATORS:
            pos = region.rfind(sep)
            if pos >= 0:
                cuts.append((e1 + pos, e1 + pos + len(sep)))
                break
    if not cuts:
        return [sentence]
    pieces, start = [], 0
    for c_start, c_end in cuts:
        pieces.append(sentence[start:c_start])
        start = c_end
    pieces.append(sentence[start:])
    first_value = spans[0][0]
    lead = sentence[:first_value]
    # lead-in = text before the first value; it is carried into later pieces that have no verb of
    # their own ("... with a 120 Hz refresh rate"), but not into "294 were accepted"
    out = [pieces[0].strip()]
    first = sentence[spans[0][0]:spans[0][1]]
    first_unit = re.sub(r"^[\d.,\s×x-]*", "", first).strip()
    if not first_unit:   # "1,000 batteries were inspected and 978 passed": the counted noun
        m_noun = re.match(r"\s+([a-z][a-z-]+s)\b", sentence[spans[0][1]:], re.I)
        first_unit = m_noun.group(1) if m_noun and not OWN_VERB.match(m_noun.group(1)) else ""
    for piece in pieces[1:]:
        piece = re.sub(r"^(?:giving|making|resulting in|for|of which|of whom|which|whereof)\s+", "",
                       piece.strip().rstrip("."), flags=re.I)
        # "1,000 units were inspected and 978 passed": the bare number shares the first value's unit
        if re.match(rf"^(?:{CLAUSE_VERBS}|[a-z]+ed)\b", piece, re.I):     # "... and accepted 116 of them"
            vm = _FIRST_VERB.search(sentence)
            if vm and sentence[:vm.start()].strip():
                out.append(f"{sentence[:vm.start()].strip()} {piece}")
                continue
        lead_value = VALUE_RE.match(piece)
        if first_unit and lead_value and re.fullmatch(r"[\d.,\s]+", lead_value.group(0)):
            piece = f"{lead_value.group(0).strip()} {first_unit} {piece[lead_value.end():].strip()}"
        low = piece.lower()
        if lead.strip() and not re.match(r"^(the|its|it|this)\b", low) and len(piece.split()) < 12 \
                and not OWN_VERB.search(piece):
            lp = lead.rstrip()
            if lp.lower().endswith(tuple(a.strip() for a in ARTICLES)) and low.startswith(ARTICLES):
                piece = re.sub(r"^(a|an|the)\s+", "", piece, flags=re.I)
            piece = f"{lp} {piece}"
        out.append(piece.strip())
    return [p.rstrip(" ,;") for p in out if p.strip()]


def _split_on_concepts(sentence: str, has_concept: Callable[[str], bool]) -> list[str]:
    for sep in ("; ", ", and ", " and ", ", "):
        if sep not in sentence:
            continue
        left, right = sentence.split(sep, 1)
        if re.match(r"(?i)^(when|if|because|although|while|as|once|after|before|unless|until)\b", left):
            continue    # "When a test fails, the failed run is recorded": a condition, not a claim
        if len(left.split()) >= 3 and len(right.split()) >= 2 and has_concept(left) and has_concept(right):
            lead = re.match(r"^(.*?\b(?:has|have|uses|use|features|includes|comes with|offers|is|are|supports|"
                            r"ships with|runs)\b)", left, re.I)
            right_full = f"{lead.group(1)} {right}" if lead and not re.match(r"(?i)^(the|it|its)\b", right) else right
            return [left.strip()] + _split_on_concepts(right_full.strip(), has_concept)
    return [sentence]


class KBVocabulary:
    """What the knowledge base can talk about, used to cut claims at concept boundaries.

    concepts  attribute names (+ aliases and synonyms) of the KB facts
    values    categorical fact values ("OLED", "lithium-ion", "LPDDR5X", "Wi-Fi 7") that an LLM
              fuses into one noun phrase with a number ("a 6.3-inch OLED panel")
    """

    def __init__(self, facts: list[dict]):
        from app.kb.text_utils import tokens
        from app.verify.concepts import attribute_names, phrase_coverage

        self._tokens, self._coverage = tokens, phrase_coverage
        names, values = set(), set()
        for f in facts:
            if f["kind"] != "spec":
                continue
            names.update(n.lower() for n in attribute_names(f))
            v = f["value"].strip().lower()
            if (not f["value_is_number"] and re.search(r"[a-z]", v) and len(v) >= 2 and len(v.split()) <= 3
                    and v not in {"yes", "no", "supported", "true", "false"}):
                values.add(v)
        self.concepts = sorted(n for n in names if len(n) > 3)
        self.values = sorted(values, key=len, reverse=True)

    def has_concept(self, text: str) -> bool:
        toks = set(self._tokens(text))
        return any(self._coverage(n, toks) == 1.0 for n in self.concepts)


def _split_descriptors(piece: str, values: list[str]) -> list[str]:
    """'a 6.3-inch OLED panel' -> 'a 6.3-inch panel' + 'a OLED panel' (number and category judged apart)."""
    spans = value_spans(piece)
    if len(spans) != 1:
        return [piece]
    s, e = spans[0]
    low = piece.lower()
    for v in values:
        m = re.match(r"(\s+(?:of\s+)?)(" + re.escape(v) + r")(?![a-z0-9])", low[e:])
        if not m:
            continue
        ts, te = e + m.start(2), e + m.end(2)
        number_claim = piece[:ts] + piece[te:]       # drop the category
        category_claim = piece[:s] + piece[ts:]       # drop the number (and a following "of")
        return [re.sub(r"\s+", " ", x).strip() for x in (number_claim, category_claim)]
    return [piece]


def extract_claims(response: str, has_concept: Optional[Callable[[str], bool]] = None,
                   vocab: Optional[KBVocabulary] = None) -> list[Claim]:
    if vocab is not None and has_concept is None:
        has_concept = vocab.has_concept
    claims: list[Claim] = []
    for si, sentence in enumerate(split_sentences(response)):
        if not is_factual(sentence):
            continue
        sources = asserted_sources(sentence)
        doc_ids = asserted_document_ids(sentence)
        parts = []
        for clause in split_clauses(sentence):
            for piece in _split_on_values(clause):
                sub = [piece]
                if has_concept is not None:
                    sub = _split_on_concepts(piece, has_concept)
                if vocab is not None:
                    sub = [x for y in sub for x in _split_descriptors(y, vocab.values)]
                parts.extend(sub)
        for part in parts:
            part = part.strip().rstrip(".") + "."
            if not is_factual(part):
                continue
            claims.append(Claim(
                claim_id=f"c{len(claims) + 1}",
                text=part,
                sentence=sentence,
                sentence_index=si,
                asserted_sources=sources,
                asserted_document_ids=doc_ids,
                has_value=bool(value_spans(part)),
            ))
    return claims
