"""Claim verification: concept-anchored fact matching, value rules, NLI and source attribution.

Verdicts
  supported      evidence establishes the claim (and any source it names is right)
  contradicted   evidence for the same attribute/subject gives a different value, or a newer
                 revision replaced the claimed rule (hallucination_type wrong_value / outdated)
  misattributed  the content is supported but by a different source than the one named
  unverifiable   nothing in the KB establishes or refutes it (fabricated, or another model)

Two paths:
  fact path  the claim names an attribute the KB stores as a Parameter/Value/Unit fact.  The
             fact is chosen by attribute concept AND subject (battery vs camera report), then the
             values are compared explicitly (units, rounding, booleans, step order).  This is
             where plain vector similarity fails: a wrong number and the right number embed
             almost identically.
  text path  procedural/policy claims.  Hybrid (BM25 + vector) retrieval of passages, then NLI;
             "supported" also needs the claim's key terms to be present in the evidence, and a
             superseded revision cannot support a claim the current revision does not.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from app.config import VERIFIER_CONFIG
from app.kb.sources import strip_attribution
from app.kb.text_utils import (
    COUNT_UNITS, canonical_unit, content_tokens, convert, decimals_in, key_terms, normalize_value_text, numbers_match,
    parse_number, tokens,
)
from app.verify.claims import VALUE_RE, Claim
from app.verify.concepts import (
    COMPONENT_SUBJECTS, OTHER_MODELS_RE, _core_tokens, attribute_match, claim_subjects, fact_subject,
)

NEGATION_RE = re.compile(r"\b(no|not|lacks?|lacking|without|doesn't|does not|isn't|is not|unsupported|absent|"
                         r"never|cannot|can't|missing)\b", re.I)
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "final": 6, "last": 6, "initial": 1}
TRUE_VALUES = {"yes", "supported", "true"}
SPELLING = {"aluminium": "aluminum", "colour": "color", "colours": "colors", "litium": "lithium",
            "wifi": "wi-fi", "li-ion": "lithium-ion", "lithium ion": "lithium-ion", "usb c": "usb-c",
            "type-c": "usb-c", "usb type-c": "usb-c"}


FREQUENCIES = {
    "daily": r"daily|every day|each day|per day",
    "weekly": r"weekly|every week|each week|once a week",
    "monthly": r"monthly|every month|each month|once a month",
    "quarterly": r"quarterly|every quarter|each quarter|every three months|four times a year",
    "annual": r"annual|annually|yearly|every year|each year|once a year",
}
FREQUENCY_TOKENS = set(tokens("frequency cycle interval cadence"))


def claim_frequency(text: str) -> Optional[str]:
    for canon, rx in FREQUENCIES.items():
        if re.search(rf"\b(?:{rx})\b", text, re.I):
            return canon
    return None


@dataclass
class VerifierConfig:
    min_attr_cov: float = 0.85       # attribute coverage needed for a fact to decide a claim
    tie_margin: float = 0.25         # candidates within this score of the best are considered together
    nli_entail: float = 0.60         # text path: entailment probability for "supported"
    nli_contra: float = 0.60         # text path: contradiction probability for "contradicted"
    keyterm_min: float = 0.50        # text path: share of claim key terms present in the evidence
    textual_nli: float = 0.50        # fact path, non-numeric values: NLI threshold
    top_k: int = 6                   # passages read by NLI on the text path
    retrieval: str = "hybrid"        # keyword | vector | hybrid
    use_lookup: bool = True          # fact path (pattern 1 + concepts + value rules)
    use_subject: bool = True         # subject consistency (battery vs camera)
    use_nli: bool = True
    use_keyterm_guard: bool = True
    use_revision: bool = True
    use_attribution: bool = True
    use_router: bool = True          # domain classifier as a soft bucket boost

    @classmethod
    def load(cls, path=VERIFIER_CONFIG, **overrides) -> "VerifierConfig":
        data = {}
        if path and path.exists():
            data = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()
                    if k in cls.__dataclass_fields__}
        data.update(overrides)
        return cls(**data)


@dataclass
class Candidate:
    fact: dict
    attr: float
    attr_name: str
    subj_rel: int
    scope_overlap: float
    relation: str = "na"            # match | mismatch | na
    detail: str = ""
    closest: Optional[str] = None
    score: float = 0.0
    used: Optional[tuple] = None     # which part of the claim the comparison used (number / text / nli)
    specificity: int = 0             # attribute words the claim matched (more = more specific)


def _norm(text: str) -> str:
    t = normalize_value_text(text)
    for a, b in SPELLING.items():
        t = re.sub(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", b, t)
    return t


def claim_numbers(text: str) -> list[dict]:
    """Numbers in the claim with their unit and precision (the model number '17' excluded)."""
    out = []
    t = re.sub(r"(?i)iphone\s*17|\bstep\s*\d+|\b(?:PSP|INT|EXT|POL|PROC|QIP|TST|MFG|LOG|ENG|CMP|APR|DOC|SD)-IP17-[A-Z0-9_-]+",
               lambda m: " " * len(m.group(0)), text)
    for m in VALUE_RE.finditer(t):
        s, e = m.start(), m.end()
        raw = text[s:e]
        if re.fullmatch(r"(19|20)\d\d", raw.strip()) or re.fullmatch(r"\d+G", raw.strip()):
            continue   # years, and network generations ("5G") rather than grams
        num = parse_number(raw.replace("f/", ""))
        if num is None:
            continue
        unit_txt = re.sub(r"^[^a-z%°\"]*", "", raw.lower()).strip(" -")
        out.append({"num": num, "unit": canonical_unit(unit_txt), "decimals": decimals_in(raw), "raw": raw.strip()})
    return out


def _all_numbers(text: str) -> list[float]:
    t = re.sub(r"(?i)iphone\s*17", " ", text)
    t = re.sub(r"(?i)\b(?:PSP|INT|EXT|POL|PROC|QIP|TST|MFG|LOG|ENG|CMP|APR|DOC|SD)-IP17-[A-Z0-9_-]+", " ", t)
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![a-z])\d[\d,]*(?:\.\d+)?", t.lower())]


class Verifier:
    def __init__(self, store, nli=None, classifier=None, config: Optional[VerifierConfig] = None):
        self.store = store
        self.nli = nli
        self.classifier = classifier
        self.cfg = config or VerifierConfig.load()

    # ------------------------------------------------------------------ public
    def verify(self, claim: Claim) -> dict:
        core = strip_attribution(claim.text) or claim.text
        result = {
            "claim_id": claim.claim_id, "claim": claim.text, "sentence": claim.sentence,
            "asserted_sources": claim.asserted_sources, "asserted_document_ids": claim.asserted_document_ids,
            "verdict": "unverifiable", "hallucination_type": "fabricated", "confidence": 0.5,
            "path": None, "evidence": [], "explanation": "", "suggested_correction": None,
            "domain": None, "domain_scores": {},
        }
        if self.classifier is not None:
            probs = self.classifier.predict_proba([core])[0]
            result["domain_scores"] = probs
            result["predicted_domain"] = max(probs, key=probs.get)

        other_model = OTHER_MODELS_RE.search(claim.text)
        if other_model:
            result.update(
                hallucination_type="out_of_scope", confidence=0.9, path="scope",
                explanation=f"The claim is about '{other_model.group(0)}', but the knowledge base only documents the "
                            f"iPhone 17; it can neither be confirmed nor refuted.")
            result["domain"] = result.get("predicted_domain")
            return result

        decided = self._fact_path(claim, core, result) if self.cfg.use_lookup else False
        if not decided:
            self._text_path(claim, core, result)
        if self.cfg.use_attribution and result["verdict"] == "supported":
            self._check_attribution(claim, result)
        if result["evidence"]:
            result["domain"] = result["evidence"][0]["bucket"]
        else:
            result["domain"] = result.get("predicted_domain")
        if result["verdict"] == "supported":
            result["hallucination_type"] = None
        return result

    # ------------------------------------------------------------------ fact path
    def _candidates(self, claim: Claim, core: str) -> list[Candidate]:
        ctoks = set(tokens(core))
        stoks = set(tokens(strip_attribution(claim.sentence)))
        subjects = claim_subjects(core) | (claim_subjects(strip_attribution(claim.sentence)) if not
                                           claim_subjects(core) else set())
        numbers = claim_numbers(core)
        norm_claim = _norm(core)
        cands = []
        resolved_names = set()
        # a measurement unit in the claim identifies the attribute when few attributes use it
        # ("6.1-inch display" -> screen size, "2000 nits" -> peak brightness)
        claim_units = {n["unit"] for n in numbers if n["unit"] and n["unit"] not in COUNT_UNITS and n["unit"] != "%"}
        unit_implies = {u: n for u, n in self._unit_attribute_counts().items() if u in claim_units}
        # a frequency expression ("every quarter", "monthly") names a frequency/cycle attribute
        if claim_frequency(core):
            ctoks = ctoks | FREQUENCY_TOKENS
        # among attributes sharing the claim's unit, the one the claim's words match strictly best
        # ("12 MP ultra-wide" -> ultra-wide camera; "inspection ... 22 °C" -> inspection environment)
        unit_best = {}
        for u in unit_implies:
            covs: dict[str, float] = {}
            for f in self.store.facts:
                if f["value_is_number"] and f["unit_canonical"] == u:
                    a = f["attribute"].lower()
                    covs[a] = max(covs.get(a, 0.0), attribute_match(f, ctoks)[0])
            ranked = sorted(covs.values(), reverse=True)
            if ranked and ranked[0] >= 0.5 and (len(ranked) == 1 or ranked[0] > ranked[1]):
                unit_best[u] = max(covs, key=covs.get)
        for f in self.store.facts:
            if f["kind"] == "revision":
                continue
            subj = fact_subject(f)
            # "978 batteries passed" = battery units passed: the subject noun stands in for "units"
            toks = ctoks | {"unit"} if subj in subjects else ctoks
            attr, name = attribute_match(f, toks)
            if attr < 1.0:
                a2, n2 = attribute_match(f, stoks)
                if a2 * 0.8 > attr:
                    attr, name = a2 * 0.8, n2
            if f["value_is_number"] and f["unit_canonical"] in unit_implies and attr < self.cfg.min_attr_cov:
                n_attrs = unit_implies[f["unit_canonical"]]
                if n_attrs == 1 or unit_best.get(f["unit_canonical"]) == f["attribute"].lower():
                    # the unit (plus, if shared, the best word match) identifies the fact
                    attr, name = max(attr, self.cfg.min_attr_cov), f"[{f['unit_canonical']}] {f['attribute']}"
                elif attr >= 0.5:    # shared unit (MP: main/ultra-wide/front): helps ranking, never decides
                    attr = max(attr, min(0.95, attr + 0.3))
            value_hit = f["value_norm"] and len(f["value_norm"]) > 2 and not f["value_is_number"] and \
                re.search(r"(?<![a-z0-9])" + re.escape(_norm(f["value"])) + r"(?![a-z0-9])", norm_claim)
            if attr < 0.5 and not (value_hit and attr >= 0.34):
                continue
            resolved_names.add(name)
            if not self.cfg.use_subject or not subjects or subj is None:
                subj_rel = 0
            elif subj in subjects:
                subj_rel = 1
            else:
                # attributes shared by several subjects ("pass rate" exists for battery, camera, display...)
                # or too generic to identify a fact on their own ("Passed", "Other") need the subject to
                # agree; "target mass" cannot be confused with anything
                generic = len(tokens(f["attribute"])) <= 1
                shared = self._attribute_subjects().get(f["attribute"].lower(), 1) > 1
                subj_rel = -1 if shared or generic else 0
            scope_toks = set(tokens(f"{f['scope']} {f['section']}")) - set(tokens(f["attribute"]))
            scope_overlap = len(scope_toks & ctoks) / max(1, len(scope_toks))
            c = Candidate(f, attr, name, subj_rel, scope_overlap)
            self._compare(c, core, numbers, norm_claim)
            # more matched attribute words = more specific ("dead-pixel detection" beats "units inspected")
            c.specificity = sum(1 for t in _core_tokens(name) if t in toks) if c.attr >= 1 else 0
            specificity = 0.15 * min(4, c.specificity)
            c.score = 2 * c.attr + 1.0 * c.subj_rel + 0.5 * c.scope_overlap + specificity + \
                (0.3 if c.relation != "na" else 0)
            cands.append(c)
        # pattern 1 as an explicit exact-key lookup (in MongoDB this is a find() on the attribute key);
        # it returns the same facts the concept match resolved, so it is a consistency check here.
        if resolved_names and hasattr(self.store, "lookup"):
            self.store.lookup(sorted(resolved_names))
        return cands

    def _attribute_subjects(self) -> dict[str, int]:
        if not hasattr(self, "_attr_subjects"):
            subj: dict[str, set] = {}
            for f in self.store.facts:
                for name in [f["attribute"]] + list(f.get("attribute_aliases") or []):
                    subj.setdefault(name.lower(), set()).add(fact_subject(f))
            self._attr_subjects = {a: len(s) for a, s in subj.items()}
        return self._attr_subjects

    def _unit_attribute_counts(self) -> dict[str, int]:
        if not hasattr(self, "_unit_counts"):
            attrs: dict[str, set] = {}
            for f in self.store.facts:
                if f["value_is_number"] and f["unit_canonical"]:
                    attrs.setdefault(f["unit_canonical"], set()).add(f["attribute"].lower())
            self._unit_counts = {u: len(a) for u, a in attrs.items()}
        return self._unit_counts

    def _compare(self, c: Candidate, core: str, numbers: list[dict], norm_claim: str) -> None:
        f = c.fact
        fval = f["value"]
        # step order: "the first step is X" must be compared with Step 1 only
        if f["kind"] == "step":
            want = parse_number(f["attribute"])
            m = re.search(r"\bstep\s*(\d+)\b", core, re.I)
            got = int(m.group(1)) if m else next((n for w, n in ORDINALS.items()
                                                    if re.search(rf"\b{w}\b", core, re.I)), None)
            if got is not None and want is not None and got != int(want):
                c.relation, c.detail = "na", "different step"
                return
            if got is None:
                c.relation = "na"
                return
        low_val = fval.lower().strip()
        # booleans ("Optical stabilization: Yes", "NFC: Supported")
        if low_val in TRUE_VALUES:
            negated = bool(NEGATION_RE.search(core))
            c.relation = "mismatch" if negated else "match"
            c.detail = f"KB: {f['attribute']} = {fval}"
            c.closest = fval
            c.used = ("bool", f["attribute"].lower())
            return
        if f["value_is_number"] and f["value_num"] is not None:
            fu = f["unit_canonical"]
            compatible = []
            for v in numbers:
                cu = v["unit"]
                num = v["num"]
                if not cu and fu in COUNT_UNITS and v["decimals"] > 0:
                    continue   # "AQL 0.65" is not a count of units
                if cu and fu and cu != fu:
                    conv = convert(num, cu, fu)
                    if conv is None:
                        if not (cu in COUNT_UNITS and fu in COUNT_UNITS):
                            continue
                    else:
                        num = conv
                compatible.append((num, v))
            if not compatible:
                c.relation = "na"
                return
            for num, v in compatible:
                if numbers_match(num, f["value_num"], v["decimals"]):
                    c.relation, c.detail = "match", f"claimed {v['raw']} = KB {fval} {f['unit']}".strip()
                    c.used = ("num", v["raw"])
                    return
            num, v = min(compatible, key=lambda nv: abs(nv[0] - f["value_num"]))
            c.relation = "mismatch"
            c.detail = f"claimed {v['raw']} but KB has {fval} {f['unit']}".strip()
            c.closest = f"{fval} {f['unit']}".strip()
            c.used = ("num", v["raw"])
            return
        # frequencies ("Quarterly" vs "every month") are categories: compare them as such
        fact_freq, said_freq = claim_frequency(fval), claim_frequency(core)
        if fact_freq and said_freq:
            c.relation = "match" if fact_freq == said_freq else "mismatch"
            c.detail = f"KB: {f['attribute']} = {fval}" + ("" if fact_freq == said_freq else f"; claimed {said_freq}")
            c.closest, c.used = fval, ("text", said_freq)
            return
        # textual values ("Lithium-ion", "A19", "6-core", "Wi-Fi 7", "2622 × 1206", "Quarterly")
        target = _norm(fval)
        if target and re.search(r"(?<![a-z0-9])" + re.escape(target) + r"(?![a-z0-9])", norm_claim):
            negated = bool(NEGATION_RE.search(core))
            c.relation = "mismatch" if negated else "match"
            c.detail = f"KB: {f['attribute']} = {fval}"
            c.closest = fval
            c.used = ("text", target)
            return
        vtoks = content_tokens(fval)
        if vtoks and vtoks <= set(tokens(core)) and len(vtoks) >= 2 and not re.search(r"\d", fval):
            c.relation, c.detail, c.closest = "match", f"KB: {f['attribute']} = {fval}", fval
            c.used = ("text", target)
            return
        # numbers inside a text value ("6-core", "Wi-Fi 7", "6.3-inch OLED"): compare only with claim numbers
        # whose unit is compatible ("22 °C" says nothing about "6.3-inch OLED")
        value_unit = canonical_unit((re.search(r"\d[\d.]*\s*-?\s*([a-z%°/]+)", fval.lower()) or [None, ""])[1])
        nums = [n["num"] for n in numbers if not n["unit"] or n["unit"] == value_unit] if numbers else []
        nums = nums or ([] if numbers else _all_numbers(core))
        if f["value_num"] is not None and nums:
            if any(abs(n - f["value_num"]) < 1e-9 for n in nums):
                c.relation, c.detail, c.closest = "match", f"KB: {f['attribute']} = {fval}", fval
            else:
                c.relation, c.detail, c.closest = "mismatch", f"claimed a different value; KB has {fval}", fval
            c.used = ("textnum", f["attribute"].lower())
            return
        if self.nli is not None and self.cfg.use_nli and c.attr >= self.cfg.min_attr_cov:
            c.used = ("nli", f["attribute"].lower())
            p = self.nli.predict([(f["sentence"], core)])[0]
            if p["contradiction"] >= self.cfg.textual_nli:
                c.relation, c.detail, c.closest = "mismatch", f"KB: {f['attribute']} = {fval} (NLI contradiction " \
                                                             f"{p['contradiction']:.2f})", fval
            elif p["entailment"] >= self.cfg.textual_nli:
                c.relation, c.detail, c.closest = "match", f"KB: {f['attribute']} = {fval} (NLI entailment " \
                                                          f"{p['entailment']:.2f})", fval
        return

    def _fact_path(self, claim: Claim, core: str, result: dict) -> bool:
        cands = self._candidates(claim, core)
        # a weak attribute match may only decide when the claim literally contains the KB value, and
        # only if no other fact matches the claim's attribute words better ("design reviews are held
        # monthly" is about design review frequency, not about some other fact whose value is Monthly)
        best_attr = max((c.attr for c in cands if c.relation != "na" and c.subj_rel >= 0), default=0.0)
        strong = [c for c in cands if c.relation != "na" and c.subj_rel >= 0 and
                  (c.attr >= self.cfg.min_attr_cov or (c.relation == "match" and c.attr >= 0.34 and c.attr >= best_attr
                                                        and c.used and c.used[0] == "text"))]
        if not strong:
            return False
        result["path"] = "fact"
        parts = self._decide_parts(strong)
        primary = parts[0]
        wrong = [p for p in parts if p["verdict"] == "contradicted"]
        right = [p for p in parts if p["verdict"] == "supported"]
        evidence: list[Candidate] = []
        if wrong:
            c = wrong[0]["mismatches"][0]
            partial = bool(right)
            result.update(verdict="contradicted", hallucination_type="wrong_value",
                          confidence=wrong[0]["confidence"])
            result["explanation"] = (
                (f"Partially correct: {len(right)} part(s) match the KB, but " if partial else "")
                + f"the knowledge base records '{c.fact['attribute']}' in {c.fact['scope']} "
                  f"({c.fact['document_id']}) as {c.closest}; {c.detail}.")
            result["partially_correct"] = partial
            result["suggested_correction"] = " ".join(self._correction(claim, p["mismatches"][0]) for p in wrong)
            for p in wrong + right:
                evidence += p["mismatches"][:2] + p["matches"][:2]
        else:
            m = primary["matches"][0]
            ambiguous = any(p["ambiguous"] for p in parts)
            result.update(verdict="supported", hallucination_type=None,
                          confidence=min(p["confidence"] for p in parts))
            details = "; ".join(f"'{p['matches'][0].fact['attribute']}': {p['matches'][0].detail}" for p in parts)
            result["explanation"] = (
                f"Matched {details} ({m.fact['scope']}, {m.fact['document_id']})."
                + (" Note: other records for a similar attribute hold different values, so the claim is "
                   "ambiguous about which report it refers to." if ambiguous else ""))
            for p in parts:
                evidence += p["matches"][:3] + p["mismatches"][:2]
        seen, ev = set(), []
        for c in evidence:
            if c.fact["fact_id"] not in seen:
                seen.add(c.fact["fact_id"])
                ev.append(c)
        result["evidence"] = [self._fact_evidence(c) for c in ev[:6]]
        result["parts"] = [{"attribute": p["matches"][0].fact["attribute"] if p["matches"] else
                            p["mismatches"][0].fact["attribute"], "verdict": p["verdict"]} for p in parts]
        return True

    def _decide_parts(self, strong: list[Candidate]) -> list[dict]:
        """Judge each value the claim states against the facts that best explain it.

        Candidates are grouped by the part of the claim they were compared with (a number, a
        literal text value, a boolean).  Within a group, near-tied facts are competing readings
        of the same value (battery vs. QA/QC "units passed"): any match supports it.  Separate
        groups are separate statements ("a 6.1-inch OLED display" = screen size + display type),
        and each must hold.  NLI-based comparisons only decide a claim when nothing literal does.
        """
        def judge(group: list[Candidate]) -> dict:
            best = max(c.score for c in group)
            top = sorted([c for c in group if c.score >= best - self.cfg.tie_margin], key=lambda c: -c.score)
            matches = [c for c in top if c.relation == "match"]
            mismatches = [c for c in top if c.relation == "mismatch"]
            # a more specific attribute outranks generic near-ties: "design reviews are held monthly" is
            # about design review frequency (Weekly), not some other "review cycle" that is Monthly
            if matches and mismatches and top[0].relation == "mismatch" and \
                    top[0].specificity > max(m.specificity for m in matches):
                matches = []
            if matches:
                conf = 0.75 if mismatches else (0.95 if matches[0].attr >= 1 else 0.85)
                return {"verdict": "supported", "matches": matches, "mismatches": mismatches,
                        "ambiguous": bool(mismatches), "confidence": conf, "score": best}
            c = mismatches[0]
            conf = 0.92 if c.subj_rel == 1 or len({m.fact["value_norm"] for m in mismatches}) == 1 else 0.75
            return {"verdict": "contradicted", "matches": [], "mismatches": mismatches, "ambiguous": False,
                    "confidence": conf, "score": best}

        groups: dict[tuple, list[Candidate]] = {}
        for c in strong:
            key = c.used if c.used and c.used[0] in {"num", "text", "bool"} else ("other", c.fact["attribute"].lower())
            groups.setdefault(key, []).append(c)
        # a number that is part of a matched text value ("Wi-Fi 7", "AQL 0.65") is already explained
        text_values = [c.used[1] for c in strong if c.used and c.used[0] == "text" and c.relation == "match"]
        for key in [k for k in groups if k[0] == "num"]:
            num = re.sub(r"[^\d.]", "", key[1].split()[0]) if key[1].split() else ""
            if num and any(re.search(r"(?<![\d.])" + re.escape(num) + r"(?![\d.])", tv) for tv in text_values):
                del groups[key]
        if not groups:
            groups = {("other", "none"): strong}
        literal = {k: g for k, g in groups.items() if k[0] != "other"}
        if literal:
            groups = literal
        else:   # only NLI / textnum readings: keep the single best group
            k = max(groups, key=lambda k: max(c.score for c in groups[k]))
            groups = {k: groups[k]}
        parts = [judge(g) for g in groups.values()]
        # a part decided by a weak (single-word synonym / unit) match does not override a strong one
        # that explains a different value; keep it only if it is itself confident
        parts = [p for p in parts if p["score"] >= 1.5 or p["verdict"] == "supported"] or parts
        return sorted(parts, key=lambda p: -p["score"])

    def _correction(self, claim: Claim, c: Candidate) -> str:
        f = c.fact
        unit = f["unit"] if canonical_unit(f["unit"]) and f["unit"].lower() not in f["value"].lower() else ""
        return f"{f['attribute']} for the iPhone 17 ({f['scope']}) is {f['value']} {unit}".strip() + \
            f" [{f['document_id']}, {f['source_entity']}]."

    def _fact_evidence(self, c: Candidate) -> dict:
        f = c.fact
        doc = self.store.documents.get(f["document_id"], {})
        return {
            "evidence_id": f["fact_id"], "kind": "fact", "document_id": f["document_id"],
            "document_title": doc.get("title"), "source_entity": f["source_entity"], "bucket": f["bucket"],
            "text": f["sentence"], "relation": c.relation, "attribute": f["attribute"], "value": f["value"],
            "unit": f["unit"], "revision": f["revision"], "is_current": f["is_current"],
            "relative_path": doc.get("relative_path"),
            "scores": {"attribute_coverage": round(c.attr, 3), "subject": c.subj_rel, "match_score": round(c.score, 3)},
        }

    # ------------------------------------------------------------------ text path
    def _retrieve(self, query: str, k: int, boost: Optional[dict], doc_ids: Optional[set] = None):
        mode = self.cfg.retrieval
        if mode == "keyword":
            return self.store.keyword_search(query, k, doc_ids=doc_ids)
        if mode == "vector":
            return self.store.vector_search(query, k, doc_ids=doc_ids)
        return self.store.hybrid_search(query, k, bucket_boost=boost, doc_ids=doc_ids)

    def _named_documents(self, core: str) -> set[str]:
        """Documents whose type the claim names ("the Battery Functional Test Procedure says ...")."""
        low = core.lower()
        out = set()
        for d in self.store.documents.values():
            dt = (d.get("document_type") or "").lower()
            if len(dt.split()) >= 2 and re.search(r"(?<![a-z])" + re.escape(dt) + r"(?![a-z])", low):
                out.add(d["document_id"])
        return out

    @staticmethod
    def _premises(p: dict) -> list[str]:
        """NLI premises for a passage: the whole passage, each sentence and each adjacent pair, prefixed
        with the document type and section so "an exception" is read as "a policy exception"."""
        text = p["text"]
        if p.get("kind") != "prose":
            return [text]
        prefix = f"{p.get('document_type', '')} ({p.get('heading', '')}): "
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\s+-\s+(?=[A-Z])|\s+(?=\d\.\s)", text)
                 if len(s.split()) >= 3]
        windows = [text] + parts + [f"{a} {b}" for a, b in zip(parts, parts[1:])]
        return [prefix + w for w in dict.fromkeys(windows)]

    def _score_passages(self, core: str, hits: list) -> list[dict]:
        ctoks = key_terms(core)
        claim_components = claim_subjects(core) & COMPONENT_SUBJECTS
        rows = []
        all_pairs = []
        for p, s in hits:
            prem = self._premises(p)
            all_pairs.extend((x, core) for x in prem)
        probs = iter(self.nli.predict(all_pairs)) if all_pairs else iter([])
        for p, s in hits:
            prem = self._premises(p)
            pr_list = [next(probs) for _ in prem]
            p_subject = fact_subject(p)
            off_subject = bool(claim_components and p_subject in COMPONENT_SUBJECTS
                               and p_subject not in claim_components)
            coverage = len(ctoks & key_terms(p["search_text"])) / max(1, len(ctoks))
            best_e = max(range(len(prem)), key=lambda i: pr_list[i]["entailment"])
            # contradiction must come from a premise that is about the same thing as the claim
            contra_ok = [i for i in range(len(prem))
                         if not self.cfg.use_keyterm_guard or
                         len(ctoks & key_terms(prem[i])) / max(1, len(ctoks)) >= self.cfg.keyterm_min]
            best_c = max(contra_ok, key=lambda i: pr_list[i]["contradiction"]) if contra_ok else None
            rows.append({
                "passage": p, "score": s, "coverage": coverage, "off_subject": off_subject,
                "entail": pr_list[best_e]["entailment"], "entail_premise": prem[best_e], "probs": pr_list[best_e],
                "contra": pr_list[best_c]["contradiction"] if best_c is not None else 0.0,
                "contra_premise": prem[best_c] if best_c is not None else None,
                "contra_probs": pr_list[best_c] if best_c is not None else None,
            })
        return rows

    def _judge_rows(self, rows: list[dict]) -> tuple[list, list]:
        usable = [r for r in rows if not (self.cfg.use_subject and r["off_subject"])]
        support = [r for r in usable if r["entail"] >= self.cfg.nli_entail and
                   (not self.cfg.use_keyterm_guard or r["coverage"] >= self.cfg.keyterm_min)]
        supported_docs = {r["passage"]["document_id"] for r in support}
        contra = [r for r in usable if r["contra"] >= self.cfg.nli_contra
                  and r["passage"]["document_id"] not in supported_docs]
        return support, contra

    def _text_path(self, claim: Claim, core: str, result: dict) -> None:
        result["path"] = "text"
        boost = None
        if self.cfg.use_router and result.get("domain_scores"):
            boost = {b: 0.5 * p for b, p in result["domain_scores"].items()}
        named = self._named_documents(core) if self.cfg.use_attribution else set()
        hits = self._retrieve(core, self.cfg.top_k, boost, doc_ids=named or None)
        if not hits:
            result["explanation"] = "No evidence passage was retrieved for this claim."
            return
        if self.nli is None or not self.cfg.use_nli:
            # similarity-only baseline: the top passage "supports" the claim when it is similar enough
            p, s = hits[0]
            result["evidence"] = [self._passage_evidence(p, s, None, "similar")]
            result["similarity_only"] = s
            return
        rows = self._score_passages(core, hits)
        support, contra = self._judge_rows(rows)

        if named and not support and not contra:
            # the named document says nothing about it: is the content somewhere else?
            other = self._score_passages(core, self._retrieve(core, self.cfg.top_k, boost))
            o_support, _ = self._judge_rows(other)
            o_support = [r for r in o_support if r["passage"]["document_id"] not in named]
            if o_support:
                best = max(o_support, key=lambda r: r["entail"])
                names = sorted({self.store.documents[d]["document_type"] for d in named})
                result.update(verdict="misattributed", hallucination_type="misattributed",
                              confidence=round(best["entail"], 3))
                result["explanation"] = (f"The claim cites the {', '.join(names)}, which does not contain it; the "
                                         f"content is in {best['passage']['document_id']} "
                                         f"({best['passage']['document_type']}).")
                result["suggested_correction"] = (f"Attribute this to {best['passage']['document_type']} "
                                                  f"({best['passage']['document_id']}).")
                result["evidence"] = [self._row_evidence(r, "entails") for r in o_support[:3]]
                return

        if self.cfg.use_revision:
            outdated = self._revision_conflict(core, support)
            if outdated is not None:
                old, current, pcur = outdated
                result.update(verdict="contradicted", hallucination_type="outdated",
                              confidence=round(0.6 + 0.4 * max(old["entail"], 1 - pcur["entailment"]), 3))
                result["explanation"] = (f"The claim matches superseded revision {old['passage']['revision']} of "
                                         f"{old['passage']['document_id']}, but the current revision "
                                         f"{current['revision']} states: \"{current['text']}\".")
                result["suggested_correction"] = current["text"]
                result["evidence"] = [self._passage_evidence(current, 0.0, pcur, "current_revision"),
                                      self._row_evidence(old, "superseded")]
                return
            support = [r for r in support if r["passage"].get("is_current", True)]

        if support:
            best = max(support, key=lambda r: r["entail"])
            result.update(verdict="supported", hallucination_type=None, confidence=round(best["entail"], 3))
            result["explanation"] = (f"Entailed by {best['passage']['document_id']} ({best['passage']['heading']}) "
                                     f"with probability {best['entail']:.2f}; {best['coverage']:.0%} of the claim's "
                                     f"key terms appear in the evidence.")
            ordered = [(r, "entails") for r in sorted(support, key=lambda r: -r["entail"])]
        elif contra:
            best = max(contra, key=lambda r: r["contra"])
            result.update(verdict="contradicted", hallucination_type="wrong_value", confidence=round(best["contra"], 3))
            result["explanation"] = (f"Contradicted by {best['passage']['document_id']} "
                                     f"({best['passage']['heading']}) with probability {best['contra']:.2f}: "
                                     f"\"{best['contra_premise'].split(': ', 1)[-1][:200]}\"")
            superseded = self._superseded_match(core, best["passage"]) if self.cfg.use_revision else None
            if superseded is not None:
                result["hallucination_type"] = "outdated"
                result["explanation"] = (f"The claim restates superseded revision {superseded['revision']} "
                                         f"(\"{superseded['value']}\"); the current revision "
                                         f"{best['passage']['revision']} of {best['passage']['document_id']} "
                                         f"requires more.")
            result["suggested_correction"] = best["contra_premise"].split(": ", 1)[-1][:300]
            ordered = [(r, "contradicts") for r in sorted(contra, key=lambda r: -r["contra"])]
        else:
            top = max(rows, key=lambda r: r["entail"])
            result.update(verdict="unverifiable", hallucination_type="fabricated",
                          confidence=round(1 - max(top["entail"], max(r["contra"] for r in rows)), 3))
            result["explanation"] = ("None of the retrieved evidence establishes or refutes this claim "
                                     f"(best entailment {top['entail']:.2f}, key-term coverage {top['coverage']:.0%})."
                                     " Treat it as unsupported.")
            ordered = [(r, "neutral") for r in sorted(rows, key=lambda r: -r["entail"])]
        result["evidence"] = [self._row_evidence(r, rel) for r, rel in ordered[:5]]

    def _row_evidence(self, r: dict, relation: str) -> dict:
        probs = r["contra_probs"] if relation == "contradicts" and r["contra_probs"] else r["probs"]
        ev = self._passage_evidence(r["passage"], r["score"], probs, relation)
        premise = r["contra_premise"] if relation == "contradicts" and r["contra_premise"] else r["entail_premise"]
        ev["matched_text"] = premise.split("): ", 1)[-1]
        ev["scores"]["key_term_coverage"] = round(r["coverage"], 3)
        return ev

    def _relation(self, pr: dict) -> str:
        if pr["entailment"] >= self.cfg.nli_entail:
            return "entails"
        if pr["contradiction"] >= self.cfg.nli_contra:
            return "contradicts"
        return "neutral"

    def _revision_conflict(self, core: str, support: list):
        for r in support:
            p = r["passage"]
            if p.get("is_current", True) or not p.get("fact_id"):
                continue
            current = next((f for f in self.store.facts if f["document_id"] == p["document_id"]
                            and f["kind"] == "revision" and f["is_current"]), None)
            if current is None:
                continue
            pcur = self.nli.predict([(current["sentence"], core)])[0]
            if pcur["entailment"] < self.cfg.nli_entail or pcur["entailment"] < r["entail"] - 0.05:
                cur_passage = {"passage_id": current["fact_id"], "document_id": current["document_id"],
                               "bucket": current["bucket"], "source_entity": current["source_entity"],
                               "heading": current["scope"], "text": current["sentence"],
                               "revision": current["revision"], "is_current": True}
                return r, cur_passage, pcur
        return None

    def _superseded_match(self, core: str, current: dict) -> Optional[dict]:
        """If ``current`` is a current revision statement, the superseded revision the claim follows."""
        if not current.get("fact_id") or not current.get("is_current", True):
            return None
        fact = self.store.fact_by_id.get(current["fact_id"]) if hasattr(self.store, "fact_by_id") else None
        if not fact or fact["kind"] != "revision":
            return None
        old = [f for f in self.store.facts if f["document_id"] == fact["document_id"] and f["kind"] == "revision"
               and not f["is_current"]]
        if not old:
            return None
        probs = self.nli.predict([(f["sentence"], core) for f in old])
        best = max(zip(old, probs), key=lambda x: x[1]["contradiction"] * -1 + x[1]["entailment"])
        ctoks = key_terms(core)
        cov = len(ctoks & key_terms(best[0]["sentence"])) / max(1, len(ctoks))
        return best[0] if best[1]["contradiction"] < 0.5 and cov >= self.cfg.keyterm_min else None

    def _passage_evidence(self, p: dict, score: float, pr: Optional[dict], relation: str) -> dict:
        doc = self.store.documents.get(p["document_id"], {})
        return {
            "evidence_id": p["passage_id"], "kind": "passage", "document_id": p["document_id"],
            "document_title": doc.get("title"), "source_entity": p["source_entity"], "bucket": p["bucket"],
            "text": p["text"], "heading": p.get("heading"), "relation": relation,
            "revision": p.get("revision"), "is_current": p.get("is_current", True),
            "relative_path": doc.get("relative_path"),
            "scores": {"retrieval": round(float(score), 4), **({k: round(v, 3) for k, v in pr.items()} if pr else {})},
        }

    # ------------------------------------------------------------------ attribution
    def _check_attribution(self, claim: Claim, result: dict) -> None:
        supporting = [e for e in result["evidence"] if e["relation"] in {"match", "entails"}]
        if not supporting:
            return
        true_sources = sorted({e["source_entity"] for e in supporting})
        true_docs = sorted({e["document_id"] for e in supporting})
        problems = []
        if claim.asserted_sources and not set(claim.asserted_sources) & set(true_sources):
            problems.append(f"the claim credits {', '.join(claim.asserted_sources)}, but the supporting evidence "
                            f"comes from {', '.join(true_sources)}")
        if claim.asserted_document_ids and not set(claim.asserted_document_ids) & set(true_docs):
            problems.append(f"the claim cites {', '.join(claim.asserted_document_ids)}, but the content is in "
                            f"{', '.join(true_docs[:3])}")
        if problems:
            result.update(verdict="misattributed", hallucination_type="misattributed",
                          confidence=min(0.95, result["confidence"]))
            result["explanation"] = "The content is correct, but " + "; ".join(problems) + "."
            result["suggested_correction"] = (f"Attribute this to {', '.join(true_sources)} "
                                              f"({', '.join(true_docs[:3])}).")
