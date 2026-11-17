"""Canonical source entities (departments and external bodies) and how claims name them.

Misattribution detection compares the source a claim *asserts* ("according to QA/QC") with
the source of the evidence that actually supports it.  Both sides are mapped onto these
canonical names first.
"""

from __future__ import annotations

import re
from typing import Optional

# canonical name -> (kind, phrases that refer to it in free text)
SOURCE_ENTITIES: dict[str, tuple[str, list[str]]] = {
    "R&D": ("department", ["r&d", "r & d", "r and d", "research and development", "research & development",
                           "research_development", "rnd", "research team", "engineering r&d"]),
    "QA/QC": ("department", ["qa/qc", "qa qc", "qa_qc", "qaqc", "quality assurance", "quality control",
                             "quality team", "qa team", "qc team", "quality department", "qa department"]),
    "Testing": ("department", ["testing department", "testing team", "test team", "test department",
                               "validation team", "test lab team", "testing group", "testing"]),
    "Design Engineering": ("department", ["design engineering", "design_engineering", "design team",
                                          "mechanical design team", "industrial design team"]),
    "Industrial Engineering": ("department", ["industrial engineering", "industrial_engineering",
                                              "ie team", "ie department"]),
    "Manufacturing": ("department", ["manufacturing", "production team", "assembly team", "assembly line team",
                                     "production department", "manufacturing team", "assembly"]),
    "Packaging": ("department", ["packaging department", "packaging team", "packaging"]),
    "Procurement": ("department", ["procurement", "purchasing", "sourcing team", "purchasing department"]),
    "Compliance": ("department", ["compliance department", "compliance team", "compliance"]),
    "Logistics": ("department", ["logistics department", "logistics team", "internal logistics"]),
    "Policy Management": ("department", ["policy management", "policy_management", "policy office"]),
    "Approval Management": ("department", ["approval management", "approval_management", "approvals board"]),
    "Data Management": ("department", ["data management", "data_management", "structured records"]),
    "Apple": ("external", ["apple", "apple inc", "the customer"]),
    "Certification & Test Labs": ("external", ["certification lab", "certification labs", "test lab",
                                               "test labs", "certification & test labs", "third-party lab",
                                               "third party lab", "accredited lab", "certification body"]),
    "Component Suppliers": ("external", ["component supplier", "component suppliers", "supplier report",
                                         "the suppliers", "suppliers"]),
    "Logistics Partners": ("external", ["logistics partner", "logistics partners", "shipping partner",
                                        "freight partner", "carrier"]),
    "Regulatory Bodies": ("external", ["regulator", "regulators", "regulatory body", "regulatory bodies",
                                       "regulatory agency", "regulatory authority", "regulatory"]),
    "Standards Organizations": ("external", ["standards organization", "standards organizations",
                                             "standards body", "standards bodies", "iso", "standards organisation"]),
}

EXTERNAL_FOLDERS = {
    "apple": "Apple",
    "certification_labs": "Certification & Test Labs",
    "component_suppliers": "Component Suppliers",
    "logistics_partners": "Logistics Partners",
    "regulatory": "Regulatory Bodies",
    "standards_organizations": "Standards Organizations",
}

_DEPARTMENT_HEADER = {
    "r&d": "R&D", "r&d;": "R&D", "research_development": "R&D", "qa_qc": "QA/QC", "testing": "Testing",
    "design_engineering": "Design Engineering", "industrial_engineering": "Industrial Engineering",
    "manufacturing": "Manufacturing", "assembly": "Manufacturing", "packaging": "Packaging",
    "procurement": "Procurement", "compliance": "Compliance", "logistics": "Logistics",
    "policy_management": "Policy Management", "approval_management": "Approval Management",
    "data_management": "Data Management", "component supplier": "Component Suppliers",
    "external_relations": None,
}

DOC_ID_RE = re.compile(r"\b(?:PSP|INT|EXT|POL|PROC|QIP|TST|MFG|LOG|ENG|CMP|APR|DOC|SD)-IP17-[A-Z0-9_-]+\b", re.I)


def canonical_department(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    key = raw.strip().lower().rstrip(";")
    if key in _DEPARTMENT_HEADER:
        return _DEPARTMENT_HEADER[key]
    for name, (_, phrases) in SOURCE_ENTITIES.items():
        if key == name.lower() or key in phrases:
            return name
    return raw.strip()


# Build one alternation of all source phrases; longer phrases first so "testing department" beats "testing".
_PHRASES = sorted(
    {(phrase, name) for name, (_, phrases) in SOURCE_ENTITIES.items() for phrase in phrases + [name.lower()]},
    key=lambda item: -len(item[0]),
)
_PHRASE_TO_NAME = {p: n for p, n in _PHRASES}
_ALT = "|".join(re.escape(p) for p, _ in _PHRASES)

# A phrase is an *asserted* source only in an attribution structure.  Topic words such as
# "logistics", "quality assurance" or "regulatory" also name subjects ("the logistics on-time
# rate"), so a bare mention is never enough.
_CUE_BEFORE = (r"(?:according to|as (?:stated|reported|documented|specified|noted|recorded|confirmed) (?:by|in)|"
               r"per|(?:reported|stated|documented|specified|confirmed|published|issued|certified|measured|recorded|"
               r"provided|cited|set|defined|required) by|by|from)")
_ORG_NOUN = (r"(?:\s+(?:department|dept|team|division|group|labs?|laborator(?:y|ies)|partners?|bod(?:y|ies)|"
             r"organi[sz]ations?|office|board|function|engineers?))?")
_REPORT_VERBS = (r"reports|reported|says|said|states|stated|confirms|confirmed|notes|noted|shows|showed|indicates|"
                 r"indicated|claims|claimed|found|finds|documents|documented")
_ACTION_VERBS = (r"lists|listed|records|recorded|specifies|specified|sets|set|requires|required|defines|defined|"
                 r"mandates|mandated|targets|measured|measures|publishes|published|certified|certifies|reviewed|"
                 r"accepted|tested|approved|keeps|maintains|uses|delivered|shipped|executed|studied|ran|produced|"
                 r"inspected|built")
_RX_CUE = re.compile(rf"(?<![a-z0-9]){_CUE_BEFORE}\s+(?:the\s+)?(?P<p>{_ALT}){_ORG_NOUN}(?![a-z0-9])", re.I)
_RX_SUBJECT = re.compile(
    # a possessive is an attribution only when what follows is a record ("Apple's review report"),
    # not the product ("Apple's iPhone 17")
    rf"(?:^|[.;:]\s+|,\s+)(?:the\s+)?(?P<p>{_ALT}){_ORG_NOUN}(?:(?:'s|’s)\s+(?:[\w-]+\s+){{0,2}}?"
    rf"(?:reports?|records|data|review|specifications?|documents?|findings|results|figures|numbers)|"
    rf"\s+(?:{_REPORT_VERBS}|{_ACTION_VERBS}))(?![a-z0-9])",
    re.I,
)
# phrases that need an organisational noun after them to count in the subject position
# ("Manufacturing produced 5,000 units" counts; "Testing temperature range is..." does not)
_BARE_OK = {"apple", "r&d", "qa/qc", "procurement", "manufacturing", "compliance", "packaging", "industrial engineering",
            "design engineering", "the customer", "regulators", "component suppliers", "logistics partners",
            "certification labs", "standards organizations", "standards bodies", "research and development"}


def _attribution_matches(text: str):
    for m in _RX_CUE.finditer(text):
        yield m, "cue"
    for m in _RX_SUBJECT.finditer(text):
        phrase = m.group("p").lower()
        has_org_noun = bool(re.search(r"(department|dept|team|division|group|lab|partner|bod|organi|office|board|"
                                      r"function|engineer)", text[m.start("p"):m.end()], re.I))
        if has_org_noun or phrase in _BARE_OK:
            yield m, "subject"


def asserted_sources(text: str) -> list[str]:
    """Canonical names of the sources a sentence credits ("according to QA/QC", "the R&D team reported")."""
    found: list[str] = []
    for m, _ in sorted(_attribution_matches(text), key=lambda x: x[0].start()):
        name = _PHRASE_TO_NAME.get(m.group("p").lower())
        if name and name not in found:
            found.append(name)
    return found


_STRIP_RX = [
    re.compile(rf"(?i)(?<![a-z0-9])(?:according to|as (?:stated|reported|documented|specified|noted|recorded|confirmed) "
               rf"(?:by|in)|per)\s+(?:the\s+)?(?:{_ALT}){_ORG_NOUN}(?:'s\s+[\w ]{{0,30}}?)?\s*,?\s*"),
    re.compile(rf"(?i)\s*,?\s*(?:reported|stated|documented|specified|confirmed|published|issued|certified|measured|"
               rf"recorded|cited) by\s+(?:the\s+)?(?:{_ALT}){_ORG_NOUN}(?![a-z0-9])"),
    re.compile(rf"(?i)(?:^|(?<=[.;:]\s))(?:the\s+)?(?:{_ALT}){_ORG_NOUN}\s+(?:{_REPORT_VERBS})\s+(?:that\s+)?"),
    re.compile(r"\(?\b(?:PSP|INT|EXT|POL|PROC|QIP|TST|MFG|LOG|ENG|CMP|APR|DOC|SD)-IP17-[A-Z0-9_-]+\b\)?", re.I),
]


def strip_attribution(text: str) -> str:
    """The claim without its attribution wrapper ('according to X,', 'X reports that', doc IDs)."""
    out = text
    for rx in _STRIP_RX:
        out = rx.sub(" ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,")
    return out[:1].upper() + out[1:] if out else out


def asserted_document_ids(text: str) -> list[str]:
    return sorted({m.group(0).upper() for m in DOC_ID_RE.finditer(text)})
