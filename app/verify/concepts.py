"""Concept layer: how people (and LLMs) name the attributes stored in the KB.

Vector similarity alone treats "battery capacity is 3600 mAh" and "battery capacity is 4000 mAh"
as near-duplicates, and "battery pass rate" as close to "camera pass rate".  The verifier
therefore matches a claim to KB facts by *concept* (attribute + subject) and compares values
explicitly.  This module holds the vocabulary for that match.
"""

from __future__ import annotations

import re
from functools import lru_cache

from app.kb.text_utils import tokens

# KB attribute (lower case) -> other ways of saying it
ATTRIBUTE_SYNONYMS: dict[str, list[str]] = {
    "chip family": ["chip", "processor", "chipset", "soc", "system on chip", "bionic chip", "a-series chip", "cpu chip"],
    "process node": ["process technology", "manufacturing process", "fabrication process", "lithography", "node",
                     "process"],
    "cpu configuration": ["cpu cores", "cpu core count", "number of cpu cores", "cpu"],
    "gpu configuration": ["gpu cores", "gpu core count", "number of gpu cores", "graphics cores", "gpu"],
    "neural processing unit": ["neural engine", "neural cores", "npu", "neural engine cores"],
    "nominal peak cpu frequency": ["cpu frequency", "clock speed", "peak frequency", "cpu clock", "maximum cpu frequency",
                                   "max clock speed", "frequency", "clocked"],
    "memory technology": ["ram type", "memory type", "dram type"],
    "memory capacity": ["ram", "memory", "ram capacity", "system memory"],
    "memory data rate": ["memory speed", "ram speed", "data rate", "transfer rate"],
    "memory channels": ["memory channel count"],
    "memory package": ["memory packaging", "package on package"],
    "display type": ["screen type", "panel type", "display technology", "panel"],
    "screen size": ["display size", "screen", "display diagonal", "diagonal"],
    "resolution": ["screen resolution", "display resolution", "pixel resolution"],
    "refresh rate": ["display refresh rate", "screen refresh rate", "promotion"],
    "peak brightness": ["brightness", "maximum brightness", "max brightness", "peak luminance"],
    "color depth": ["colour depth", "bit depth"],
    "touch sampling rate": ["touch sampling", "touch response rate"],
    "battery chemistry": ["battery type", "cell chemistry", "battery technology"],
    "nominal capacity": ["battery capacity", "battery size", "capacity", "battery rating", "battery"],
    "nominal voltage": ["battery voltage", "voltage"],
    "wired charging target": ["wired charging", "fast charging", "charging speed", "charging power", "wired charging speed",
                              "charger"],
    "wireless charging target": ["wireless charging", "magsafe charging", "qi charging", "wireless charging speed"],
    "cycle-life target": ["cycle life", "charge cycles", "battery cycle life", "charging cycles", "battery cycles"],
    "main camera": ["main sensor", "primary camera", "wide camera", "rear camera", "main rear camera", "camera"],
    "ultra-wide camera": ["ultrawide camera", "ultra wide camera", "ultra-wide lens", "ultrawide"],
    "front camera": ["selfie camera", "front-facing camera", "truedepth camera", "front facing camera"],
    "main sensor aperture": ["aperture", "main camera aperture", "f-stop"],
    "optical stabilization": ["optical image stabilization", "ois", "image stabilization", "stabilisation",
                              "optical image stabilisation"],
    "video resolution": ["video recording", "video", "records video", "video capture"],
    "cellular technology": ["cellular", "mobile network", "network support", "cellular connectivity"],
    "wi-fi": ["wifi", "wi fi", "wireless lan", "wlan"],
    "bluetooth": ["bluetooth version"],
    "nfc": ["near field communication", "contactless"],
    "gnss": ["gps", "satellite positioning", "navigation"],
    "usb": ["charging port", "port", "connector", "usb port", "usb-c port"],
    "body material": ["frame material", "chassis", "body", "housing", "frame"],
    "back material": ["back glass", "rear panel", "back panel", "back"],
    "frame thickness": ["thickness", "thick", "depth"],
    "target mass": ["weight", "mass", "weighs"],
    "ingress rating": ["water resistance", "ip rating", "dust and water resistance", "water and dust resistance",
                       "ingress protection"],
    "color variants": ["colors", "colours", "color options", "colour options", "finishes"],
    "overall pass rate": ["pass rate", "inspection pass rate", "yield", "passing rate"],
    "functional pass rate": ["pass rate", "validation pass rate"],
    "first-pass yield": ["first pass yield", "fpy", "yield"],
    "units inspected": ["inspected units", "units were inspected"],
    "units tested": ["tested units", "units were tested", "test units"],
    "units passed": ["passed units", "units that passed"],
    "units failed": ["failed units", "units that failed"],
    "assembly line capacity": ["line capacity", "production capacity", "daily capacity", "assembly capacity"],
    "standard cycle time": ["cycle time", "assembly cycle time"],
    "approved supplier count": ["approved suppliers", "number of approved suppliers", "supplier count"],
    "document retention target": ["record retention", "document retention", "retention period", "documents retained"],
    "record retention": ["records kept", "records retained", "kept records", "retention period"],
    "evidence retention": ["evidence retention period", "retention"],
    "drop-test height": ["drop test height", "drop test"],
    "packaging line rate": ["packaging rate", "packaging throughput"],
    "target takt time": ["takt time"],
    "stress test duration": ["stress test", "stress-test duration", "stress testing duration"],
    "stress-test duration": ["stress test duration", "stress test"],
    "temperature range": ["operating temperature", "test temperature range"],
    "test temperature": ["testing temperature"],
    "compliance review frequency": ["compliance review", "compliance reviews"],
    "audit preparation lead time": ["audit preparation", "audit lead time"],
    "purchase order lead-time target": ["purchase order lead time", "po lead time", "lead time"],
    "incoming inspection sampling": ["incoming sampling", "incoming aql"],
    "final inspection sampling": ["final sampling", "final aql"],
    "transport mode": ["shipping mode", "transport", "shipping method"],
    "target on-time delivery": ["on-time delivery", "on time delivery", "delivery target"],
    "prototype builds": ["prototype build", "builds"],
    "validation stage": ["validation stages", "evt dvt pvt", "build stages"],
}

# words that qualify an attribute without changing which fact it refers to
OPTIONAL_MODIFIERS = {"overall", "nominal", "target", "standard", "total", "peak", "maximum", "configur",
                      "recorded", "reported"}

# subjects a claim can be "about"; a fact whose subject differs from the one the claim names is
# a different fact even if the attribute matches ("camera pass rate" vs "battery pass rate")
SUBJECT_WORDS: dict[str, list[str]] = {
    "battery": ["battery", "batteries", "cell"],
    "camera": ["camera", "cameras", "lens", "sensor"],
    "display": ["display", "screen", "panel", "oled"],
    "memory": ["memory", "ram", "lpddr5x", "dram"],
    "processor": ["processor", "chip", "cpu", "soc", "a19"],
    "connectivity": ["connectivity", "wireless", "wi-fi", "bluetooth", "cellular", "nfc", "gnss", "usb"],
    "design": ["design inspection", "enclosure", "housing", "industrial design"],
    "qa/qc": ["qa/qc", "qa qc", "quality assurance", "quality control", "final inspection", "qa"],
    "manufacturing": ["manufacturing", "production", "assembly line", "assembly"],
    "packaging": ["packaging", "package", "packages", "carton"],
    "procurement": ["procurement", "purchasing", "purchase order"],
    "compliance": ["compliance", "compliant"],
    "testing": ["testing department", "test cases", "regression"],
    "design engineering": ["design engineering", "assemblies", "assembly inspection", "frame tolerance"],
    "industrial engineering": ["industrial engineering", "workstations", "workstation", "takt", "utilization"],
    "r&d": ["r&d", "research and development", "prototype", "prototypes"],
    "certification labs": ["certification", "certification lab", "test lab", "lab", "labs", "emc"],
    "component suppliers": ["supplier lots", "component supplier", "component suppliers", "incoming lots"],
    "logistics partners": ["logistics", "shipment", "shipments", "delivery", "transport"],
    "regulatory": ["regulatory", "regulator", "regulations"],
    "standards": ["standards", "standard conformance", "iso"],
    "apple": ["apple review", "requirements reviewed", "customer requirements", "apple"],
}

# map a fact (by document topic) to the subject keys above
TOPIC_SUBJECT = {
    "battery": "battery", "camera": "camera", "display": "display", "memory": "memory", "processor": "processor",
    "connectivity": "connectivity", "design": "design", "quality_assurance": "qa/qc",
    "assembly_production": "manufacturing", "packaging_operations": "packaging", "supplier_procurement": "procurement",
    "regulatory_compliance": "compliance", "product_validation": "testing", "mechanical_design": "design engineering",
    "process_optimization": "industrial engineering", "product_development": "r&d",
    "certification_testing": "certification labs", "supplier_components": "component suppliers",
    "logistics": "logistics partners", "regulatory_requirements": "regulatory", "industry_standards": "standards",
    "customer_requirements": "apple", "quality_metrics": "qa/qc", "manufacturing_records": "manufacturing",
    "defect_records": "manufacturing", "supplier_records": "component suppliers", "component_specs": None,
    "product_master": None,
}

# variant / model names the KB does not cover
OTHER_MODELS_RE = re.compile(
    r"\biphone\s*(?:17\s*(?:pro\s*max|pro|plus|air|mini|e)\b|1[0-6]\b|\d{2}\s*(?:pro|plus|max)\b|se\b|x\b|xr\b)|"
    r"\b(?:galaxy\s+[a-z]?\d+|(?:google\s+)?pixel\s+\d+|oneplus\s+\d+|xiaomi|huawei)\b",
    re.I,
)


# the KB's own topic names are also ways of naming a subject ("product validation" -> testing)
for _topic, _subject in TOPIC_SUBJECT.items():
    if _subject and "_" in _topic:
        SUBJECT_WORDS.setdefault(_subject, []).append(_topic.replace("_", " "))


def fact_subject(fact: dict) -> str | None:
    topic = fact.get("topic") or ""
    if topic in TOPIC_SUBJECT:
        return TOPIC_SUBJECT[topic]
    root = topic.split("_")[0]
    return TOPIC_SUBJECT.get(root, root or None)


def claim_subjects(text: str) -> set[str]:
    low = " " + text.lower() + " "
    found = set()
    for subject, words in SUBJECT_WORDS.items():
        for w in words:
            # plural forms count too ("displays", "regulators", "batteries")
            stem_w = re.escape(w[:-1]) + r"(?:ys?|ies)" if w.endswith("y") else re.escape(w) + r"(?:s|es)?"
            if re.search(r"(?<![a-z0-9])" + stem_w + r"(?![a-z0-9])", low):
                found.add(subject)
                break
    return found


def attribute_names(fact: dict) -> list[str]:
    names = [fact["attribute"]] + list(fact.get("attribute_aliases") or [])
    for n in list(names):
        names.extend(ATTRIBUTE_SYNONYMS.get(n.lower(), []))
    return names


@lru_cache(maxsize=4096)
def _core_tokens(phrase: str) -> tuple[str, ...]:
    toks = [t for t in tokens(phrase) if not re.match(r"^[\d.]+$", t)]
    return tuple([t for t in toks if t not in OPTIONAL_MODIFIERS] or toks)


def phrase_coverage(phrase: str, claim_tokens: set[str]) -> float:
    """Share of the phrase's content tokens that the claim contains (optional modifiers ignored)."""
    core = _core_tokens(phrase)
    if not core:
        return 0.0
    return sum(1 for t in core if t in claim_tokens) / len(core)


def attribute_match(fact: dict, claim_tokens: set[str]) -> tuple[float, str]:
    """Best coverage over the fact's attribute names and the name that produced it.

    Multi-word names that are fully covered score 1.0; a fully covered single generic word
    ("battery", "camera") scores 0.85 so a more specific name wins ties.
    """
    best, best_name = 0.0, fact["attribute"]
    for name in attribute_names(fact):
        cov = phrase_coverage(name, claim_tokens)
        n_core = len([t for t in _core_tokens(name) if t not in OPTIONAL_MODIFIERS])
        if cov == 1.0 and n_core <= 1 and name.lower() != fact["attribute"].lower():
            cov = 0.85
        if cov > best:
            best, best_name = cov, name
    return best, best_name


# product components: a claim about one of these is never established by another's documents
COMPONENT_SUBJECTS = {"battery", "camera", "display", "memory", "processor", "connectivity", "design"}
