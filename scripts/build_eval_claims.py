"""Build the labelled claim evaluation set (eval_claims) with dev/test splits.

Claim types (the four main types, plus two the corpus supports):
  correct        true claim                                   -> supported
  wrong_value    value swapped/perturbed or rule negated       -> contradicted
  misattributed  true content credited to the wrong source     -> misattributed
  fabricated     attribute/rule that is not in the KB          -> unverifiable
  outdated       restates a superseded revision                -> contradicted (hallucination_type outdated)
  out_of_scope   about another model (iPhone 17 Pro, 16, ...)  -> unverifiable

Sources: (1) Parameter/Value/Unit facts from the PDFs, (2) procedure steps, (3) hand-written
claims anchored on sentences of the procedure/policy corpus, (4) revision histories,
(5) "centered on" focus phrases of unstructured documents, (6) hand-written fabricated and
other-model claims.

Leakage controls
  * split by document family (PSP-IP17-BAT, INT-IP17-QAC, ...): no fact family is in both splits
  * dev and test use DIFFERENT phrasing templates
  * generated claims use the KB attribute names, not the verifier's synonym lexicon
  * thresholds/weights are tuned on dev only; test is run once for the report

Usage:  python scripts/build_eval_claims.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DATASET_ROOT  # noqa: E402
from app.kb.loader import build_knowledge_base  # noqa: E402
from app.kb.text_utils import canonical_unit, parse_number  # noqa: E402

OUT = ROOT / "experiments" / "verification" / "datasets" / "eval_claims.json"
SEED = 17

LABEL = {"correct": "supported", "wrong_value": "contradicted", "misattributed": "misattributed",
         "fabricated": "unverifiable", "outdated": "contradicted", "out_of_scope": "unverifiable"}

# how a source is named in a sentence
SOURCE_PHRASE = {
    "R&D": "the R&D team", "QA/QC": "the QA/QC department", "Testing": "the Testing department",
    "Design Engineering": "the Design Engineering team", "Industrial Engineering": "the Industrial Engineering team",
    "Manufacturing": "the Manufacturing department", "Packaging": "the Packaging department",
    "Procurement": "the Procurement team", "Compliance": "the Compliance department",
    "Logistics": "the Logistics department", "Policy Management": "the Policy Management office",
    "Approval Management": "the Approval Management board", "Apple": "Apple",
    "Certification & Test Labs": "the certification labs", "Component Suppliers": "the component suppliers",
    "Logistics Partners": "the logistics partners", "Regulatory Bodies": "the regulators",
    "Standards Organizations": "the standards organizations",
}

# plausible wrong values for non-numeric facts
TEXT_ALTERNATIVES = {
    "oled": "LCD", "lithium-ion": "solid-state", "aluminum alloy": "titanium", "glass composite": "ceramic",
    "ip68": "IP67", "a19": "A18", "lpddr5x": "LPDDR5", "pop": "a discrete package", "5g": "4G LTE",
    "wi-fi 7": "Wi-Fi 6E", "usb-c": "Lightning", "multi-band": "single-band", "4k": "8K", "f/1.6": "f/1.8",
    "6-core": "8-core", "5-core": "6-core", "16-core": "32-core", "2622 × 1206": "2556 × 1179",
    "quarterly": "monthly", "monthly": "weekly", "weekly": "monthly", "annual": "biennial",
    "fiber-based carton": "plastic clamshell", "air and sea": "rail only", "safety and emc": "thermal only",
    "electronic components": "mechanical components", "aql 1.0": "AQL 2.5", "aql 0.65": "AQL 1.5",
    "evt/dvt/pvt": "EVT only", "0 to 45": "-10 to 60", "±0.08": "±0.25", "±0.12": "±0.40",
}

# phrasing templates: {s}=subject phrase, {a}=attribute, {v}=value(+unit)
DEV_TEMPLATES = [
    "The iPhone 17 {s} {a} is {v}.",
    "For the iPhone 17 {s}, the {a} is {v}.",
    "The {a} recorded for the iPhone 17 {s} is {v}.",
]
TEST_TEMPLATES = [
    "Apple's iPhone 17 {s} has a {a} of {v}.",
    "In iPhone 17 {s} records, {a} comes to {v}.",
    "The iPhone 17's {s} {a} stands at {v}.",
]
MISATTR_TEMPLATES = {
    "dev": ["According to {src}, the iPhone 17 {s} {a} is {v}.", "{Src} reports that the iPhone 17 {s} {a} is {v}."],
    "test": ["As stated by {src}, the iPhone 17 {s} has a {a} of {v}.",
             "Per {src}, the {a} for the iPhone 17 {s} is {v}."],
}
STEP_TEMPLATES = {
    "dev": "In the {d}, step {n} is {v}.",
    "test": "The {o} step of the {d} is {v}.",
}
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}

# --- hand-written text-path claims -------------------------------------------------
# (anchor phrase that must occur in the gold evidence, correct claim, contradicted claim)
TEXT_PAIRS = [
    ("retest result does not erase the original failure",
     "A retest result does not erase the original test failure.",
     "A passing retest erases the original failure from the test record."),
    ("Retest is permitted only when the reason for retest is documented",
     "A retest is only permitted when the reason for the retest is documented.",
     "A retest may be run without documenting any reason for it."),
    ("Only an authorized role may approve an exception",
     "Only an authorized role may approve a policy exception.",
     "Any employee may approve an exception to the policy."),
    ("temporary exception must identify its scope, reason, owner, and closure condition",
     "A temporary exception must identify its scope, reason, owner and closure condition.",
     "A temporary exception does not need to identify an owner or a closure condition."),
    ("affected activity is placed on HOLD or escalated",
     "If a mandatory control cannot be demonstrated, the affected activity is placed on hold or escalated.",
     "If a mandatory control cannot be demonstrated, the activity simply continues as normal."),
    ("absence of evidence is recorded as an evidence gap",
     "Missing evidence is recorded as an evidence gap rather than assumed to mean successful execution.",
     "Missing evidence is assumed to mean the activity was executed successfully."),
    ("Supplier-provided evidence is attributed to its source",
     "Supplier-provided evidence is attributed to its source instead of being treated as an internal measurement.",
     "Supplier-provided evidence is treated as an internal measurement."),
    ("unapproved substitutions, conflicting requirements, or unresolved material status results in HOLD",
     "Unapproved substitutions or incomplete supplier evidence result in a hold or escalation.",
     "Unapproved substitutions are accepted without any hold or escalation."),
    ("A failure or unresolved question is not silently converted into acceptance",
     "An unresolved engineering question is not silently converted into acceptance.",
     "Unresolved engineering questions are converted into acceptance at closure."),
    ("Any change to the technical baseline must remain revision-controlled",
     "Any change to the technical baseline must remain revision-controlled.",
     "Changes to the technical baseline do not need revision control."),
    ("Record observed behavior separately from the tester's interpretation",
     "Testers record observed behavior separately from their own interpretation.",
     "Testers record only their interpretation, not the observed behavior."),
    ("repeated exception should trigger review of the underlying control",
     "A repeated exception should trigger a review of the underlying control.",
     "A repeated exception should become a permanent informal practice."),
    ("All mandatory checks must pass and required records must be complete before the process is marked PASS",
     "A department process is marked PASS only when all mandatory checks pass and required records are complete.",
     "A department process can be marked PASS even when required records are incomplete."),
    ("Every mandatory safety and functional test must pass",
     "Every mandatory battery safety and functional test must pass.",
     "A battery passes as long as most of its safety tests pass."),
    ("A display unit is marked PASS only when all mandatory display tests meet",
     "A display unit is marked PASS only when all mandatory display tests meet their acceptance thresholds.",
     "A display unit is marked PASS when at least half of the display tests pass."),
    ("before the interaction is marked COMPLETE",
     "An external interaction is marked COMPLETE only after all mandatory checks are done and evidence is recorded.",
     "An external interaction can be marked COMPLETE before the required evidence is recorded."),
    ("A single mandatory failure results in an overall FAIL",
     "For the processor, a single mandatory test failure results in an overall FAIL.",
     "For the processor, a single mandatory test failure still allows an overall PASS."),
    ("without data corruption or unrecoverable errors",
     "The memory subsystem passes only when all mandatory tests pass without data corruption or unrecoverable errors.",
     "The memory subsystem can pass despite unrecoverable errors."),
    ("A physical transfer does not by itself constitute release",
     "A physical transfer of material does not by itself constitute release.",
     "A physical transfer of material automatically counts as its release."),
    ("remains under controlled status until an authorized disposition is recorded",
     "A shipment with an unresolved damage observation stays under controlled status until an authorized disposition is recorded.",
     "A shipment with an unresolved damage observation is released immediately."),
    ("Unauthorized adjustment of a controlled process parameter is not a valid substitute for escalation",
     "Adjusting a controlled process parameter without authorization is not a valid substitute for escalation.",
     "Operators may adjust controlled process parameters without authorization instead of escalating."),
    ("stop the affected operation or place it on controlled status",
     "If an expected manufacturing condition is not met, the affected operation is stopped or placed on controlled status.",
     "If an expected manufacturing condition is not met, the operation continues and the issue is reviewed later."),
    ("Rework, hold, or release decisions must remain traceable to the initiating event",
     "Rework, hold and release decisions must remain traceable to the initiating event.",
     "Rework decisions do not need to be traceable to the initiating event."),
    ("A release decision must not be inferred from an incomplete inspection record",
     "A release decision must not be inferred from an incomplete inspection record.",
     "A release decision can be inferred from an incomplete inspection record."),
    ("escalated to the designated quality owner",
     "A mandatory failure or unresolved risk is escalated to the designated quality owner.",
     "A mandatory failure is closed by the operator without escalation."),
    ("Authorize disposal only after the retention condition is met",
     "Records may be disposed of only after the retention condition is met.",
     "Records may be disposed of before the retention condition is met."),
    ("Closure requires review of the response rather than merely recording that an action was assigned",
     "Closing a compliance gap requires reviewing the response, not just recording that an action was assigned.",
     "A compliance gap is closed as soon as an action has been assigned."),
    ("Evidence should remain attributable to its source",
     "Compliance evidence should remain attributable to its source.",
     "Compliance evidence does not need to be attributable to its source."),
    ("Competing explanations remain open until the available evidence supports a conclusion",
     "Competing failure explanations stay open until the evidence supports a conclusion.",
     "The first proposed failure explanation is accepted without supporting evidence."),
    ("Link the requirement to a verification method",
     "Each engineering requirement is linked to a verification method.",
     "Engineering requirements are not linked to any verification method."),
    ("A change to a supplier, process, requirement, purchase record, or material status is not treated as an informal update",
     "A change to a supplier or purchase record is not treated as an informal update.",
     "A change to a supplier record can be made as an informal update."),
    ("Conditional decisions must list each condition, its owner, and the evidence required to close it",
     "Conditional approvals must list each condition, its owner and the evidence needed to close it.",
     "Conditional approvals do not need to list the owner of each condition."),
    ("requires escalation before implementation",
     "A request that conflicts with an active revision requires escalation before implementation.",
     "A request that conflicts with an active revision can be implemented without escalation."),
    ("If the failure cannot be reproduced, the result is recorded as non-reproduced",
     "If a camera failure cannot be reproduced, the result is recorded as non-reproduced rather than converted into PASS.",
     "If a camera failure cannot be reproduced, the result is recorded as PASS."),
    ("Each handoff should identify who transferred the item, who received it",
     "Each logistics handoff should identify who transferred the item and who received it.",
     "Logistics handoffs do not record who received the item."),
    ("Verify that the containment boundary is effective",
     "During failure containment, the team verifies that the containment boundary is effective.",
     "Failure containment does not require verifying that the containment boundary is effective."),
]

REVISION_CLAIMS = [
    ("outdated", "Final release only requires a mandatory inspection.", "DOC-IP17-QA-REV-001"),
    ("outdated", "Before release, a mandatory inspection is the only requirement.", "DOC-IP17-QA-REV-001"),
    ("outdated", "An engineering change only needs a technical review before implementation.", "DOC-IP17-EC-REV-001"),
    ("outdated", "Only a technical review is required before an engineering change is implemented.", "DOC-IP17-EC-REV-001"),
    ("correct", "Final release requires both a mandatory inspection and mandatory functional-test evidence.",
     "DOC-IP17-QA-REV-001"),
    ("correct", "Before release, mandatory inspection and mandatory functional-test evidence are required.",
     "DOC-IP17-QA-REV-001"),
    ("correct", "Engineering changes need technical review, documented approval and mandatory validation evidence "
                "before implementation.", "DOC-IP17-EC-REV-001"),
    ("correct", "Implementing an engineering change requires a technical review, a documented approval and "
                "mandatory validation evidence.", "DOC-IP17-EC-REV-001"),
]

FABRICATED = [
    ("product_specs", "The iPhone 17 has a 5x optical zoom telephoto camera."),
    ("product_specs", "The iPhone 17 offers 256 GB of base storage."),
    ("product_specs", "The iPhone 17 supports satellite emergency SOS."),
    ("product_specs", "The iPhone 17 includes a LiDAR scanner."),
    ("product_specs", "The iPhone 17 has an under-display fingerprint sensor."),
    ("product_specs", "The iPhone 17 display has a 2,000,000:1 contrast ratio."),
    ("product_specs", "The iPhone 17 front camera supports Center Stage auto-framing."),
    ("product_specs", "The iPhone 17 uses a vapor chamber cooling system."),
    ("product_specs", "The iPhone 17 has dual stereo speakers with spatial audio."),
    ("product_specs", "The iPhone 17 has a dedicated Action button."),
    ("product_specs", "The iPhone 17 supports dual eSIM."),
    ("product_specs", "The iPhone 17 camera records Apple ProRes video."),
    ("product_specs", "The iPhone 17 processor includes a hardware ray-tracing unit."),
    ("product_specs", "The iPhone 17 is available in a 1 TB storage configuration."),
    ("product_specs", "The iPhone 17 has a second-generation Ultra Wideband chip."),
    ("product_specs", "The iPhone 17 battery has a 12-month warranty."),
    ("internal_departments", "The Packaging department uses recycled ocean plastic for all inserts."),
    ("internal_departments", "The QA/QC department audits every supplier on site twice a year."),
    ("internal_departments", "Manufacturing runs three shifts per day on the iPhone 17 line."),
    ("internal_departments", "The Compliance department publishes a monthly carbon emissions report."),
    ("internal_departments", "Procurement requires every supplier to hold a cybersecurity certification."),
    ("internal_departments", "The iPhone 17 assembly line employs 450 operators."),
    ("internal_departments", "Line workers receive 40 hours of safety training before joining the line."),
    ("internal_departments", "Industrial Engineering targets a 10% reduction in energy use per unit."),
    ("internal_departments", "Every warehouse pallet is tracked with an RFID tag."),
    ("internal_departments", "The supplier qualification procedure requires a two-week on-site audit."),
    ("internal_departments", "Information security policy requires passwords to be rotated every 30 days."),
    ("internal_departments", "Workplace safety policy requires steel-toe boots on the assembly floor."),
    ("external_bodies", "Apple requires a quarterly sustainability audit of the iPhone 17 line."),
    ("external_bodies", "The certification labs measured a SAR value of 1.2 W/kg for the iPhone 17."),
    ("external_bodies", "The logistics partners ship iPhone 17 units by rail from Zhengzhou to Europe."),
    ("external_bodies", "The regulators granted FCC approval for the iPhone 17 in March 2026."),
    ("external_bodies", "Component suppliers provide a three-year warranty on all parts."),
    ("external_bodies", "The standards organizations certified the line to ISO 14001."),
    ("external_bodies", "Apple pays suppliers within 30 days of invoice."),
    ("external_bodies", "The logistics partners guarantee two-day delivery to all US retail stores."),
]

OUT_OF_SCOPE = [
    "The iPhone 17 Pro has a 48 MP telephoto camera.",
    "The iPhone 17 Pro Max has a 4,685 mAh battery.",
    "The iPhone 16 has a 6.1-inch display.",
    "The iPhone 17 Air is 5.6 mm thick.",
    "The iPhone 17 Plus has a 6.7-inch display.",
    "The iPhone 15 uses the A16 chip.",
    "The Galaxy S25 uses a 6.2-inch OLED display.",
    "The iPhone 17 Pro uses a titanium frame.",
    "The iPhone 14 supports satellite emergency SOS.",
    "The iPhone 17 Pro Max supports 45 W wired charging.",
    "The Pixel 10 has a 4,970 mAh battery.",
    "The iPhone 13 mini weighs 141 grams.",
]


def family(doc_id: str) -> str:
    return "-".join(doc_id.split("-")[:3])


def fmt_number(x: float, decimals: int, thousands: bool) -> str:
    s = f"{x:,.{decimals}f}" if thousands else f"{x:.{decimals}f}"
    return s


def decimals_of(value: str) -> int:
    m = re.search(r"\.(\d+)", value)
    return len(m.group(1)) if m else 0


def value_text(fact: dict, value: str, rng: random.Random) -> str:
    unit = fact["unit"].strip()
    cu = canonical_unit(unit)
    if fact["value_is_number"]:
        num = parse_number(value)
        dec = decimals_of(value)
        txt = fmt_number(num, dec, num >= 1000 and rng.random() < 0.5)
        if cu == "%":
            return f"{txt}%"
        return f"{txt} {unit}" if cu else txt
    return value


def subject_phrase(fact: dict, doc: dict) -> str:
    dt = doc["document_type"]
    if fact["bucket"] == "product_specs":
        root = fact["topic"].split("_")[0]
        if "Specification" in dt:
            return root
        if re.search(r"Quality|Inspection", dt):
            return f"{root} inspection"
        if "Validation" in dt:
            return f"{root} validation"
        return f"{root} testing"
    topic = fact["topic"].replace("_", " ")
    return topic


def perturb(fact: dict, others: list[dict], rng: random.Random) -> str | None:
    """A wrong value: another subject's value for the same attribute, else a perturbation."""
    same_attr = [o for o in others if o["attribute"].lower() == fact["attribute"].lower()
                 and o["value_norm"] != fact["value_norm"] and o["unit_canonical"] == fact["unit_canonical"]]
    if fact["value_is_number"] and same_attr and rng.random() < 0.5:
        return rng.choice(same_attr)["value"]
    if fact["value_is_number"]:
        v = fact["value_num"]
        dec = decimals_of(fact["value"])
        for _ in range(20):
            if v == 0:
                new = rng.choice([1, 2, 3])
            elif dec == 0:
                step = max(1, round(abs(v) * rng.uniform(0.05, 0.3)))
                new = v + rng.choice([-1, 1]) * step
            else:
                new = round(v + rng.choice([-1, 1]) * rng.uniform(0.6, 2.5), dec)
            if new != v and new >= 0 and abs(new - v) > 0.5 * 10 ** (-dec):
                return fmt_number(new, dec, False)
        return None
    return TEXT_ALTERNATIVES.get(fact["value"].lower().strip())


def build() -> list[dict]:
    rng = random.Random(SEED)
    kb = build_knowledge_base(DATASET_ROOT)
    docs = kb.documents
    claims: list[dict] = []

    def add(text, ctype, split, bucket, gold_docs, gold_facts=(), group="", origin="", note=""):
        claims.append({
            "claim": text, "claim_type": ctype, "label": LABEL[ctype],
            "hallucination_type": None if ctype == "correct" else ctype,
            "gold_bucket": bucket, "gold_document_ids": sorted(set(gold_docs)),
            "gold_fact_ids": list(gold_facts), "split": split, "group": group, "origin": origin, "note": note,
        })

    # ---- family split ---------------------------------------------------------------
    fams = sorted({family(d) for d in docs})
    rng.shuffle(fams)
    fam_split = {f: ("test" if i % 2 else "dev") for i, f in enumerate(fams)}

    # ---- (1) parameter facts ----------------------------------------------------------
    spec = [f for f in kb.facts if f["kind"] == "spec" and f["origin"] == "pdf"]
    by_doc_value = defaultdict(set)
    for f in kb.facts:
        by_doc_value[(f["attribute"].lower(), f["value_norm"])].add(f["source_entity"])
    rot = 0
    for f in spec:
        doc = docs[f["document_id"]]
        split = fam_split[family(f["document_id"])]
        templates = DEV_TEMPLATES if split == "dev" else TEST_TEMPLATES
        s = subject_phrase(f, doc)
        a = f["attribute"].lower() if not f["attribute"].isupper() else f["attribute"]
        ctype = ["correct", "wrong_value", "correct", "misattributed", "wrong_value"][rot % 5]
        rot += 1
        if ctype == "wrong_value":
            wrong = perturb(f, spec, rng)
            if wrong is None:
                ctype = "correct"
            else:
                v = value_text(f, wrong, rng)
                add(rng.choice(templates).format(s=s, a=a, v=v), ctype, split, f["bucket"], [f["document_id"]],
                    [f["fact_id"]], family(f["document_id"]), "fact", f"KB value: {f['value']} {f['unit']}")
                continue
        v = value_text(f, f["value"], rng)
        if ctype == "misattributed":
            holders = by_doc_value[(f["attribute"].lower(), f["value_norm"])]
            wrong_src = [x for x in SOURCE_PHRASE if x not in holders and x != f["source_entity"]]
            src = rng.choice(wrong_src)
            t = rng.choice(MISATTR_TEMPLATES[split])
            text = t.format(src=SOURCE_PHRASE[src], Src=SOURCE_PHRASE[src][0].upper() + SOURCE_PHRASE[src][1:],
                            s=s, a=a, v=v)
            add(text, ctype, split, f["bucket"], [f["document_id"]], [f["fact_id"]], family(f["document_id"]),
                "fact", f"true source: {f['source_entity']}; credited: {src}")
            continue
        add(rng.choice(templates).format(s=s, a=a, v=v), "correct", split, f["bucket"], [f["document_id"]],
            [f["fact_id"]], family(f["document_id"]), "fact")

    # ---- (2) procedure steps (one document per distinct document type) ----------------------
    seen_types = set()
    for f in kb.facts:
        if f["kind"] != "step":
            continue
        doc = docs[f["document_id"]]
        key = (doc["document_type"], f["attribute"])
        if doc["document_type"] in seen_types and f["attribute"] != "Step 1":
            pass
        if key in seen_types:
            continue
        seen_types.add(key)
        n = int(parse_number(f["attribute"]))
        if n not in (1, 3, 5):
            continue
        split = fam_split[family(f["document_id"])]
        siblings = [g for g in kb.facts if g["document_id"] == f["document_id"] and g["kind"] == "step"
                    and g["value"] != f["value"]]
        correct = (n + len(seen_types)) % 2 == 0
        value = f["value"] if correct else rng.choice(siblings)["value"]
        dname = doc["document_type"]
        text = STEP_TEMPLATES[split].format(d=dname, n=n, o=ORD[n], v=value.lower())
        add(text, "correct" if correct else "wrong_value", split, f["bucket"], [f["document_id"]], [f["fact_id"]],
            family(f["document_id"]), "step", f"KB step {n}: {f['value']}")

    # ---- (3) text-path claims ---------------------------------------------------------------
    for i, (anchor, good, bad) in enumerate(TEXT_PAIRS):
        gold = [p for p in kb.passages if anchor.lower() in p["text"].lower()]
        assert gold, anchor
        gdocs = sorted({p["document_id"] for p in gold})
        gsrc = {p["source_entity"] for p in gold}
        bucket = Counter(p["bucket"] for p in gold).most_common(1)[0][0]
        split = "dev" if i % 2 == 0 else "test"
        add(good, "correct", split, bucket, gdocs, group=f"text:{i}", origin="text")
        add(bad, "wrong_value", split, bucket, gdocs, group=f"text:{i}", origin="text", note=f"anchor: {anchor}")
        if i % 2 == 0 or i % 3 == 0:
            wrong_src = [x for x in SOURCE_PHRASE if x not in gsrc and SOURCE_PHRASE[x].startswith("the ")
                         and x not in {"Policy Management", "Approval Management"}]
            src = rng.choice(wrong_src)
            body = good[0].lower() + good[1:]
            add(f"According to {SOURCE_PHRASE[src]}, {body}", "misattributed", split, bucket, gdocs,
                group=f"text:{i}", origin="text", note=f"true sources: {sorted(gsrc)}")

    # ---- (4) revisions ------------------------------------------------------------------------
    for i, (ctype, text, doc_id) in enumerate(REVISION_CLAIMS):
        add(text, ctype, "dev" if i % 2 == 0 else "test", docs[doc_id]["bucket"], [doc_id], group=f"rev:{doc_id}",
            origin="revision")

    # ---- (5) focus phrases of unstructured documents ------------------------------------------------
    focus = {}
    for p in kb.passages:
        m = re.search(r"centered on ([^.]+)\.", p["text"])
        if m and p["kind"] == "prose":
            focus[p["document_id"]] = m.group(1).strip()
    ids = sorted(focus)
    rng.shuffle(ids)
    for k, d in enumerate(ids[:48]):
        doc = docs[d]
        split = fam_split[family(d)]
        same_type = [x for x in ids if x != d and focus[x] != focus[d]]
        dt = doc["document_type"]
        if k % 2 == 0:
            add(f"The {dt} is centered on {focus[d]}.", "correct", split, doc["bucket"], [d], group=family(d),
                origin="focus")
        else:
            other = rng.choice(same_type)
            add(f"The {dt} is centered on {focus[other]}.", "wrong_value", split, doc["bucket"], [d],
                group=family(d), origin="focus", note=f"true focus: {focus[d]}")

    # ---- (6) fabricated and other models ------------------------------------------------------------
    for i, (bucket, text) in enumerate(FABRICATED):
        add(text, "fabricated", "dev" if i % 2 == 0 else "test", bucket, [], group=f"fab:{i}", origin="fabricated")
    for i, text in enumerate(OUT_OF_SCOPE):
        add(text, "out_of_scope", "dev" if i % 2 == 0 else "test", "product_specs", [], group=f"oos:{i}",
            origin="out_of_scope")

    # dedupe and number
    seen, out = set(), []
    for c in claims:
        if c["claim"] in seen:
            continue
        seen.add(c["claim"])
        c["claim_id"] = f"EC{len(out) + 1:04d}"
        out.append(c)
    return out


def main() -> None:
    claims = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(claims, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(claims)} claims -> {OUT.relative_to(ROOT)}")
    for split in ("dev", "test"):
        sub = [c for c in claims if c["split"] == split]
        print(f"  {split}: {len(sub)}  types={dict(Counter(c['claim_type'] for c in sub))}")
    print("  origins:", dict(Counter(c["origin"] for c in claims)))
    print("  buckets:", dict(Counter(c["gold_bucket"] for c in claims)))
    fams = defaultdict(set)
    for c in claims:
        if c["origin"] in {"fact", "step", "focus"}:
            fams[c["group"]].add(c["split"])
    leaks = [f for f, s in fams.items() if len(s) > 1]
    print(f"  families in both splits: {len(leaks)}")


if __name__ == "__main__":
    main()
