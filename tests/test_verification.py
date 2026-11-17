"""Unit tests for the verifier's deterministic parts (no model downloads needed).

The knowledge-base tests use the real dataset and are skipped when DATASET_ROOT is not set up.
"""

import pytest

from app.config import DATASET_ROOT
from app.kb.sources import asserted_document_ids, asserted_sources, strip_attribution
from app.kb.text_utils import canonical_unit, numbers_match, parse_number
from app.verify import metrics as M
from app.verify.claims import extract_claims
from app.verify.concepts import OTHER_MODELS_RE

needs_data = pytest.mark.skipif(not (DATASET_ROOT / "product_specs").exists(), reason="dataset not available")


# ---------------------------------------------------------------- numbers and units
@pytest.mark.parametrize("claim,kb,dec,ok", [
    (97.8, 97.8, 1, True),
    (98, 97.8, 0, True),        # rounded restatement
    (97, 97.8, 0, False),       # battery 97.8 is not "97"
    (96.7, 96.67, 1, True),
    (3500, 3600, 0, False),
    (1000, 1000, 0, True),
    (4, 4.1, 0, True),
    (4.0, 4.1, 1, False),
])
def test_numbers_match(claim, kb, dec, ok):
    assert numbers_match(claim, kb, dec) is ok


def test_units_and_numbers():
    assert canonical_unit("Milliampere-hours") == "mah"
    assert canonical_unit("-inch") == "inch"
    assert canonical_unit("synthetic label") == ""
    assert parse_number("1,200 units/day") == 1200
    assert parse_number("6-core") == 6
    assert parse_number("f/1.6") == 1.6


# ---------------------------------------------------------------- attribution
@pytest.mark.parametrize("text,expected", [
    ("According to the QA/QC department, 978 units passed.", ["QA/QC"]),
    ("The Packaging department reported that 984 displays passed.", ["Packaging"]),
    ("For the iPhone 17 logistics, the on-time rate is 97.4%.", []),          # topic word, not a source
    ("The iPhone 17 quality assurance pass rate is 98.2%.", []),
    ("Testing temperature range is 0 to 45 C.", []),
    ("As stated by the certification labs, the pass rate is 95%.", ["Certification & Test Labs"]),
    ("Apple sets a 98% incoming quality target.", ["Apple"]),
])
def test_asserted_sources(text, expected):
    assert asserted_sources(text) == expected


def test_strip_attribution_keeps_the_content():
    assert strip_attribution("According to the QA/QC department, the battery pass rate is 97.8%.") == \
        "The battery pass rate is 97.8%."
    assert asserted_document_ids("Pass rate was 95% (EXT-IP17-LAB-002).") == ["EXT-IP17-LAB-002"]


def test_other_models_detected_but_not_product_words():
    assert OTHER_MODELS_RE.search("The iPhone 17 Pro has a telephoto camera")
    assert OTHER_MODELS_RE.search("The iPhone 16 has a 6.1-inch display")
    assert not OTHER_MODELS_RE.search("The iPhone 17 product development yield is 95%")


# ---------------------------------------------------------------- claim extraction
def test_claims_split_at_values_and_keep_attribution():
    text = ("Sure! The iPhone 17 has a 6.3-inch OLED display with a 120 Hz refresh rate. "
            "According to the QA/QC department, 1,000 units were inspected and 978 passed. Let me know!")
    claims = extract_claims(text)
    texts = [c.text for c in claims]
    assert len(claims) == 4
    assert "120 Hz" in texts[1] and "iPhone 17" in texts[1]
    assert claims[3].asserted_sources == ["QA/QC"]


def test_ranges_and_dimensions_stay_together():
    claims = extract_claims("The resolution is 2622 x 1206 pixels. The temperature range is 0 to 45 °C.")
    assert [c.text for c in claims] == ["The resolution is 2622 x 1206 pixels.", "The temperature range is 0 to 45 °C."]


@pytest.mark.parametrize("text,expected", [
    # clause joined by "and <verb>" keeps its subject
    ("The iPhone 17 comes in 4 colors and is backed by a two-year warranty.",
     ["The iPhone 17 comes in 4 colors.", "The iPhone 17 is backed by a two-year warranty."]),
    # a bare second number inherits the counted noun
    ("1,000 batteries were inspected and 978 passed.", ["1,000 batteries were inspected.", "978 batteries passed."]),
    ("The camera inspection covered 800 units, of which 776 passed.",
     ["The camera inspection covered 800 units.", "776 units passed."]),
    # values joined by "rated at"
    ("The battery is 3,600 mAh rated at 3.87 V.", ["The battery is 3,600 mAh.", "The battery is 3.87 V."]),
    # a determiner-led clause with its own verb is a separate claim
    ("Only an authorized role may approve an exception, and a repeated exception should trigger a review.",
     ["Only an authorized role may approve an exception.", "A repeated exception should trigger a review."]),
])
def test_claim_splitting_patterns(text, expected):
    got = [c.text for c in extract_claims(text)]
    assert [g.lower() for g in got] == [e.lower() for e in expected]


@needs_data
def test_descriptor_split_with_kb_vocabulary():
    from app.kb.loader import build_knowledge_base
    from app.verify.claims import KBVocabulary

    vocab = KBVocabulary(build_knowledge_base(DATASET_ROOT).facts)
    got = [c.text for c in extract_claims("The iPhone 17 ships with 12 GB of LPDDR5X RAM.", vocab=vocab)]
    assert got == ["The iPhone 17 ships with 12 GB of RAM.", "The iPhone 17 ships with LPDDR5X RAM."]
    # a condition is not split off as a claim of its own
    got = [c.text for c in extract_claims("When a test fails, the failed run is recorded with its configuration.",
                                          vocab=vocab)]
    assert len(got) == 1


@needs_data
def test_retrieval_router_recognises_external_bodies():
    from app.kb.loader import build_knowledge_base
    from app.retrieval.store import LocalStore
    from app.verify.domain import RetrievalRouter

    router = RetrievalRouter(LocalStore(build_knowledge_base(DATASET_ROOT), embedder=None))
    assert router.predict(["The logistics partners recorded a 97.4% on-time rate."]) == ["external_bodies"]
    assert router.predict(["The battery nominal capacity is 3600 mAh."]) == ["product_specs"]
    assert router.predict(["Only an authorized role may approve a policy exception."]) == ["internal_departments"]


# ---------------------------------------------------------------- metrics
def test_metrics_by_hand():
    gold = ["supported", "contradicted", "contradicted", "unverifiable"]
    pred = ["supported", "contradicted", "supported", "contradicted"]
    r = M.prf(gold, pred, M.VERDICTS)
    assert r["accuracy"] == 0.5
    assert r["contradicted"]["precision"] == 0.5 and r["contradicted"]["recall"] == 0.5
    d = M.binary_detection(gold, pred)
    assert d["precision"] == 1.0 and d["recall"] == 2 / 3   # 2 flagged, both truly hallucinated; 3 positives
    ret = M.retrieval_scores([["a", "b"], ["c", "d"]], [["b"], ["x"]])
    assert ret["recall@1"] == 0 and ret["recall@3"] == 0.5 and ret["mrr@5"] == 0.25


# ---------------------------------------------------------------- fact path on the real KB


@pytest.fixture(scope="module")
def verifier():
    from app.kb.loader import build_knowledge_base
    from app.retrieval.store import LocalStore
    from app.verify.engine import Verifier, VerifierConfig

    kb = build_knowledge_base(DATASET_ROOT)
    return Verifier(LocalStore(kb, embedder=None), nli=None, classifier=None,
                    config=VerifierConfig(retrieval="keyword"))


def _verdict(verifier, text):
    return verifier.verify(extract_claims(text)[0])


@needs_data
@pytest.mark.parametrize("text,verdict", [
    ("The battery capacity is 3600 mAh.", "supported"),
    ("The battery capacity is 4000 mAh.", "contradicted"),
    ("The battery pass rate was 97%.", "contradicted"),          # 97.8% for the battery...
    ("The camera inspection pass rate was 97%.", "supported"),   # ...97.0% for the camera
    ("The iPhone 17 has a 6.1-inch OLED display.", "contradicted"),  # partially correct
    ("It weighs 0.182 kg.", "supported"),                         # unit conversion
    ("The iPhone 17 does not support NFC.", "contradicted"),
    ("It supports Bluetooth 5.3 and Wi-Fi 7.", "contradicted"),
    ("The first step of the QA/QC procedure is input/document verification.", "supported"),
    ("According to the Packaging department, 978 batteries passed inspection.", "misattributed"),
    ("The iPhone 17 Pro has a 48 MP telephoto camera.", "unverifiable"),
    # regressions from the second round of dev error analysis
    ("On the back there is a 12 MP ultra-wide.", "supported"),           # shared unit, best word match
    ("The front camera is 12 MP.", "contradicted"),                     # shared unit must not pick ultra-wide
    ("The iPhone 17 ships with LPDDR5X RAM.", "supported"),             # value ending in "x"
    ("The display inspection was carried out at 22 °C.", "supported"),  # unit-incompatible text value ignored
    ("Design reviews are held monthly.", "contradicted"),               # specific attribute beats "review cycle"
    ("Standards audits happen every quarter.", "contradicted"),         # frequency compared as a category
    ("Compliance reviews take place quarterly.", "supported"),
    ("Records must be kept for 7 years.", "supported"),
])
def test_fact_path_verdicts(verifier, text, verdict):
    assert _verdict(verifier, text)["verdict"] == verdict


@needs_data
def test_contradiction_carries_a_correction(verifier):
    r = _verdict(verifier, "The iPhone 17 has 2000 nits peak brightness.")
    assert r["verdict"] == "contradicted"
    assert "1800" in r["suggested_correction"] and "PSP-IP17-DSP-001" in r["suggested_correction"]
