"""Calibrated confidence and trust scores.

confidence  P(the verdict is right), from the verifier's raw confidence through an isotonic map
            fitted on the dev split (stored in verifier_config.json, so the API uses the same map)
trust       P(the claim is true and correctly sourced): confidence for a supported claim,
            1 - confidence for any other verdict
response    mean claim trust, plus the share of claims that are hallucinated
"""

from __future__ import annotations

import numpy as np


class Calibrator:
    def __init__(self, xs: list[float] | None = None, ys: list[float] | None = None):
        self.xs = list(xs or [])
        self.ys = list(ys or [])

    @classmethod
    def fit(cls, conf: list[float], correct: list[bool]) -> "Calibrator":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(conf, np.asarray(correct, float))
        return cls([float(x) for x in iso.X_thresholds_], [float(y) for y in iso.y_thresholds_])

    def __call__(self, conf: float) -> float:
        if not self.xs:
            return float(conf)
        return float(np.interp(conf, self.xs, self.ys))

    def to_dict(self) -> dict:
        return {"xs": self.xs, "ys": self.ys}


def claim_trust(verdict: str, confidence: float) -> float:
    return confidence if verdict == "supported" else 1.0 - confidence


def response_summary(findings: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for f in findings:
        counts[f["verdict"]] = counts.get(f["verdict"], 0) + 1
    n = len(findings)
    hallucinated = sum(1 for f in findings if f["verdict"] != "supported")
    trust = float(np.mean([f["trust_score"] for f in findings])) if findings else None
    return {
        "claims": n,
        "verdict_counts": counts,
        "hallucinated_claims": hallucinated,
        "hallucination_rate": hallucinated / n if n else 0.0,
        "trust_score": round(trust, 3) if trust is not None else None,
        "risk_level": None if trust is None else ("low" if trust >= 0.8 and hallucinated == 0 else
                                                  "medium" if trust >= 0.6 else "high"),
    }
