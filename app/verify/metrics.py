"""Evaluation metrics (kept dependency-light so tests can check them by hand)."""

from __future__ import annotations

from collections import Counter

import numpy as np

VERDICTS = ["supported", "contradicted", "misattributed", "unverifiable"]


def prf(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    out = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    present = [lab for lab in labels if out[lab]["support"] > 0]
    out["macro_f1"] = float(np.mean([out[lab]["f1"] for lab in present])) if present else 0.0
    out["accuracy"] = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    return out


def confusion(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    return {t: {p: sum(1 for a, b in zip(y_true, y_pred) if a == t and b == p) for p in labels} for t in labels}


def binary_detection(y_true: list[str], y_pred: list[str]) -> dict:
    """Hallucination detection: positive = anything other than 'supported'."""
    t = [y != "supported" for y in y_true]
    p = [y != "supported" for y in y_pred]
    tp = sum(a and b for a, b in zip(t, p))
    fp = sum((not a) and b for a, b in zip(t, p))
    fn = sum(a and (not b) for a, b in zip(t, p))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "positives": sum(t), "flagged": sum(p)}


def recall_by(groups: list[str], y_true: list[str], y_pred: list[str]) -> dict:
    out = {}
    for g in sorted(set(groups), key=str):
        idx = [i for i, x in enumerate(groups) if x == g]
        out[str(g)] = {"n": len(idx), "accuracy": sum(y_true[i] == y_pred[i] for i in idx) / len(idx)}
    return out


def retrieval_scores(ranked: list[list[str]], gold: list[list[str]], ks=(1, 3, 5)) -> dict:
    out = {f"recall@{k}": float(np.mean([any(g in r[:k] for g in gs) for r, gs in zip(ranked, gold)])) for k in ks}
    rr = []
    for r, gs in zip(ranked, gold):
        ranks = [r.index(g) + 1 for g in gs if g in r[:5]]
        rr.append(1.0 / min(ranks) if ranks else 0.0)
    out["mrr@5"] = float(np.mean(rr))
    out["n"] = len(ranked)
    return out


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (0.0, 0.0)
    means = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def expected_calibration_error(conf: list[float], correct: list[bool], bins: int = 10) -> dict:
    conf_a, corr_a = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf_a > lo) & (conf_a <= hi) if lo > 0 else (conf_a >= lo) & (conf_a <= hi)
        if mask.sum() == 0:
            continue
        acc, avg = corr_a[mask].mean(), conf_a[mask].mean()
        ece += mask.mean() * abs(acc - avg)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()), "confidence": float(avg), "accuracy": float(acc)})
    brier = float(np.mean((conf_a - corr_a) ** 2)) if len(conf_a) else 0.0
    return {"ece": float(ece), "brier": brier, "bins": table}


def label_counts(labels: list[str]) -> dict:
    return dict(Counter(labels))
