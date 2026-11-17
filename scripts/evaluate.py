"""Evaluate retrieval, domain routing, claim verification, calibration and claim extraction.

  python scripts/evaluate.py --stage dev     choose embedding model + domain classifier, tune thresholds
                                             (coordinate descent on dev macro-F1), fit calibration;
                                             writes experiments/verification/verifier_config.json
  python scripts/evaluate.py --stage test    frozen config, run ONCE on the test split + the natural
                                             (hand-written) responses; ablations and baselines

Results go to experiments/verification/results/<stage>_<timestamp>.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DATASET_ROOT, NLI_MODEL_NAME, VERIFIER_CONFIG  # noqa: E402
from app.kb.loader import build_knowledge_base  # noqa: E402
from app.kb.sources import asserted_document_ids, asserted_sources, strip_attribution  # noqa: E402
from app.kb.text_utils import content_tokens, tokens  # noqa: E402
from app.retrieval.embedder import get_embedder  # noqa: E402
from app.retrieval.store import LocalStore  # noqa: E402
from app.verify import metrics as M  # noqa: E402
from app.verify.claims import Claim, extract_claims  # noqa: E402
from app.verify.domain import ROUTER_KINDS, build_classifier  # noqa: E402
from app.verify.engine import Verifier, VerifierConfig  # noqa: E402
from app.verify.nli import get_nli  # noqa: E402
from app.verify.pipeline import Pipeline  # noqa: E402
from app.verify.trust import Calibrator  # noqa: E402

DATA = ROOT / "experiments" / "verification" / "datasets"
RESULTS = ROOT / "experiments" / "verification" / "results"
MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"]
BUCKETS = ["product_specs", "internal_departments", "external_bodies"]

# coordinate-descent search space (dev only)
GRID = {
    "nli_entail": [0.5, 0.6, 0.7, 0.8, 0.9],
    "nli_contra": [0.5, 0.6, 0.7, 0.8, 0.9],
    "keyterm_min": [0.3, 0.4, 0.5, 0.6, 0.7],
    "min_attr_cov": [0.75, 0.85, 1.0],
    "tie_margin": [0.1, 0.25, 0.5],
    "top_k": [4, 6, 8, 10],
    "textual_nli": [0.5, 0.7, 0.9],
}


def to_claim(c: dict, i: int) -> Claim:
    return Claim(claim_id=c.get("claim_id", f"c{i}"), text=c["claim"], sentence=c["claim"], sentence_index=0,
                 asserted_sources=asserted_sources(c["claim"]), asserted_document_ids=asserted_document_ids(c["claim"]))


# --------------------------------------------------------------------------- retrieval
def rank_documents(verifier: Verifier, store: LocalStore, claim: Claim, method: str, k: int = 10) -> list[str]:
    core = strip_attribution(claim.text) or claim.text

    def uniq(ids):
        out = []
        for d in ids:
            if d not in out:
                out.append(d)
        return out[:k]

    def lookup_docs(strict: bool):
        cands = verifier._candidates(claim, core)
        if strict:
            cands = [c for c in cands if c.attr >= verifier.cfg.min_attr_cov and c.subj_rel >= 0]
        cands.sort(key=lambda c: -(2 * c.attr + c.subj_rel + 0.5 * c.scope_overlap))
        return [c.fact["document_id"] for c in cands]

    if method == "lookup":
        return uniq(lookup_docs(False))
    if method == "keyword":
        return uniq(p["document_id"] for p, _ in store.keyword_search(core, 40))
    if method == "vector":
        return uniq(p["document_id"] for p, _ in store.vector_search(core, 40))
    if method == "hybrid":
        return uniq(p["document_id"] for p, _ in store.hybrid_search(core, 40))
    if method == "concept+hybrid":
        return uniq(lookup_docs(True) + [p["document_id"] for p, _ in store.hybrid_search(core, 40)])
    raise ValueError(method)


def eval_retrieval(verifier, store, claims: list[dict]) -> dict:
    rows = [c for c in claims if c["gold_document_ids"]]
    out = {}
    for method in ["lookup", "keyword", "vector", "hybrid", "concept+hybrid"]:
        ranked = [rank_documents(verifier, store, to_claim(c, i), method) for i, c in enumerate(rows)]
        gold = [c["gold_document_ids"] for c in rows]
        res = M.retrieval_scores(ranked, gold)
        hits = [float(any(g in r[:5] for g in gs)) for r, gs in zip(ranked, gold)]
        res["recall@5_ci95"] = M.bootstrap_ci(hits)
        by_origin = {}
        for origin in sorted({c["origin"] for c in rows}):
            idx = [i for i, c in enumerate(rows) if c["origin"] == origin]
            by_origin[origin] = M.retrieval_scores([ranked[i] for i in idx], [gold[i] for i in idx])["recall@5"]
        res["recall@5_by_origin"] = by_origin
        out[method] = res
    return out


# --------------------------------------------------------------------------- domain
def eval_domain(kb, embedder, claims: list[dict], store=None) -> dict:
    rows = [c for c in claims if c["gold_bucket"] in BUCKETS]
    out = {}
    for kind in ROUTER_KINDS:
        clf = build_classifier(kb, kind, embedder, store)
        texts = [strip_attribution(c["claim"]) or c["claim"] for c in rows]
        pred = clf.predict(texts)
        gold = [c["gold_bucket"] for c in rows]
        r = M.prf(gold, pred, BUCKETS)
        out[kind] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     "per_class": {b: r[b] for b in BUCKETS}, "confusion": M.confusion(gold, pred, BUCKETS),
                     "n": len(rows)}
    return out


# --------------------------------------------------------------------------- verification
def run_verifier(verifier: Verifier, claims: list[dict], sim_threshold: float | None = None) -> list[dict]:
    out = []
    for i, c in enumerate(claims):
        r = verifier.verify(to_claim(c, i))
        if sim_threshold is not None:   # similarity-only baseline
            r["verdict"] = "supported" if r.get("similarity_only", 0) >= sim_threshold else "unverifiable"
        out.append(r)
    return out


def score(claims: list[dict], results: list[dict]) -> dict:
    gold = [c["label"] for c in claims]
    pred = [r["verdict"] for r in results]
    r = M.prf(gold, pred, M.VERDICTS)
    types = [c["claim_type"] for c in claims]
    # domain shown to the user: bucket of the best evidence (classifier prediction when none)
    dom_idx = [i for i, c in enumerate(claims) if c["gold_bucket"] in BUCKETS and results[i].get("domain")]
    dom = M.prf([claims[i]["gold_bucket"] for i in dom_idx], [results[i]["domain"] for i in dom_idx], BUCKETS)
    return {
        "domain_final": {"n": len(dom_idx), "accuracy": dom["accuracy"], "macro_f1": dom["macro_f1"]},
        "n": len(claims), "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
        "per_class": {v: r[v] for v in M.VERDICTS},
        "detection": M.binary_detection(gold, pred),
        "accuracy_by_claim_type": M.recall_by(types, gold, pred),
        "accuracy_by_origin": M.recall_by([c["origin"] for c in claims], gold, pred),
        "confusion": M.confusion(gold, pred, M.VERDICTS),
        "outdated_typed": sum(1 for c, x in zip(claims, results) if c["claim_type"] == "outdated"
                              and x.get("hallucination_type") == "outdated"),
    }


def tune(verifier: Verifier, claims: list[dict], log) -> VerifierConfig:
    best_cfg = verifier.cfg
    verifier.cfg = best_cfg
    best = score(claims, run_verifier(verifier, claims))["macro_f1"]
    log(f"  start macro-F1 {best:.4f}")
    for sweep in range(2):
        improved = False
        for param, values in GRID.items():
            for v in values:
                if getattr(best_cfg, param) == v:
                    continue
                cand = replace(best_cfg, **{param: v})
                verifier.cfg = cand
                f1 = score(claims, run_verifier(verifier, claims))["macro_f1"]
                if f1 > best + 1e-9:
                    best, best_cfg, improved = f1, cand, True
                    log(f"  sweep {sweep}: {param}={v} -> macro-F1 {f1:.4f}")
        if not improved:
            break
    verifier.cfg = best_cfg
    return best_cfg


def tune_similarity_threshold(verifier, claims) -> float:
    best, best_t = -1, 0.5
    results = run_verifier(verifier, claims)
    sims = [r.get("similarity_only", 0) for r in results]
    for t in [x / 100 for x in range(30, 96, 2)]:
        pred = ["supported" if s >= t else "unverifiable" for s in sims]
        f1 = M.prf([c["label"] for c in claims], pred, M.VERDICTS)["macro_f1"]
        if f1 > best:
            best, best_t = f1, t
    return best_t


ABLATIONS = {
    # name: overrides on the tuned configuration
    "B1 vector similarity only (no NLI)": dict(use_lookup=False, use_nli=False, retrieval="vector",
                                               use_attribution=False, use_router=False),
    "B2 vector + NLI": dict(use_lookup=False, retrieval="vector", use_keyterm_guard=False, use_revision=False,
                            use_attribution=False, use_router=False),
    "B3 vector + NLI + misattribution": dict(use_lookup=False, retrieval="vector", use_keyterm_guard=False,
                                             use_revision=False, use_router=False),
    "B4 keyword (BM25) + NLI + misattribution": dict(use_lookup=False, retrieval="keyword", use_keyterm_guard=False,
                                                     use_revision=False, use_router=False),
    "B5 hybrid + NLI + misattribution": dict(use_lookup=False, retrieval="hybrid", use_keyterm_guard=False,
                                             use_revision=False, use_router=False),
    "B6 hybrid + NLI + guards (no lookup)": dict(use_lookup=False),
    "Full: lookup + concepts + value rules + hybrid + NLI + guards + attribution": dict(),
    "Full - subject consistency": dict(use_subject=False),
    "Full - router": dict(use_router=False),
    "Full - key-term guard": dict(use_keyterm_guard=False),
    "Full - revision check": dict(use_revision=False),
    "Full - misattribution check": dict(use_attribution=False),
    "Full, keyword retrieval only": dict(retrieval="keyword"),
    "Full, vector retrieval only": dict(retrieval="vector"),
}


# --------------------------------------------------------------------------- natural responses
def match_claims(pred: list[str], gold: list[str]) -> list[tuple[int, int]]:
    """Greedy one-to-one matching on content-token overlap (numbers count double)."""
    def sim(a, b):
        ta, tb = set(tokens(a)), set(tokens(b))
        na = {t for t in ta if t[0].isdigit()}
        nb = {t for t in tb if t[0].isdigit()}
        if na and nb and not (na & nb):
            return 0.0
        inter = len(ta & tb) + len(na & nb)
        return inter / max(1, len(ta | tb))
    pairs = sorted(((sim(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, out = set(), set(), []
    for s, i, j in pairs:
        if s < 0.3 or i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j))
    return out


def eval_natural(pipeline: Pipeline, name: str = "natural_responses") -> dict:
    responses = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    n_pred = n_gold = n_match = 0
    gold_labels, pred_labels, types = [], [], []
    resp_true, resp_pred = [], []
    errors = []
    for r in responses:
        res = pipeline.validate(r["response"], r["prompt"])
        pred_texts = [f["claim"] for f in res["findings"]]
        gold_texts = [g["text"] for g in r["claims"]]
        pairs = match_claims(pred_texts, gold_texts)
        n_pred += len(pred_texts)
        n_gold += len(gold_texts)
        n_match += len(pairs)
        matched = {j: i for i, j in pairs}
        for j, g in enumerate(r["claims"]):
            p = res["findings"][matched[j]]["verdict"] if j in matched else "missed"
            gold_labels.append(g["label"])
            pred_labels.append(p)
            types.append(g["type"] or "correct")
            if p != g["label"]:
                errors.append({"response": r["response_id"], "gold_claim": g["text"], "gold": g["label"],
                               "predicted": p, "predicted_claim": res["findings"][matched[j]]["claim"]
                               if j in matched else None,
                               "explanation": res["findings"][matched[j]]["explanation"] if j in matched else None})
        resp_true.append(any(g["label"] != "supported" for g in r["claims"]))
        resp_pred.append(any(f["verdict"] != "supported" for f in res["findings"]))
    prec, rec = n_match / max(1, n_pred), n_match / max(1, n_gold)
    v = M.prf(gold_labels, pred_labels, M.VERDICTS)
    tp = sum(a and b for a, b in zip(resp_true, resp_pred))
    fp = sum((not a) and b for a, b in zip(resp_true, resp_pred))
    fn = sum(a and not b for a, b in zip(resp_true, resp_pred))
    return {
        "set": name,
        "responses": len(responses),
        "extraction": {"predicted": n_pred, "gold": n_gold, "matched": n_match, "precision": prec, "recall": rec,
                       "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0},
        "verification_end_to_end": {"n": len(gold_labels), "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
                                    "per_class": {k: v[k] for k in M.VERDICTS},
                                    "detection": M.binary_detection(gold_labels, pred_labels),
                                    "accuracy_by_type": M.recall_by(types, gold_labels, pred_labels),
                                    "missed_claims": pred_labels.count("missed")},
        "response_level_detection": {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                                     "responses_with_hallucination": sum(resp_true)},
        "errors": errors,
    }


# --------------------------------------------------------------------------- report
def fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def markdown(report: dict) -> str:
    L = [f"# Verification evaluation: {report['stage']} ({report['timestamp']})", ""]
    if report.get("label"):
        L += [f"**{report['label']}**", ""]
    L += [f"Embedding model: `{report['embedding_model']}` | NLI: `{report['nli_model']}` | "
          f"domain classifier: `{report['domain_classifier']}`", ""]
    if "model_selection" in report:
        L += ["## Embedding model selection (dev)", "", "| model | retrieval R@5 (hybrid) | MRR@5 | verification macro-F1 |",
              "|---|---|---|---|"]
        for m, r in report["model_selection"].items():
            L.append(f"| {m} | {fmt(r['hybrid_recall@5'])} | {fmt(r['hybrid_mrr@5'])} | {fmt(r['macro_f1'])} |")
        L.append("")
    L += ["## Retrieval (document level, claims with gold evidence)", "",
          "| method | R@1 | R@3 | R@5 [95% CI] | MRR@5 |", "|---|---|---|---|---|"]
    for m, r in report["retrieval"].items():
        ci = r["recall@5_ci95"]
        L.append(f"| {m} | {fmt(r['recall@1'])} | {fmt(r['recall@3'])} | {fmt(r['recall@5'])} "
                 f"[{ci[0]:.2f}-{ci[1]:.2f}] | {fmt(r['mrr@5'])} |")
    L += ["", "Recall@5 by claim origin:", "", "| method | " + " | ".join(
        sorted(next(iter(report["retrieval"].values()))["recall@5_by_origin"])) + " |",
          "|---|" + "---|" * len(next(iter(report["retrieval"].values()))["recall@5_by_origin"])]
    for m, r in report["retrieval"].items():
        L.append(f"| {m} | " + " | ".join(fmt(r["recall@5_by_origin"][o]) for o in sorted(r["recall@5_by_origin"])) + " |")
    L += ["", "## Domain classification", "", "| classifier | accuracy | macro-F1 | n |", "|---|---|---|---|"]
    for k, r in report["domain"].items():
        L.append(f"| {k} (claim text only) | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} | {r['n']} |")
    full_name = next(k for k in report["ablations"] if k.startswith("Full:"))
    df = report["ablations"][full_name].get("domain_final")
    if df:
        L.append(f"| full system (bucket of the evidence found; shown in the dashboard) | {fmt(df['accuracy'])} | "
                 f"{fmt(df['macro_f1'])} | {df['n']} |")
    L += ["", "## Verification: ablations and baselines", "",
          "| configuration | accuracy | macro-F1 | detection P | detection R | detection F1 |", "|---|---|---|---|---|---|"]
    for name, r in report["ablations"].items():
        d = r["detection"]
        L.append(f"| {name} | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} | {fmt(d['precision'])} | "
                 f"{fmt(d['recall'])} | {fmt(d['f1'])} |")
    full = report["ablations"][next(k for k in report["ablations"] if k.startswith("Full:"))]
    L += ["", "### Full system: per class", "", "| verdict | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for v in M.VERDICTS:
        p = full["per_class"][v]
        L.append(f"| {v} | {fmt(p['precision'])} | {fmt(p['recall'])} | {fmt(p['f1'])} | {p['support']} |")
    L += ["", "Accuracy by claim type:", "", "| type | n | accuracy |", "|---|---|---|"]
    for t, r in full["accuracy_by_claim_type"].items():
        L.append(f"| {t} | {r['n']} | {fmt(r['accuracy'])} |")
    L += ["", f"Outdated claims labelled as `outdated`: {full['outdated_typed']}", "",
          "Confusion matrix (rows = gold, columns = predicted):", "",
          "| gold \\ pred | " + " | ".join(M.VERDICTS) + " |", "|---|" + "---|" * len(M.VERDICTS)]
    for t in M.VERDICTS:
        L.append(f"| {t} | " + " | ".join(str(full["confusion"][t][p]) for p in M.VERDICTS) + " |")
    if "calibration" in report:
        c = report["calibration"]
        L += ["", "## Confidence calibration", "", "| | ECE | Brier |", "|---|---|---|",
              f"| raw confidence | {fmt(c['raw']['ece'])} | {fmt(c['raw']['brier'])} |",
              f"| calibrated (isotonic, fit on dev) | {fmt(c['calibrated']['ece'])} | {fmt(c['calibrated']['brier'])} |"]
    if "natural" in report:
        n = report["natural"]
        e, v, rl = n["extraction"], n["verification_end_to_end"], n["response_level_detection"]
        L += ["", f"## Hand-written natural responses: {n.get('set', 'natural_responses')} (end to end)", "",
              f"{n['responses']} responses, {e['gold']} gold atomic claims.", "",
              f"* Claim extraction: precision {fmt(e['precision'])}, recall {fmt(e['recall'])}, F1 {fmt(e['f1'])}",
              f"* End-to-end verdict accuracy {fmt(v['accuracy'])}, macro-F1 {fmt(v['macro_f1'])} "
              f"(missed claims count as errors: {v['missed_claims']})",
              f"* Claim-level hallucination detection: P {fmt(v['detection']['precision'])}, "
              f"R {fmt(v['detection']['recall'])}, F1 {fmt(v['detection']['f1'])}",
              f"* Response-level detection: P {fmt(rl['precision'])}, R {fmt(rl['recall'])}", "",
              "Errors:", ""]
        for err in n["errors"]:
            L.append(f"* {err['response']}: \"{err['gold_claim']}\" gold={err['gold']} predicted={err['predicted']}")
    if "errors" in report:
        L += ["", "## Full-system errors on this split", ""]
        for e in report["errors"]:
            L.append(f"* [{e['claim_type']}] \"{e['claim']}\" gold={e['gold']} predicted={e['predicted']} "
                     f"({e['path']}) - {e['explanation'][:160]}")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--no-tune", action="store_true", help="dev: keep the frozen thresholds instead of tuning")
    ap.add_argument("--label", default="", help="note stored in the report, e.g. post-hoc re-run")
    ap.add_argument("--nli", default=None, help="NLI cross-encoder (default: the frozen config's, else NLI_MODEL_NAME)")
    ap.add_argument("--no-freeze", action="store_true", help="dev: do not overwrite verifier_config.json")
    args = ap.parse_args()

    t0 = time.time()
    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    all_claims = json.loads((DATA / "eval_claims.json").read_text(encoding="utf-8"))
    claims = [c for c in all_claims if c["split"] == args.stage]
    kb = build_knowledge_base(DATASET_ROOT)
    saved_cfg = json.loads(VERIFIER_CONFIG.read_text(encoding="utf-8")) if VERIFIER_CONFIG.exists() else {}
    args.nli = args.nli or saved_cfg.get("nli_model") or NLI_MODEL_NAME
    nli = get_nli(args.nli)
    report = {"stage": args.stage, "timestamp": time.strftime("%Y%m%d_%H%M%S"), "nli_model": args.nli,
              "n_claims": len(claims), "label": args.label, "label_counts": M.label_counts([c["label"] for c in claims])}
    saved = json.loads(VERIFIER_CONFIG.read_text(encoding="utf-8")) if VERIFIER_CONFIG.exists() else {}

    if args.stage == "dev":
        selection = {}
        best_model, best_f1 = None, -1
        for model in args.models:
            log(f"model {model}")
            emb = get_embedder(model)
            store = LocalStore(kb, emb)
            clf = build_classifier(kb, "tfidf", emb, store)
            ver = Verifier(store, nli, clf, VerifierConfig())
            ret = eval_retrieval(ver, store, claims)
            f1 = score(claims, run_verifier(ver, claims))["macro_f1"]
            selection[model] = {"hybrid_recall@5": ret["hybrid"]["recall@5"], "hybrid_mrr@5": ret["hybrid"]["mrr@5"],
                                "macro_f1": f1}
            log(f"  hybrid R@5 {ret['hybrid']['recall@5']:.3f}  verification macro-F1 {f1:.4f}")
            key = (f1, ret["hybrid"]["recall@5"])
            if best_model is None or key > best_f1:
                best_model, best_f1 = model, key
        report["model_selection"] = selection
        model = best_model
    else:
        model = saved.get("embedding_model", MODELS[0])
        if not saved:
            raise SystemExit("Run --stage dev first (no frozen verifier_config.json).")

    log(f"using embedding model {model}")
    emb = get_embedder(model)
    store = LocalStore(kb, emb)
    report["embedding_model"] = model
    report["domain"] = eval_domain(kb, emb, claims, store)
    if args.stage == "dev":
        dom = max(report["domain"], key=lambda k: report["domain"][k]["macro_f1"])
    else:
        dom = saved.get("domain_classifier", "tfidf")
    report["domain_classifier"] = dom
    clf = build_classifier(kb, dom, emb, store)

    cfg = VerifierConfig.load() if (args.stage == "test" or args.no_tune) else VerifierConfig()
    verifier = Verifier(store, nli, clf, cfg)
    if args.stage == "dev" and not args.no_tune:
        log("tuning thresholds on dev (coordinate descent)")
        cfg = tune(verifier, claims, log)
        verifier.cfg = cfg
    report["config"] = asdict(cfg)
    report["retrieval"] = eval_retrieval(verifier, store, claims)
    log("retrieval done")

    # similarity-only baseline threshold is tuned on dev and frozen for test
    base_v = Verifier(store, nli, clf, replace(cfg, **ABLATIONS["B1 vector similarity only (no NLI)"]))
    sim_t = tune_similarity_threshold(base_v, claims) if args.stage == "dev" else saved.get("similarity_threshold", 0.6)
    report["similarity_threshold"] = sim_t

    report["ablations"] = {}
    full_results = None
    for name, over in ABLATIONS.items():
        verifier.cfg = replace(cfg, **over)
        res = run_verifier(verifier, claims, sim_t if name.startswith("B1") else None)
        report["ablations"][name] = score(claims, res)
        if name.startswith("Full:"):
            full_results = res
        log(f"  {name}: macro-F1 {report['ablations'][name]['macro_f1']:.4f}")
    verifier.cfg = cfg

    conf = [r["confidence"] for r in full_results]
    correct = [r["verdict"] == c["label"] for r, c in zip(full_results, claims)]
    if args.stage == "dev":
        cal = Calibrator.fit(conf, correct)
    else:
        cal = Calibrator(**saved["calibration"])
    report["calibration"] = {"raw": M.expected_calibration_error(conf, correct),
                             "calibrated": M.expected_calibration_error([cal(x) for x in conf], correct)}
    report["errors"] = [{"claim": c["claim"], "claim_type": c["claim_type"], "gold": c["label"],
                         "predicted": r["verdict"], "path": r["path"], "explanation": r["explanation"]}
                        for c, r in zip(claims, full_results) if r["verdict"] != c["label"]]

    if args.stage == "dev" and not args.no_freeze:
        VERIFIER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        frozen = {**asdict(cfg), "embedding_model": model, "domain_classifier": dom, "similarity_threshold": sim_t,
                  "calibration": cal.to_dict(), "apply_calibration": saved.get("apply_calibration", False), "nli_model": args.nli, "tuned_on": "dev", "frozen_at": report["timestamp"]}
        VERIFIER_CONFIG.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
        log(f"froze config -> {VERIFIER_CONFIG.relative_to(ROOT)}")
    # natural responses: the original 40 are development data (evaluated twice already);
    # natural_blind_v2 is the locked blind set, used only by the test stage
    natural_set = "natural_responses" if args.stage == "dev" else "natural_blind_v2"
    log(f"natural responses: {natural_set}")
    pipe = Pipeline(Verifier(store, nli, clf, cfg), cal, model, "local")
    pipe.nli_model = args.nli
    report["natural"] = eval_natural(pipe, natural_set)

    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"{args.stage}_{report['timestamp']}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    log(f"wrote {stem.with_suffix('.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
