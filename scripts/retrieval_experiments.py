"""
Retrieval experiment grid: embedding model x chunking x retrieval mode x router.

Reuses the project's chunker (app/services/chunking.py), ingestion helpers and
the labelled benchmark (experiments/retrieval/datasets/retrieval_eval.json).
Runs fully offline (no MongoDB).

What is compared
----------------
Embedding models   MiniLM / BGE / E5 / GTE ... (any sentence-transformers id).
                   "BAAI/bge-small-en-v1.5@noinst" turns off the BGE query
                   instruction.  "tfidf" is an offline smoke-test stand-in only.
Chunking           name[:size[:overlap]][+ctx]
                     table_section | section | table_row   (existing strategies;
                         size/overlap apply to the prose "section" windows)
                     words:200:30                          (fixed word windows)
                     +ctx  prepends "document type | department | topic" to every
                         chunk, so templated boilerplate chunks from different
                         documents stop being identical.
Modes              dense | bm25 | hybrid  (hybrid = Reciprocal Rank Fusion, no
                   tuned weights, so nothing to over-fit on a small benchmark)
Routers            none    - no bucket information
                   oracle  - TRUE bucket from the benchmark, hard filter. UPPER
                             BOUND ONLY, never an end-to-end result.
                   centroid- zero-shot: query vs. per-bucket chunk centroid
                   lr_loo  - logistic regression on query embeddings, leave-one-
                             out (honest per query, but eval queries are
                             paraphrases of each other, so it is optimistic)
                   each non-oracle router is applied soft (score boost) and
                   hard (filter to predicted bucket).
Reranker           optional cross-encoder, applied to the top candidates of the
                   best few configurations (--reranker ...).

Metrics (document level): Recall@1/3/5/10, MRR@5 (same definition as
evaluate_retrieval.py), nDCG@5, candidate Recall@30, bootstrap 95% CI on
Recall@5, and for every config the % of chunks the model silently truncates.

Usage
-----
  # real run (needs the dataset + model weights)
  python scripts/retrieval_experiments.py --dataset-root "<path>/foxconn synthetic data"
  python scripts/retrieval_experiments.py --quick
  python scripts/retrieval_experiments.py \
      --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5 \
      --chunkings table_section+ctx words:200:30+ctx \
      --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.chunking import (  # noqa: E402
    chunk_document,
    clean_text,
    parse_header_metadata,
    word_window_chunks,
)

_DS = ROOT / "experiments" / "retrieval" / "datasets"
# v2 (built by scripts/build_retrieval_benchmark.py) is preferred; falls back to the original 35 queries.
EVAL_PATH = _DS / "retrieval_benchmark_v2.json" if (_DS / "retrieval_benchmark_v2.json").exists() else _DS / "retrieval_eval.json"
RESULT_DIR = ROOT / "experiments" / "retrieval" / "results"
CACHE_DIR = ROOT / ".cache" / "retrieval_embeddings"

BUCKETS = ("product_specs", "internal_departments", "external_bodies", "unstructured")
NEG = -1e9  # score for chunks removed by a hard bucket filter

DEFAULT_MODELS = [
    "all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-small-v2",
    "thenlper/gte-small",
]
DEFAULT_CHUNKINGS = [
    "table_section",
    "table_section+ctx",
    "table_section:150:25+ctx",
    "section+ctx",
    "words:200:30",
    "words:200:30+ctx",
    "words:400:50+ctx",
]
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------

@dataclass
class Doc:
    text: str
    meta: dict
    bucket: str


def load_documents(dataset_root: Path) -> list[Doc]:
    from app.services.ingestion_service import extract_text, iter_source_files

    docs = []
    for path, bucket in iter_source_files(dataset_root):
        if bucket not in BUCKETS:
            continue
        text = extract_text(path)
        if not text.strip():
            continue
        meta = parse_header_metadata(text, path, bucket)
        docs.append(Doc(clean_text(text), meta, bucket))
    return docs


def context_line(meta: dict) -> str:
    bits = [
        meta.get("document_type"),
        meta.get("department") or meta.get("organization"),
        meta.get("topic") or meta.get("category") or meta.get("domain"),
    ]
    return " | ".join(b for b in bits if b)


def parse_chunking(spec: str) -> tuple[str, int | None, int | None, bool]:
    ctx = spec.endswith("+ctx")
    core = spec[:-4] if ctx else spec
    parts = core.split(":")
    name = parts[0]
    size = int(parts[1]) if len(parts) > 1 else None
    overlap = int(parts[2]) if len(parts) > 2 else None
    if name not in {"table_section", "section", "table_row", "words"}:
        raise ValueError(f"Unknown chunking '{spec}'")
    return name, size, overlap, ctx


def build_corpus(docs: list[Doc], spec: str) -> dict:
    name, size, overlap, ctx = parse_chunking(spec)
    texts, doc_ids, buckets, kinds = [], [], [], []
    for doc in docs:
        if name == "words":
            chunks = []
            header = chunk_document(doc.text, doc.meta, strategy="table_row")[:1]
            chunks.extend(header)
            chunks.extend(word_window_chunks(doc.text, size or 200, overlap if overlap is not None else 30))
        else:
            chunks = chunk_document(
                doc.text, doc.meta, strategy=name,
                word_size=size or 300, overlap=overlap if overlap is not None else 50,
            )
        prefix = context_line(doc.meta) if ctx else ""
        for ch in chunks:
            body = ch["content"]
            if prefix and ch.get("chunk_kind") != "header":
                body = f"{prefix}\n{body}"
            texts.append(body)
            doc_ids.append(doc.meta["document_id"])
            buckets.append(doc.bucket)
            kinds.append(ch.get("chunk_kind"))
    unique_docs = sorted(set(doc_ids))
    d_index = {d: i for i, d in enumerate(unique_docs)}
    return {
        "spec": spec,
        "texts": texts,
        "doc_names": unique_docs,
        "doc_idx": np.array([d_index[d] for d in doc_ids]),
        "bucket_idx": np.array([BUCKETS.index(b) for b in buckets]),
        "dup_chunks": len(texts) - len(set(texts)),
    }


# --------------------------------------------------------------------------
# Embedders
# --------------------------------------------------------------------------

class TfidfEmbedder:
    """Offline stand-in used only to smoke-test the harness."""

    name = "tfidf"
    max_seq_length = None

    def encode_passages(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        return self.vec.fit_transform(texts).toarray().astype(np.float32)

    def encode_queries(self, texts):
        return self.vec.transform(texts).toarray().astype(np.float32)

    def truncation_pct(self, texts):
        return 0.0


class STEmbedder:
    def __init__(self, spec: str):
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        base, _, flag = spec.partition("@")
        self.name = base
        low = base.lower()
        self.q_prefix = self.p_prefix = ""
        if "e5-" in low:
            self.q_prefix, self.p_prefix = "query: ", "passage: "
        elif "bge" in low and flag != "noinst":
            self.q_prefix = BGE_INSTRUCTION
        self.model = SentenceTransformer(base)
        self.max_seq_length = self.model.max_seq_length

    def _encode(self, texts):
        return self.model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        ).astype(np.float32)

    def encode_passages(self, texts):
        key = hashlib.sha1((self.spec + "\0" + "\0".join(texts)).encode()).hexdigest()
        path = CACHE_DIR / f"{key}.npy"
        if path.exists():
            return np.load(path)
        emb = self._encode([self.p_prefix + t for t in texts])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def encode_queries(self, texts):
        return self._encode([self.q_prefix + t for t in texts])

    def truncation_pct(self, texts):
        tok = self.model.tokenizer
        ids = tok([self.p_prefix + t for t in texts], add_special_tokens=True,
                  truncation=False)["input_ids"]
        over = sum(1 for x in ids if len(x) > self.max_seq_length)
        return 100.0 * over / max(len(texts), 1)


def make_embedder(spec: str):
    return TfidfEmbedder() if spec == "tfidf" else STEmbedder(spec)


# --------------------------------------------------------------------------
# Lexical retrieval (BM25) and fusion
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[.\-/]")


def tokenize(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in ENGLISH_STOP_WORDS:
            continue
        out.append(tok)
        if _SPLIT_RE.search(tok):  # "ip17-qac-001" also matches "qac", "001"
            out.extend(p for p in _SPLIT_RE.split(tok) if p and p not in ENGLISH_STOP_WORDS)
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        from sklearn.feature_extraction.text import CountVectorizer

        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(texts).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = max(float(dl.mean()), 1e-9)
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        denom = tf.data + k1 * (1.0 - b + b * dl[rows] / avg)
        tf.data = tf.data * (k1 + 1.0) / denom * idf[tf.indices]
        self.W = tf

    def scores(self, queries: list[str]) -> np.ndarray:
        q = self.vec.transform(queries).tocsr()
        q.data[:] = 1.0
        return (q @ self.W.T).toarray()


def rrf(mats: list[np.ndarray], positive_only: list[bool], k: int = 60, depth: int = 100):
    out = np.zeros_like(mats[0], dtype=np.float64)
    for S, pos in zip(mats, positive_only):
        order = np.argsort(-S, axis=1)[:, :depth]
        for qi in range(S.shape[0]):
            for rank, ci in enumerate(order[qi], start=1):
                if pos and S[qi, ci] <= 0:
                    break
                out[qi, ci] += 1.0 / (k + rank)
    return out


# --------------------------------------------------------------------------
# Bucket routing
# --------------------------------------------------------------------------

def _softmax(x: np.ndarray, tau: float) -> np.ndarray:
    z = (x - x.max(axis=1, keepdims=True)) / tau
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def centroid_router(Q, C, bucket_idx, tau: float = 0.05) -> np.ndarray:
    cents = np.zeros((len(BUCKETS), C.shape[1]), dtype=np.float32)
    present = np.zeros(len(BUCKETS), dtype=bool)
    for b in range(len(BUCKETS)):
        m = bucket_idx == b
        if m.any():
            v = C[m].mean(axis=0)
            cents[b] = v / (np.linalg.norm(v) + 1e-9)
            present[b] = True
    sims = Q @ cents.T
    sims[:, ~present] = -1e9
    return _softmax(sims, tau)


def lr_loo_router(Q, labels: list[str]) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    nq = len(labels)
    P = np.zeros((nq, len(BUCKETS)))
    for i in range(nq):
        tr = [j for j in range(nq) if j != i]
        y = [labels[j] for j in tr]
        classes = sorted(set(y))
        if len(classes) == 1:
            P[i, BUCKETS.index(classes[0])] = 1.0
            continue
        clf = LogisticRegression(C=10.0, max_iter=2000).fit(Q[tr], y)
        for c, p in zip(clf.classes_, clf.predict_proba(Q[i:i + 1])[0]):
            P[i, BUCKETS.index(c)] = p
    return P


def oracle_router(labels: list[str]) -> np.ndarray:
    P = np.zeros((len(labels), len(BUCKETS)))
    for i, lab in enumerate(labels):
        P[i, BUCKETS.index(lab)] = 1.0
    return P


def apply_router(S, bucket_idx, P, mode: str, lam: float):
    if mode == "hard":
        keep = bucket_idx[None, :] == P.argmax(axis=1)[:, None]
        return np.where(keep, S, NEG)
    boost = P[:, bucket_idx] * np.abs(S.max(axis=1, keepdims=True)) * lam
    return S + boost


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def doc_rank(S_row: np.ndarray, doc_idx: np.ndarray, n_docs: int, depth: int = 30) -> list[int]:
    best = np.full(n_docs, NEG, dtype=np.float64)
    np.maximum.at(best, doc_idx, S_row)
    order = np.argsort(-best)[:depth]
    return [int(d) for d in order if best[d] > NEG / 2]


def ndcg(retrieved: list[str], relevant: set[str], k: int) -> float:
    gains = [1.0 / math.log2(r + 2) for r, d in enumerate(retrieved[:k]) if d in relevant]
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return sum(gains) / ideal if ideal else 0.0


def score_run(rankings: list[list[str]], gold: list[set[str]]) -> dict:
    n = len(gold)
    hit = {k: np.array([any(d in g for d in r[:k]) for r, g in zip(rankings, gold)], float)
           for k in (1, 3, 5, 10, 30)}
    rr = []
    for r, g in zip(rankings, gold):
        v = 0.0
        for rank, d in enumerate(r[:5], 1):
            if d in g:
                v = 1.0 / rank
                break
        rr.append(v)
    rng = np.random.default_rng(0)
    boots = [hit[5][rng.integers(0, n, n)].mean() for _ in range(1000)]
    return {
        "recall_at_1": hit[1].mean(), "recall_at_3": hit[3].mean(),
        "recall_at_5": hit[5].mean(), "recall_at_10": hit[10].mean(),
        "candidate_recall_at_30": hit[30].mean(),
        "mrr": float(np.mean(rr)),
        "ndcg_at_5": float(np.mean([ndcg(r, g, 5) for r, g in zip(rankings, gold)])),
        "r5_ci_low": float(np.percentile(boots, 2.5)), "r5_ci_high": float(np.percentile(boots, 97.5)),
        "failures_top5": int(n - hit[5].sum()),
        "_hit5": hit[5].tolist(), "_rr": rr,
    }


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------

def rank_all(S, corpus, k=30):
    return [[corpus["doc_names"][d] for d in doc_rank(S[i], corpus["doc_idx"], len(corpus["doc_names"]), k)]
            for i in range(S.shape[0])]


def run_cell(model_spec, emb, corpus, probes, args, store):
    texts = corpus["texts"]
    C = emb.encode_passages(texts)
    queries = [p["query"] for p in probes]
    Q = emb.encode_queries(queries)
    labels = [p.get("expected_bucket", "unstructured") for p in probes]
    gold = [set(p["expected_document_ids"]) for p in probes]
    trunc = emb.truncation_pct(texts)

    mats = {"dense": Q @ C.T}
    bm = BM25(texts)
    mats["bm25"] = bm.scores(queries)
    mats["hybrid"] = rrf([mats["dense"], mats["bm25"]], [False, True], k=args.rrf_k)

    routers = {"none": None, "oracle": ("hard", oracle_router(labels))}
    cen = centroid_router(Q, C, corpus["bucket_idx"])
    lr = lr_loo_router(Q, labels) if len(set(labels)) > 1 else None
    for nm, P in (("centroid", cen), ("lr_loo", lr)):
        if P is None:
            continue
        routers[f"{nm}-soft"] = ("soft", P)
        routers[f"{nm}-hard"] = ("hard", P)
    acc = {nm: float(np.mean([BUCKETS[int(p.argmax())] == lab for p, lab in zip(P_all, labels)]))
           for nm, P_all in (("centroid", cen), ("lr_loo", lr)) if P_all is not None}

    rows = []
    for mode, S in mats.items():
        for rname, spec in routers.items():
            S2 = S if spec is None else apply_router(S, corpus["bucket_idx"], spec[1], spec[0], args.soft_lambda)
            m = score_run(rank_all(S2, corpus), gold)
            row = {
                "model": model_spec, "chunking": corpus["spec"], "mode": mode, "router": rname,
                "router_acc": acc.get(rname.split("-")[0], ""),
                "n_chunks": len(texts), "dup_chunks": corpus["dup_chunks"],
                "trunc_pct": round(trunc, 1), "max_seq_len": emb.max_seq_length, **m,
            }
            rows.append(row)
            store[(model_spec, corpus["spec"], mode, rname)] = (S2, Q, C)
    return rows


def rerank_row(row, S2, corpus, probes, ce, top_chunks=30):
    gold = [set(p["expected_document_ids"]) for p in probes]
    S3 = np.full_like(S2, NEG, dtype=np.float64)
    for i, p in enumerate(probes):
        cand = np.argsort(-S2[i])[:top_chunks]
        cand = [c for c in cand if S2[i, c] > NEG / 2]
        scores = ce.predict([(p["query"], corpus["texts"][c]) for c in cand])
        for c, s in zip(cand, scores):
            S3[i, c] = s
    m = score_run(rank_all(S3, corpus), gold)
    return {**row, "mode": row["mode"] + "+rerank", **m}


def write_outputs(rows, probes, tag, args):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (-r["recall_at_5"], -r["mrr"], -r["ndcg_at_5"]))
    cols = ["model", "chunking", "mode", "router", "router_acc", "recall_at_1", "recall_at_3",
            "recall_at_5", "r5_ci_low", "r5_ci_high", "recall_at_10", "candidate_recall_at_30",
            "mrr", "ndcg_at_5", "failures_top5", "n_chunks", "dup_chunks", "trunc_pct", "max_seq_len"]
    with open(RESULT_DIR / f"grid_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols])

    honest = [r for r in rows if r["router"] != "oracle"]
    best = honest[0]
    qtype = defaultdict(list)
    for p, h in zip(probes, best["_hit5"]):
        qtype[p.get("query_type", "?")].append(h)
        qtype["bucket:" + p.get("expected_bucket", "?")].append(h)
        if "slice" in p:
            qtype["slice:" + p["slice"]].append(h)
            qtype["ambiguity:" + p.get("ambiguity", "?")].append(h)
    failed = [p["query_id"] for p, h in zip(probes, best["_hit5"]) if not h]
    payload = {
        "queries": len(probes), "best_non_oracle": {k: v for k, v in best.items() if not k.startswith("_")},
        "best_recall_at_5_by_group": {k: round(float(np.mean(v)), 3) for k, v in sorted(qtype.items())},
        "best_failed_query_ids": failed,
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
    }
    (RESULT_DIR / f"grid_{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def line(r):
        return (f"| {r['model']} | {r['chunking']} | {r['mode']} | {r['router']} | "
                f"{r['recall_at_5']:.3f} [{r['r5_ci_low']:.2f}-{r['r5_ci_high']:.2f}] | "
                f"{r['mrr']:.3f} | {r['ndcg_at_5']:.3f} | {r['candidate_recall_at_30']:.2f} | {r['trunc_pct']} |")
    head = ("| model | chunking | mode | router | Recall@5 [95% CI] | MRR@5 | nDCG@5 | cand R@30 | trunc % |\n"
            "|---|---|---|---|---|---|---|---|---|")
    md = [f"# Retrieval grid `{tag}` ({len(probes)} queries)\n",
          "## Top 15 end-to-end configs (oracle excluded)\n", head, *[line(r) for r in honest[:15]],
          "\n## Oracle-router upper bounds (top 5)\n", head,
          *[line(r) for r in [x for x in rows if x["router"] == "oracle"][:5]],
          "\n## Best config: Recall@5 by slice / ambiguity / bucket\n", "| group | n | Recall@5 |", "|---|---|---|",
          *[f"| {k} | {len(v)} | {np.mean(v):.3f} |" for k, v in sorted(qtype.items())],
          f"\n## Best config failed queries\n{', '.join(failed) or 'none'}\n"]
    (RESULT_DIR / f"grid_{tag}.md").write_text("\n".join(md), encoding="utf-8")
    return rows, honest[:5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, help="folder holding product_specs/, internal_departments/, ...")
    ap.add_argument("--eval", type=Path, default=EVAL_PATH)
    ap.add_argument("--split", choices=["dev", "val", "test", "all"], default="dev",
                    help="benchmark split to score (default dev). Tune on dev, pick finalists on val, "
                         "touch test ONCE at the very end.")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--chunkings", nargs="+", default=DEFAULT_CHUNKINGS)
    ap.add_argument("--quick", action="store_true", help="1 model, 3 chunkings")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--soft-lambda", type=float, default=0.25, help="soft router boost, fraction of top score")
    ap.add_argument("--reranker", help="cross-encoder id, applied to the best --rerank-top configs")
    ap.add_argument("--rerank-top", type=int, default=3)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    args = ap.parse_args()
    if args.quick:
        args.models, args.chunkings = args.models[:1], ["table_section", "table_section+ctx", "words:200:30+ctx"]

    if args.dataset_root:
        root = args.dataset_root
    else:
        from app.services.dataset import resolve_dataset_root
        root = resolve_dataset_root()
    probes = json.loads(args.eval.read_text(encoding="utf-8"))
    n_all = len(probes)
    probes = [p for p in probes if p.get("answerable", True)]          # no-answer queries have no gold
    if args.split != "all" and any("split" in p for p in probes):
        probes = [p for p in probes if p.get("split") == args.split]
    if args.split == "test":
        print("!! TEST split: report this number once; do not tune on it.")
    if not probes:
        sys.exit("No queries left after filtering - check --split / --eval.")
    print(f"dataset: {root}\nbenchmark: {args.eval.name}  split: {args.split}  "
          f"queries scored: {len(probes)} of {n_all}")
    docs = load_documents(root)
    print(f"documents: {len(docs)}")
    if not docs:
        sys.exit("No documents found - check --dataset-root.")

    corpora = {c: build_corpus(docs, c) for c in args.chunkings}
    known = set(next(iter(corpora.values()))["doc_names"])
    missing = {d for p in probes for d in p["expected_document_ids"]} - known
    if missing:
        print(f"WARNING: {len(missing)} expected doc ids are not in the corpus (label error?): {sorted(missing)}")
    counts = defaultdict(int)
    for p in probes:
        counts[p.get("expected_bucket")] += 1
    absent = [b for b in BUCKETS if counts[b] == 0]
    if absent:
        print(f"WARNING: no benchmark queries for buckets: {absent}")

    rows, store = [], {}
    for model_spec in args.models:
        print(f"\n=== model {model_spec}")
        emb = make_embedder(model_spec)
        for spec, corpus in corpora.items():
            t0 = time.time()
            if model_spec == "tfidf":
                emb = make_embedder(model_spec)
            new = run_cell(model_spec, emb, corpus, probes, args, store)
            rows.extend(new)
            b = max((r for r in new if r["router"] != "oracle"), key=lambda r: (r["recall_at_5"], r["mrr"]))
            print(f"  {spec:28s} chunks={b['n_chunks']:5d} dup={b['dup_chunks']:4d} trunc={b['trunc_pct']:5.1f}% "
                  f"best={b['mode']}/{b['router']} R@5={b['recall_at_5']:.3f} MRR={b['mrr']:.3f} ({time.time()-t0:.0f}s)")

    if args.reranker:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(args.reranker)
        top = [r for r in sorted(rows, key=lambda r: (-r["recall_at_5"], -r["mrr"])) if r["router"] != "oracle"]
        for r in top[:args.rerank_top]:
            S2, _, _ = store[(r["model"], r["chunking"], r["mode"], r["router"])]
            rows.append(rerank_row(r, S2, corpora[r["chunking"]], probes, ce))

    rows, top5 = write_outputs(rows, probes, args.tag, args)
    print(f"\nTop end-to-end configs (oracle excluded):")
    for r in top5:
        print(f"  R@5={r['recall_at_5']:.3f} [{r['r5_ci_low']:.2f}-{r['r5_ci_high']:.2f}] MRR={r['mrr']:.3f}  "
              f"{r['model']} | {r['chunking']} | {r['mode']} | {r['router']}")
    print(f"\nWrote {RESULT_DIR}/grid_{args.tag}.(csv|json|md)")


if __name__ == "__main__":
    main()
