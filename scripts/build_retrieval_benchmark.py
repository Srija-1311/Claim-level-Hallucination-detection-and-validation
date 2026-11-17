"""
Build retrieval_benchmark_v2.json: ~300 labelled queries with dev/val/test splits.

Why: the original 35-query set is too small to choose between configurations
(one query = 2.9 points) and contained label errors.  Here labels are computed
from the corpus itself, so every query has an objective, reproducible gold set.

Slices (every query carries `slice`, `ambiguity`, `n_gold`, `split`)
  human          the original 35 queries, with evidence-based label corrections
  param_scoped   parameter question that names the document type (answerable by
                 exactly one document)                      -> unambiguous
  param_unscoped parameter question without a scope; gold = EVERY document that
                 lists that parameter                       -> unambiguous / multi_gold
  value_lookup   "which document reports <param> of <value>"; gold = all docs
                 with that parameter/value pair
  focus_phrase   unstructured documents, asked via their distinctive evidence
                 phrases; gold = all docs sharing the phrase
  unanswerable   answer is not in the corpus (answerable=false, gold=[])

ambiguity: unambiguous (1 gold) | multi_gold (2-8) | diffuse (>8) | none.
Headline target (Recall@5 >= 0.90) applies to `unambiguous`; report the other
slices separately.  A query counts as a hit if ANY gold document is in the top 5.

Splits are made by document FAMILY (e.g. PROC-IP17-SUP) so paraphrases of the
same fact never leak between dev (tune), val (choose finalists) and test (run once).

Caveat: generated queries reuse corpus vocabulary, so they are easier than
hand-written ones.  Compare slices to `human`, and add hand-written queries
whenever you can.

Usage:
  python scripts/build_retrieval_benchmark.py --dataset-root "<path>/foxconn synthetic data"
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.chunking import clean_text, parse_header_metadata, parse_parameter_table  # noqa: E402

V1_PATH = ROOT / "experiments" / "retrieval" / "datasets" / "retrieval_eval.json"
OUT_PATH = ROOT / "experiments" / "retrieval" / "datasets" / "retrieval_benchmark_v2.json"

# Evidence-based fixes to the original human queries (see label_note in output).
HUMAN_PATCHES = {
    "Q018": {"add": ["QIP-IP17-IQC-001"],
             "note": "Incoming Component Inspection Procedure is also a valid answer."},
    "Q022": {"add_prefix": "MFG-IP17-",
             "note": "Many manufacturing procedures qualify; query is diffuse."},
    "Q024": {"replace": ["PROC-IP17-SUP-001"],
             "note": "INT-IP17-PRC-001 has no qualification content; Supplier Qualification Procedure is the answer."},
}

# (query, keyword that must NOT occur in the corpus)
UNANSWERABLE = [
    ("What is the battery capacity of the Samsung Galaxy S25?", "galaxy"),
    ("What is the retail price of the iPhone 17 in US dollars?", "usd"),
    ("How long is the warranty period for the iPhone 17?", "warranty"),
    ("Who is the chief executive officer of Foxconn?", "chief executive"),
    ("Which Android version does the product ship with?", "android"),
    ("How many employees work at the Foxconn assembly plant?", "employees"),
    ("What is the carbon footprint of the iPhone 17?", "carbon"),
    ("Does the iPhone 17 support satellite messaging?", "satellite"),
    ("What is the stock price of Apple today?", "stock price"),
    ("Which cloud provider hosts the iCloud backups?", "icloud"),
    ("What is the profit margin of the iPhone 17?", "margin"),
    ("What are the Apple Watch strap materials?", "watch"),
    ("What is the maximum depth of water resistance in metres?", "metres"),
    ("Which factory location in Vietnam builds the device?", "vietnam"),
    ("What is the wireless earbuds battery life?", "earbuds"),
    ("How much does AppleCare+ cost per month?", "applecare"),
    ("What is the national holiday schedule for assembly workers?", "holiday"),
    ("Which payment processor handles supplier invoices?", "payment processor"),
    ("What is the fingerprint sensor vendor?", "fingerprint"),
    ("What is the thermal design power of the Snapdragon chip?", "snapdragon"),
]


def humanize(text: str) -> str:
    text = re.sub(r"\bQA QC\b", "QA/QC", text.replace("_", " ").strip())
    return " ".join(w if w.isupper() else w.lower() for w in text.split())


def family(doc_id: str) -> str:
    return "-".join(doc_id.split("-")[:3])


def ambiguity(n: int) -> str:
    return "none" if n == 0 else "unambiguous" if n == 1 else "multi_gold" if n <= 8 else "diffuse"


def load(dataset_root: Path):
    from app.services.ingestion_service import extract_text, iter_source_files

    docs = {}
    for path, bucket in iter_source_files(dataset_root):
        text = clean_text(extract_text(path))
        if not text.strip():
            continue
        meta = parse_header_metadata(text, path, bucket)
        docs[meta["document_id"]] = {"text": text, "meta": meta, "bucket": bucket,
                                     "rows": parse_parameter_table(text)}
    return docs


def focus_fields(text: str) -> dict:
    out = {}
    m = re.search(r"centered on ([^.]+)\.", text)
    if m:
        out["focus"] = m.group(1).strip()
    for label, key in (("Primary evidence", "primary"), ("Review dimension", "review")):
        m = re.search(rf"(?m)^- {label}:\s*(.+)$", text)
        if m:
            out[key] = m.group(1).strip()
    return out


def majority_bucket(docs, gold):
    c = collections.Counter(docs[g]["bucket"] for g in gold)
    return c.most_common(1)[0][0]


def build(docs: dict, seed: int = 13) -> list[dict]:
    rng = random.Random(seed)
    queries: list[dict] = []

    def add(slice_, text, gold, qtype, group, topic="", note=None, answerable=True):
        gold = sorted(set(gold))
        for g in gold:
            assert g in docs, g
        q = {"query": text, "expected_document_ids": gold, "answerable": answerable,
             "expected_bucket": majority_bucket(docs, gold) if gold else "none",
             "slice": slice_, "query_type": qtype, "ambiguity": ambiguity(len(gold)),
             "n_gold": len(gold), "topic": topic, "group": group}
        if note:
            q["label_note"] = note
        queries.append(q)

    # ---- human (original 35, corrected) --------------------------------
    for h in json.loads(V1_PATH.read_text(encoding="utf-8")):
        gold = list(h["expected_document_ids"])
        patch = HUMAN_PATCHES.get(h["query_id"], {})
        if "replace" in patch:
            gold = patch["replace"]
        gold += patch.get("add", [])
        if "add_prefix" in patch:
            gold += [d for d in docs if d.startswith(patch["add_prefix"])]
        add("human", h["query"], gold, h.get("query_type", "human"), "human:" + h.get("topic", h["query_id"]),
            h.get("topic", ""), patch.get("note"))
        queries[-1]["source_query_id"] = h["query_id"]

    # ---- parameter facts -------------------------------------------------
    table_docs = {d: v for d, v in docs.items() if v["rows"] and v["bucket"] != "unstructured"}
    by_param = collections.defaultdict(set)          # param -> docs
    by_pv = collections.defaultdict(set)             # (param, value, unit) -> docs
    by_type = collections.defaultdict(set)           # humanised doc type -> docs
    for d, v in table_docs.items():
        by_type[humanize(v["meta"].get("document_type", ""))].add(d)
        for r in v["rows"]:
            by_param[r["parameter"].lower()].add(d)
            by_pv[(r["parameter"].lower(), r["value"].lower(), r["unit"].lower())].add(d)

    GENERIC = {"other", "total", "count", "result", "results", "status", "notes", "value", "product family"}

    def usable(r):
        return (not re.match(r"(?i)^step \d+$", r["parameter"]) and r["parameter"].lower() not in GENERIC
                and r["value"].lower() not in {"pass/fail", "-"})

    scoped_templates = [
        "In the {t}, what value is reported for {p}?",
        "According to the {t}, what is the recorded value of {p}?",
        "What value does the iPhone 17 {t} give for {p}?",
    ]
    i = 0
    for d in sorted(table_docs):
        v = table_docs[d]
        rows = [r for r in v["rows"] if usable(r)]
        rng.shuffle(rows)
        t = humanize(v["meta"].get("document_type", ""))
        for r in rows[: 3 if len(rows) >= 8 else 2 if len(rows) >= 4 else 1]:
            gold = [x for x in by_type[t] if r["parameter"].lower() in {y["parameter"].lower() for y in table_docs[x]["rows"]}]
            add("param_scoped", scoped_templates[i % 3].format(t=t, p=r["parameter"].lower()), gold,
                "attribute", family(d), v["meta"].get("topic", ""))
            i += 1

    unscoped = ["What value is reported for {p}?", "Which value is given for {p} for the iPhone 17?"]
    ok = lambda p: not re.match(r"(?i)^step \d+$", p) and p not in GENERIC
    singles = [p for p, ds in by_param.items() if len(ds) == 1 and ok(p)]
    multis = [p for p, ds in by_param.items() if 2 <= len(ds) <= 12 and ok(p)]
    rng.shuffle(singles); rng.shuffle(multis)
    for j, p in enumerate(singles[:30] + multis[:30]):
        gold = sorted(by_param[p])
        add("param_unscoped", unscoped[j % 2].format(p=p), gold, "attribute", family(gold[0]))

    cands = [(k, ds) for k, ds in by_pv.items()
             if re.fullmatch(r"[\d.,]+", k[1]) and 1 <= len(ds) <= 5 and ok(k[0])]
    rng.shuffle(cands)
    for (p, val, unit), ds in cands[:40]:
        u = "" if unit in {"-", ""} else f" {unit}"
        add("value_lookup", f"Which document reports the {p} as {val}{u}?", sorted(ds), "numeric", family(sorted(ds)[0]))

    # ---- unstructured focus phrases ---------------------------------------
    un = {d: focus_fields(v["text"]) for d, v in docs.items() if v["bucket"] == "unstructured"}
    un = {d: f for d, f in un.items() if "focus" in f and "primary" in f and "review" in f}
    ids = sorted(un)
    rng.shuffle(ids)
    for k, d in [(k + off, d) for off in (0, 1) for k, d in enumerate(ids)]:
        f = un[d]; dept = humanize(docs[d]["meta"].get("department", ""))
        if k % 3 == 0:
            q = f"Which document is centered on {f['focus']}?"
            gold = [x for x in un if un[x]["focus"] == f["focus"]]
        elif k % 3 == 1:
            q = f"Which document names {f['primary']} as its primary evidence?"
            gold = [x for x in un if un[x]["primary"] == f["primary"]]
        else:
            q = f"Which {dept} document addresses {f['review']}?"
            gold = [x for x in un if un[x]["review"] == f["review"]
                    and humanize(docs[x]["meta"].get("department", "")) == dept]
        add("focus_phrase", q, gold, "procedure", family(d), docs[d]["meta"].get("category", ""))

    seen, uniq = set(), []
    for q in queries:
        if q["query"] not in seen:
            seen.add(q["query"]); uniq.append(q)
    queries[:] = uniq

    # ---- unanswerable ---------------------------------------------------------
    corpus = " ".join(v["text"].lower() for v in docs.values())
    for k, (q, kw) in enumerate(UNANSWERABLE):
        if kw in corpus:
            print(f"  dropped unanswerable (keyword present in corpus): {q}")
            continue
        queries.append({"query": q, "expected_document_ids": [], "answerable": False,
                        "expected_bucket": "none", "slice": "unanswerable", "query_type": "no_answer",
                        "ambiguity": "none", "n_gold": 0, "topic": "", "group": f"na:{k}"})
    return queries


def assign_splits(queries: list[dict], seed: int = 13, frac=(0.5, 0.2, 0.3)) -> None:
    """Whole families go to one split; greedy balancing keeps every slice spread
    across dev/val/test in the requested proportions."""
    names = ("dev", "val", "test")
    groups = collections.defaultdict(list)
    for q in queries:
        groups[q["group"]].append(q)
    slice_total = collections.Counter(q["slice"] for q in queries)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))
    load = [collections.Counter() for _ in names]
    for g in order:
        add = collections.Counter(q["slice"] for q in groups[g])
        def cost(i):
            t = {s: frac[i] * slice_total[s] for s in slice_total}   # change in squared deviation from target
            return sum(((load[i][s] + add[s] - t[s]) ** 2 - (load[i][s] - t[s]) ** 2) / max(slice_total[s], 1)
                       for s in slice_total)
        best = min(range(3), key=cost)
        load[best].update(add)
        for q in groups[g]:
            q["split"] = names[best]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    root = args.dataset_root
    if root is None:
        from app.services.dataset import resolve_dataset_root
        root = resolve_dataset_root()
    docs = load(root)
    queries = build(docs, args.seed)
    assign_splits(queries, args.seed)
    for n, q in enumerate(queries, 1):
        q["query_id"] = f"B{n:04d}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(queries, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"documents: {len(docs)}   queries: {len(queries)}   -> {args.out}")
    tab = collections.Counter((q["slice"], q["split"]) for q in queries)
    print(f"\n{'slice':16s}{'dev':>6s}{'val':>6s}{'test':>6s}{'total':>7s}")
    for s in dict.fromkeys(q["slice"] for q in queries):
        r = [tab[(s, sp)] for sp in ("dev", "val", "test")]
        print(f"{s:16s}{r[0]:6d}{r[1]:6d}{r[2]:6d}{sum(r):7d}")
    amb = collections.Counter((q["ambiguity"], q["split"]) for q in queries)
    print("\nambiguity:", {a: sum(c for (x, _), c in amb.items() if x == a) for a in ("unambiguous", "multi_gold", "diffuse", "none")})
    print("answerable test queries:", sum(q["split"] == "test" and q["answerable"] for q in queries))
    print("unambiguous test queries:", sum(q["split"] == "test" and q["ambiguity"] == "unambiguous" for q in queries))


if __name__ == "__main__":
    main()
