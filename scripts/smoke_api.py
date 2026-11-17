"""End-to-end smoke test against a running API (default http://127.0.0.1:8000).

  python scripts/smoke_api.py [--base http://127.0.0.1:8000]

Checks health, every demo sample through POST /jobs + the WebSocket stream, the synchronous
validate endpoint, job history, job retrieval, JSON and PDF export, the lookup-pattern explorer,
error handling, and (when the API uses MongoDB) that jobs and findings were persisted there.
Exits non-zero on the first failed check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILED = []


def check(cond: bool, what: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILED.append(what)


async def stream(base: str, job: dict) -> tuple[list, dict]:
    findings, done = [], {}
    url = base.replace("http", "ws", 1) + job["stream"]
    async with websockets.connect(url) as ws:
        async for msg in ws:
            ev = json.loads(msg)
            if ev["type"] == "finding":
                findings.append(ev["finding"])
            elif ev["type"] in {"done", "error"}:
                done = ev
                break
    return findings, done


async def main(base: str) -> None:
    c = httpx.Client(base_url=base, timeout=300)
    h = c.get("/health").json()
    print("health:", h)
    check(h.get("status") == "ok", "health ok")
    store = h.get("store")

    samples = c.get("/api/v1/samples").json()
    check(len(samples) >= 1, f"{len(samples)} demo samples")
    job_ids = []
    for s in samples:
        job = c.post("/api/v1/jobs", json={"prompt": s["prompt"], "response": s["response"]}).json()
        findings, done = await stream(base, job)
        job_ids.append(job["job_id"])
        verdicts = [f["verdict"] for f in findings]
        print(f"  [{s['title']}] {len(findings)} claims, verdicts {verdicts}, trust {done.get('summary', {}).get('trust_score')}")
        check(done.get("status") == "done", f"job {job['job_id']} finished")
        check(len(findings) > 0 and all({"claim", "verdict", "trust_score", "evidence", "explanation"} <= set(f)
                                        for f in findings), "findings carry claim/verdict/trust/evidence/explanation")
        check(all(0 <= f["trust_score"] <= 1 for f in findings), "trust scores in [0, 1]")
        check(len({f["claim_id"] for f in findings}) == len(findings), "no duplicate findings in the stream")

    # replay: a second subscriber after completion receives the whole job
    findings2, done2 = await stream(base, {"stream": f"/ws/jobs/{job_ids[0]}"})
    check(done2.get("status") == "done" and len(findings2) > 0, "WebSocket replay of a finished job")

    sync = c.post("/api/v1/validate", json={"response": "The battery capacity is 4000 mAh."}).json()
    check(sync["status"] == "done" and sync["findings"][0]["verdict"] == "contradicted",
          "synchronous validate flags a wrong battery capacity")

    hist = c.get("/api/v1/jobs").json()
    check(any(j["job_id"] == job_ids[0] for j in hist), "history lists the jobs")
    full = c.get(f"/api/v1/jobs/{job_ids[0]}").json()
    check(full["status"] == "done" and full["findings"], "job retrieval returns findings")

    ej = c.get(f"/api/v1/jobs/{job_ids[0]}/export", params={"format": "json"})
    check(ej.status_code == 200 and json.loads(ej.content)["job_id"] == job_ids[0], "JSON export")
    ep = c.get(f"/api/v1/jobs/{job_ids[0]}/export", params={"format": "pdf"})
    check(ep.status_code == 200 and ep.content[:4] == b"%PDF", "PDF export is a PDF")
    check(c.get(f"/api/v1/jobs/{job_ids[0]}/export", params={"format": "xml"}).status_code == 400, "bad format -> 400")
    check(c.get("/api/v1/jobs/doesnotexist").status_code == 404, "unknown job -> 404")
    check(c.post("/api/v1/validate", json={"response": ""}).status_code == 422, "empty response -> 422")

    s = c.post("/api/v1/search", json={"query": "battery pass rate", "k": 3}).json()
    check(all(s[k] for k in ("lookup", "keyword", "vector", "hybrid")), "pattern explorer returns all four lists")
    check(s["lookup"][0]["document_id"] == "PSP-IP17-BAT-002", "lookup ranks the battery quality report first")
    check(c.get("/").status_code == 200 and "text/html" in c.get("/").headers["content-type"], "dashboard served")

    if store == "mongo":
        from app.config import MONGO_DB_NAME
        from app.services.mongo import get_client

        db = get_client()[MONGO_DB_NAME]
        check(db["jobs"].count_documents({"job_id": {"$in": job_ids}}) == len(job_ids), "jobs persisted in MongoDB")
        check(db["findings"].count_documents({"job_id": job_ids[0]}) == len(full["findings"]),
              "findings persisted in MongoDB")
    print("\nFAILED:" if FAILED else "\nall checks passed", *FAILED, sep="\n  ")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    asyncio.run(main(ap.parse_args().base))
