"""Validation jobs: queue, run, persist, and stream findings as they are produced.

The original design used Celery + Redis for the queue and the "finding ready" notification.  Redis is
not available in every environment, so this runs jobs on a single in-process worker thread (the
models are loaded once and are not shared across threads) and pushes findings to WebSocket
subscribers directly.  Jobs and findings are stored in MongoDB (collections ``jobs``/``findings``)
when the pipeline uses MongoDB, otherwise as JSON files under JOBS_DIR.
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

from app.config import JOBS_DIR, MONGO_DB_NAME


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, mongo_db=None):
        self.db = mongo_db
        JOBS_DIR.mkdir(parents=True, exist_ok=True)

    def save(self, job: dict) -> None:
        if self.db is not None:
            doc = {k: v for k, v in job.items() if k != "findings"}
            self.db["jobs"].update_one({"job_id": job["job_id"]}, {"$set": doc}, upsert=True)
            for f in job.get("findings", []):
                self.db["findings"].update_one({"job_id": job["job_id"], "claim_id": f["claim_id"]},
                                               {"$set": {**f, "job_id": job["job_id"]}}, upsert=True)
        (JOBS_DIR / f"{job['job_id']}.json").write_text(json.dumps(job, indent=1, default=str), encoding="utf-8")

    def get(self, job_id: str) -> Optional[dict]:
        path = JOBS_DIR / f"{job_id}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.db is not None:
            job = self.db["jobs"].find_one({"job_id": job_id}, {"_id": 0})
            if job:
                job["findings"] = list(self.db["findings"].find({"job_id": job_id}, {"_id": 0}))
            return job
        return None

    def recent(self, limit: int = 20) -> list[dict]:
        files = sorted(JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        out = []
        for p in files:
            j = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: j.get(k) for k in ("job_id", "status", "created_at", "prompt", "summary")}
                       | {"response_preview": (j.get("response") or "")[:140]})
        return out


class JobManager:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        mongo_db = None
        if getattr(pipeline.store, "backend", "") == "mongo":
            mongo_db = pipeline.store.client[MONGO_DB_NAME]
        self.store = JobStore(mongo_db)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="validator")
        self.subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self.live: dict[str, dict] = {}
        self.lock = threading.Lock()

    def submit(self, response: str, prompt: Optional[str] = None) -> dict:
        job = {"job_id": uuid.uuid4().hex[:12], "status": "queued", "created_at": _now(), "prompt": prompt,
               "response": response, "findings": [], "summary": None}
        self.live[job["job_id"]] = job
        self.store.save(job)
        self.executor.submit(self._run, job)
        return job

    def run_sync(self, response: str, prompt: Optional[str] = None) -> dict:
        job = self.submit(response, prompt)
        self.executor.submit(lambda: None).result()  # single FIFO worker: returns once the job has run
        return self.get(job["job_id"])

    def get(self, job_id: str) -> Optional[dict]:
        return self.live.get(job_id) or self.store.get(job_id)

    def _run(self, job: dict) -> None:
        job["status"] = "running"
        job["started_at"] = _now()
        self._publish(job["job_id"], {"type": "status", "status": "running"})

        def on_finding(finding: dict) -> None:
            job["findings"].append(finding)
            self._publish(job["job_id"], {"type": "finding", "finding": finding})

        try:
            result = self.pipeline.validate(job["response"], job.get("prompt"), on_finding=on_finding)
            job.update(status="done", summary=result["summary"], claims=result["claims"],
                       model_versions=result["model_versions"], elapsed_seconds=result["elapsed_seconds"],
                       finished_at=_now())
        except Exception as exc:  # report the failure to the client instead of hanging
            job.update(status="failed", error=f"{exc.__class__.__name__}: {exc}", finished_at=_now())
        self.store.save(job)
        self._publish(job["job_id"], {"type": "done", "status": job["status"], "summary": job.get("summary"),
                                      "error": job.get("error")})

    # ---- WebSocket fan-out --------------------------------------------------------------------
    def subscribe(self, job_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self.lock:
            self.subscribers.setdefault(job_id, []).append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self.lock:
            self.subscribers[job_id] = [(l, x) for l, x in self.subscribers.get(job_id, []) if x is not q]

    def _publish(self, job_id: str, event: dict) -> None:
        with self.lock:
            subs = list(self.subscribers.get(job_id, []))
        for loop, q in subs:
            loop.call_soon_threadsafe(q.put_nowait, event)
