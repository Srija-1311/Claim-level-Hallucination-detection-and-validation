import asyncio
import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import REPO_ROOT
from app.models.schemas import VectorSearchRequest, VectorSearchResponse

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
SAMPLES_PATH = REPO_ROOT / "experiments" / "verification" / "datasets" / "demo_samples.json"

state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from app.jobs import JobManager
    from app.verify.pipeline import Pipeline

    pipeline = await asyncio.to_thread(Pipeline.build)
    state["pipeline"] = pipeline
    state["jobs"] = JobManager(pipeline)
    yield
    state["jobs"].executor.shutdown(wait=False)


app = FastAPI(
    title="iPhone Product Information Hallucination Validator",
    version="2.0.0",
    description=(
        "Extracts claims from an LLM answer about the (synthetic) iPhone 17, retrieves evidence with "
        "lookup + inverted-index + vector search over MongoDB/in-memory stores, and labels each claim "
        "supported / contradicted / misattributed / unverifiable with evidence and a trust score."
    ),
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class ValidateRequest(BaseModel):
    response: str = Field(..., min_length=1, max_length=20000, description="The LLM answer to validate")
    prompt: Optional[str] = Field(default=None, max_length=4000, description="The prompt that produced it")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


def _pipeline():
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="The validator is still loading.")
    return state["pipeline"]


@app.get("/health")
def health():
    p = state.get("pipeline")
    if p is None:
        return {"status": "loading"}
    return {"status": "ok", "store": p.backend, "embedding_model": p.embedding_model,
            "knowledge_base": p.store.kb.stats() if hasattr(p.store, "kb") else None}


@app.get("/api/v1/kb/stats")
def kb_stats():
    p = _pipeline()
    return {"store": p.backend, **p.store.kb.stats()}


@app.post("/api/v1/validate")
async def validate(req: ValidateRequest):
    """Run one job to completion and return it (claims, findings, evidence, summary)."""
    _pipeline()
    return await asyncio.to_thread(state["jobs"].run_sync, req.response, req.prompt)


@app.post("/api/v1/jobs", status_code=202)
def submit_job(req: ValidateRequest):
    _pipeline()
    job = state["jobs"].submit(req.response, req.prompt)
    return {"job_id": job["job_id"], "status": job["status"], "stream": f"/ws/jobs/{job['job_id']}"}


@app.get("/api/v1/jobs")
def list_jobs(limit: int = 20):
    _pipeline()
    return state["jobs"].store.recent(min(max(limit, 1), 100))


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str):
    _pipeline()
    job = state["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job")
    return job


@app.get("/api/v1/jobs/{job_id}/export")
def export_job(job_id: str, format: str = "json"):
    _pipeline()
    job = state["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job")
    if format == "json":
        return Response(json.dumps(job, indent=1, default=str), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="validation-{job_id}.json"'})
    if format == "pdf":
        from app.report import job_pdf

        return Response(job_pdf(job), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="validation-{job_id}.pdf"'})
    raise HTTPException(status_code=400, detail="format must be json or pdf")


@app.websocket("/ws/jobs/{job_id}")
async def job_stream(ws: WebSocket, job_id: str):
    await ws.accept()
    jobs = state.get("jobs")
    job = jobs.get(job_id) if jobs else None
    if not job:
        await ws.send_json({"type": "error", "detail": "Unknown job"})
        await ws.close()
        return
    q = jobs.subscribe(job_id)   # subscribe before the snapshot so no finding falls in between
    try:
        replayed = set()
        for f in list(job.get("findings", [])):
            replayed.add(f["claim_id"])
            await ws.send_json({"type": "finding", "finding": f})
        if job["status"] in {"done", "failed"}:
            await ws.send_json({"type": "done", "status": job["status"], "summary": job.get("summary"),
                                "error": job.get("error")})
            return
        while True:
            event = await q.get()
            if event["type"] == "finding" and event["finding"]["claim_id"] in replayed:
                continue
            await ws.send_json(event)
            if event["type"] == "done":
                return
    except WebSocketDisconnect:
        pass
    finally:
        jobs.unsubscribe(job_id, q)
        try:
            await ws.close()
        except RuntimeError:
            pass


@app.post("/api/v1/search")
def search(req: SearchRequest):
    """Side-by-side view of the three lookup patterns for one query (and their fusion)."""
    from app.kb.sources import strip_attribution
    from app.verify.claims import Claim

    p = _pipeline()
    store, verifier = p.store, p.verifier
    claim = Claim("q", req.query, req.query, 0)
    core = strip_attribution(req.query) or req.query
    cands = sorted(verifier._candidates(claim, core), key=lambda c: -(2 * c.attr + c.subj_rel + 0.5 * c.scope_overlap))
    lookup = [{"document_id": c.fact["document_id"], "text": c.fact["sentence"], "score": round(c.score, 3),
               "attribute": c.fact["attribute"], "attribute_coverage": round(c.attr, 2), "subject": c.subj_rel}
              for c in cands[:req.k]]

    def rows(results):
        return [{"document_id": x["document_id"], "text": x["text"], "kind": x["kind"], "bucket": x["bucket"],
                 "score": round(s, 4)} for x, s in results]

    return {"query": req.query,
            "lookup": lookup,
            "keyword": rows(store.keyword_search(core, req.k)),
            "vector": rows(store.vector_search(core, req.k)),
            "hybrid": rows(store.hybrid_search(core, req.k))}


@app.get("/api/v1/samples")
def samples():
    if SAMPLES_PATH.exists():
        return json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    return []


# ---- endpoints from the first version (kept for the original ingestion workflow) ------------
@app.post("/api/v1/structured/ingest")
def ingest_structured():
    from app.services.structured_loader import load_structured_mongo

    try:
        return load_structured_mongo()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/vector/ingest")
def ingest_documents():
    from app.services.ingestion_service import run_ingestion

    try:
        return run_ingestion()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/vector/index")
def create_index():
    from app.services.vector_index import ensure_vector_index

    try:
        return ensure_vector_index()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/vector/search", response_model=VectorSearchResponse)
def vector_search(request: VectorSearchRequest):
    from app.services.vector_search_service import search_vectors

    try:
        return search_vectors(query=request.query, top_k=request.top_k, bucket=request.bucket)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---- dashboard (built React app) -----------------------------------------------------------------
if (FRONTEND_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "iPhone hallucination validator", "docs": "/docs",
                "dashboard": "build it with: cd frontend && npm run build"}
