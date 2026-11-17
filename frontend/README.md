# Dashboard (React + Vite)

A single-page dashboard for the validator. All of the UI is in `src/App.jsx`, with styles in
`src/App.css`.

| Tab | What it does | API used |
|---|---|---|
| Validate a response | submit an LLM answer (or a sample), stream the findings live, export JSON/PDF | `POST /api/v1/jobs`, `WS /ws/jobs/{id}`, `GET /api/v1/samples`, `/api/v1/jobs/{id}/export` |
| Lookup patterns | compare exact lookup, BM25, vector search and hybrid for one query | `POST /api/v1/search` |
| History | recent jobs; click one to reopen it | `GET /api/v1/jobs` |

The header shows the backend status from `GET /health`: the store (local or mongo) and the
knowledge-base size.

```powershell
npm install
npm run build      # creates dist/, which FastAPI serves at http://127.0.0.1:8000
npm run dev        # live reload at http://localhost:5173; /api, /health and /ws are forwarded to :8000
```
