# Application Setup

How to install, run and test the application on a new computer. These steps were checked on a clean
copy of the project archive: Windows 11, Python 3.12.7, Node.js 22.14, CPU only, no MongoDB.

**MongoDB Atlas is optional.** Without it, the app keeps the knowledge base in memory and gives the
same verdicts. Atlas only adds database-backed search and stores the job history there (step 8).

## 1. Prerequisites

| Requirement | Version / notes |
|---|---|
| Python | **3.12** (tested with 3.12.7). The pinned `torch==2.14.1` needs 3.12. |
| Node.js + npm | Node 18 or newer (tested with 22.14 / npm 11.1). Needed only to build the dashboard. |
| Internet | Needed on first install and first start: pip packages (~1 GB) and two Hugging Face models (~200 MB) |
| Hardware | ~4 GB free RAM, ~2 GB disk. No GPU needed. |
| MongoDB Atlas | Optional. A free (M0) cluster is enough. |

No API keys or paid services are needed. The models run locally.

## 2. Unzip the project

Extract the archive and open a terminal **inside the `hallucination-detection` folder**. Run every
command below from that folder, because the dataset path in `.env` is relative to it.

The synthetic dataset is already in `data/raw/foxconn synthetic data/`. Nothing needs to be
downloaded for it.

## 3. Create the Python environment

**Windows (PowerShell)**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # Linux; on macOS use plain: pip install torch==2.14.1
.venv/bin/python -m pip install -r requirements.txt
```

The torch line installs the CPU build, which is smaller than the default build. On a machine with
a GPU, `pip install -r requirements.txt` alone also works.

## 4. Create the `.env` file

```powershell
Copy-Item .env.example .env        # macOS/Linux: cp .env.example .env
```

The defaults work as they are:

| Variable | Default | Purpose |
|---|---|---|
| `DATASET_ROOT` | `./data/raw/foxconn synthetic data` | dataset folder (relative to the project folder) |
| `MONGODB_URI` | commented out | leave it off to run in memory; set it for Atlas (step 8) |
| `MONGO_DB_NAME` | `foxconn_iphone_kb` | Atlas database name |
| `STORE_BACKEND` | `auto` | `auto` = Atlas if configured and reachable, else in memory; `local` forces in memory |
| `NLI_MODEL_NAME` | `cross-encoder/nli-deberta-v3-small` | NLI model; the frozen config in `experiments/verification/verifier_config.json` takes priority |

The remaining variables are used only by the first-version endpoints. `.env` is listed in
`.gitignore`; never commit it.

## 5. Build the dashboard

```powershell
cd frontend
npm install
npm run build
cd ..
```

This creates `frontend/dist/`, which the backend serves at `/`. `npm install` may print
deprecation warnings; they do not matter.

## 6. Start the application

**Windows**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```
**macOS / Linux**
```bash
.venv/bin/python -m uvicorn app.main:app --port 8000
```

The first start takes **1–3 minutes**: it downloads the two models and embeds the 1,564 knowledge
base passages. Later starts reuse the cache in `.cache/` and take 30–60 seconds. A warning about
unauthenticated Hugging Face requests is harmless.

The server is ready when http://127.0.0.1:8000/health returns:
```json
{"status":"ok","store":"local","embedding_model":"all-MiniLM-L6-v2",
 "knowledge_base":{"documents":188,"facts":472,"passages":1564, ...}}
```
`"store"` is `"local"` (in memory) or `"mongo"` (Atlas). Stop the server with **Ctrl+C**.

## 7. Open the dashboard and test with a sample input

Open **http://127.0.0.1:8000** in a browser. The API documentation is at
http://127.0.0.1:8000/docs.

The dashboard has three tabs:

- **Validate a response**: paste an LLM answer, or pick one from the sample list, and click Validate. Claims
  appear one by one with a verdict badge, a trust score, the evidence and a suggested correction.
  Export the result as JSON or PDF.
- **Lookup patterns**: type a query, e.g. `battery pass rate`. It shows the results of exact lookup,
  BM25 keyword search, vector search and the hybrid combination side by side.
- **History**: recent validation jobs.

**Sample input.** Paste this into the Validate a response tab:

> The iPhone 17 features a 6.3-inch OLED display with a 120 Hz refresh rate. It is powered by the A19
> chip with a 6-core CPU. The battery is rated at 4,000 mAh. According to the Packaging department,
> the battery quality report shows an overall pass rate of 97.8%. The iPhone 17 Pro has a titanium
> frame.

**Expected result** (7 claims, response trust 0.58, risk *high*):

| Claim | Verdict | Why |
|---|---|---|
| 6.3-inch display / OLED display / 120 Hz refresh rate | Supported (×3) | matches the display specification |
| A19 chip with a 6-core CPU | Supported | matches the processor specification |
| battery rated at 4,000 mAh | **Contradicted** (wrong value) | the KB says 3600 mAh (PSP-IP17-BAT-001) |
| according to the Packaging department … 97.8% | **Misattributed** | the value is right, but the source is QA/QC (PSP-IP17-BAT-002) |
| iPhone 17 Pro has a titanium frame | **Unverifiable** (out of scope) | the KB covers only the base iPhone 17 |

The same check from the command line (PowerShell):
```powershell
$body = @{ response = "The battery is rated at 4,000 mAh. The iPhone 17 Pro has a titanium frame." } | ConvertTo-Json
$r = Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/validate -Method Post -ContentType "application/json" -Body $body
$r.findings | Select-Object claim, verdict, trust_score, suggested_correction
```

## 8. Optional: connect MongoDB Atlas

1. Create a free M0 cluster at https://cloud.mongodb.com.
2. Under **Database Access**, add a user with `readWrite` access. Under **Network Access**, add your
   IP address.
3. Copy the connection string (Connect → Drivers → Python). In `.env`, uncomment `MONGODB_URI` and
   paste the string there.
4. Load the knowledge base and create the indexes. This only adds data: every write is an upsert,
   and nothing is dropped.
   ```powershell
   .\.venv\Scripts\python.exe scripts\setup_mongo.py --inspect   # read-only: lists what is already there
   .\.venv\Scripts\python.exe scripts\setup_mongo.py             # loads 188 docs, 472 facts, 1,564 passages with embeddings
   ```
   It creates two search indexes, `evidence_text` (Atlas Search) and `evidence_vector` (Vector
   Search), and waits until both are ready, usually 1–3 minutes. An M0 cluster allows three search
   indexes.
5. Restart the server. `/health` should now show `"store": "mongo"`.
6. To view the embeddings in Atlas, go to Browse Collections → `foxconn_iphone_kb` → `evidence`. In
   each document, the `embedding` field is an array of 384 numbers.

If `/health` still shows `"local"`, the server log explains why. The usual cause is an SSL handshake
error, which means the IP address is not on the Network Access list or the cluster is paused.

More details are in [`docs/MONGODB.md`](docs/MONGODB.md).

## 9. Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests                  # 51 unit/regression tests, ~10 s
# with the server running, in a second terminal:
.\.venv\Scripts\python.exe scripts\smoke_api.py             # end-to-end checks: jobs, WebSocket, exports, errors
```

`smoke_api.py` prints one line per check and ends with `all checks passed`. To reproduce the
evaluation, see [`docs/EVALUATION.md`](docs/EVALUATION.md); a full run takes about 20 minutes on a CPU:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py --stage test   # frozen config; writes a report to experiments/verification/results/
```

## 10. Frontend development mode (optional)

For live reload while editing the dashboard, keep the backend running on port 8000 and run:
```powershell
cd frontend; npm run dev
```
Then open http://localhost:5173. API calls are forwarded to port 8000.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/` shows JSON saying "build it with: cd frontend && npm run build" | the dashboard is not built; run step 5 and restart the server |
| `/health` returns `{"status":"loading"}` | the models are still loading; wait |
| `Address already in use` / port 8000 busy | use another port, e.g. `--port 8010` |
| `/health` shows `"documents": 0`, or every claim is *unverifiable* | the dataset was not found: start the server from the `hallucination-detection` folder, or set an absolute `DATASET_ROOT` in `.env` |
| pip cannot find `torch==2.14.1` | the Python version is not 3.12 |
| `"store": "local"` although `MONGODB_URI` is set | Atlas Network Access, a paused cluster, or `setup_mongo.py` not run yet (see step 8) |
