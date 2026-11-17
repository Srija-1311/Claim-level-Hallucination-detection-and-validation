# MongoDB Atlas

**Status (checked 2026-10-31).** The project's cluster holds database `foxconn_iphone_kb` with:
- 188 documents, 472 facts and 1,564 evidence passages, all with embeddings;
- 546 eval claims;
- the jobs and findings from past validations.

Both search indexes, `evidence_text` (Atlas Search) and `evidence_vector` (Vector Search), are
READY. On 245/245 dev claims, the verdicts on Atlas match the in-memory store, and the API smoke
test passes with `"store": "mongo"`. The `document_chunks` collection comes from the first
version; it is empty and unused.

Atlas is **optional**. The verifier runs fully without a database (the in-memory store). When Atlas
is configured, it serves all three lookup patterns and stores jobs and findings. Nothing in this
project drops data: every write is an upsert, and collections the project does not use are left
alone.

## Collections

| Collection | Key | Contents | Indexes |
|---|---|---|---|
| `products` | `product_id` | IP17 master record | unique |
| `documents` | `document_id` | 188 source documents: bucket, source entity, type, revision, path | unique |
| `facts` | `fact_id` | 472 Parameter / Value / Unit facts + `attribute_keys` | `lookup` = (`product_id`, `attribute_keys`): **pattern 1** |
| `evidence` | `passage_id` | fact sentences + prose passages + 384-d `embedding` | Atlas Search `evidence_text` (BM25, **pattern 2**); Vector Search `evidence_vector` (cosine; filters on bucket / kind / document_id / status / is_current, **pattern 3**) |
| `jobs`, `findings` | `job_id`, (`job_id`, `claim_id`) | validation runs with evidence IDs, model versions and the prompt | unique / compound |
| `eval_claims` | `claim_id` | the labelled evaluation set (with a dev/test `split` field) | unique |
| `audit_log` | | setup runs and their check results | |

The two search indexes use 2 of the 3 that a free M0 cluster allows.

## Setup steps

Never paste the connection string into a chat or commit it.

1. In Atlas, under **Database Access**, give your user `readWrite` on `foxconn_iphone_kb`. Under
   **Network Access**, add your current IP address.
2. Copy the connection string (Connect → Drivers → Python). In `.env`, uncomment the
   `MONGODB_URI` line and paste it there:
   ```
   MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/
   ```
3. **Inspect first** (read-only). This lists the databases, collections, counts and indexes:
   ```powershell
   .\.venv\Scripts\python.exe scripts\setup_mongo.py --inspect
   ```
   If `facts`, `evidence`, `documents` or `jobs` already hold unrelated data, stop. Set
   `FACTS_COLLECTION` / `EVIDENCE_COLLECTION` in `.env` to other names first.
4. **Load and index:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\setup_mongo.py
   ```
   This upserts the products, documents, facts, evidence and eval_claims, and creates the B-tree
   indexes. It also creates the two search indexes if they are missing, and waits until they can be
   queried (usually 1–3 minutes).
5. **Verify.** The script prints these checks and stores them in `audit_log`:
   * `$vectorSearch` for "iPhone 17 processor" must return `PSP-IP17-PRC-001` in the top 5;
   * the top-5 overlap between Atlas `$vectorSearch` and the in-memory store, for five queries
     (expected 1.0);
   * an exact lookup for "Nominal capacity".

   To re-run only the checks, use `--verify`.
6. **Use it.** Restart the API. `/health` reports `"store": "mongo"`. For a read-only comparison of
   verdicts on Atlas and in memory, run `scripts\check_store_parity.py --split dev` (about 5 minutes).

## Viewing the embeddings in Atlas

1. Go to **Browse Collections** → `foxconn_iphone_kb` → `evidence`. Each document has `text`,
   `document_id`, `bucket`, `kind` and `embedding`. The embedding is shown as `Array (384)`;
   expand it to see the values.
2. The index definitions are under **Search & Vector Search**.
3. When the server uses Atlas, the dashboard's *Lookup patterns* tab runs the same `$vectorSearch`
   live.

## Troubleshooting

`/health` shows `"store": "local"` although `MONGODB_URI` is set: read the server log. An *SSL
handshake failed* error usually means your IP is not on the Network Access list, or the free
cluster is paused or idle. Fix it, or wait a minute, then restart the server.

## Reverting

Everything is in database `foxconn_iphone_kb`, in the collections listed above. To undo, drop those
collections and the two search indexes on `evidence` in the Atlas UI. This is a destructive step.
