import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'

const VERDICTS = {
  supported: { label: 'Supported', cls: 'ok' },
  contradicted: { label: 'Contradicted', cls: 'bad' },
  misattributed: { label: 'Misattributed', cls: 'warn' },
  unverifiable: { label: 'Unverifiable', cls: 'muted' },
}
const DOMAINS = {
  product_specs: 'Product spec',
  internal_departments: 'Internal dept',
  external_bodies: 'External body',
}
const TYPES = {
  wrong_value: 'wrong value',
  outdated: 'outdated revision',
  fabricated: 'no evidence',
  misattributed: 'wrong source',
  out_of_scope: 'other model',
}

async function api(path, options) {
  const res = await fetch(path, options)
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}

function wsUrl(path) {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}${path}`
}

export default function App() {
  const [tab, setTab] = useState('validate')
  const [health, setHealth] = useState(null)

  useEffect(() => {
    let timer
    const poll = () =>
      api('/health')
        .then((h) => {
          setHealth(h)
          if (h.status !== 'ok') timer = setTimeout(poll, 3000)
        })
        .catch(() => {
          setHealth({ status: 'offline' })
          timer = setTimeout(poll, 3000)
        })
    poll()
    return () => clearTimeout(timer)
  }, [])

  return (
    <div className="app">
      <header className="top">
        <div>
          <h1>iPhone Claim Validator</h1>
          <p className="sub">Hallucination detection for LLM answers about the iPhone 17 knowledge base</p>
        </div>
        <Status health={health} />
      </header>
      <nav className="tabs" role="tablist">
        {[
          ['validate', 'Validate a response'],
          ['patterns', 'Lookup patterns'],
          ['history', 'History'],
        ].map(([id, label]) => (
          <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
      </nav>
      <main>
        {tab === 'validate' && <Validate ready={health?.status === 'ok'} />}
        {tab === 'patterns' && <Patterns ready={health?.status === 'ok'} />}
        {tab === 'history' && <History onOpen={() => setTab('validate')} />}
      </main>
      <footer>Knowledge base: synthetic research data, not actual Foxconn or Apple records.</footer>
    </div>
  )
}

function Status({ health }) {
  if (!health) return <span className="pill muted">connecting…</span>
  if (health.status === 'offline') return <span className="pill bad">API offline</span>
  if (health.status !== 'ok') return <span className="pill warn">loading models…</span>
  const kb = health.knowledge_base || {}
  return (
    <div className="status">
      <span className="pill ok">ready</span>
      <span className="meta">
        store: <b>{health.store}</b> · {kb.documents} docs · {kb.facts} facts · {kb.passages} passages
      </span>
    </div>
  )
}

/* ------------------------------------------------------------------ validate */

let openJobFromHistory = null

function Validate({ ready }) {
  const [samples, setSamples] = useState([])
  const [prompt, setPrompt] = useState('')
  const [response, setResponse] = useState('')
  const [job, setJob] = useState(null)
  const [findings, setFindings] = useState([])
  const [summary, setSummary] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)
  const [selected, setSelected] = useState(null)
  const wsRef = useRef(null)

  useEffect(() => {
    api('/api/v1/samples').then(setSamples).catch(() => {})
    openJobFromHistory = (j) => {
      setPrompt(j.prompt || '')
      setResponse(j.response || '')
      setJob(j)
      setFindings(j.findings || [])
      setSummary(j.summary)
      setSelected((j.findings || [])[0]?.claim_id ?? null)
    }
    return () => {
      openJobFromHistory = null
      wsRef.current?.close()
    }
  }, [])

  const run = async () => {
    setError(null)
    setFindings([])
    setSummary(null)
    setSelected(null)
    setRunning(true)
    try {
      const j = await api('/api/v1/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ response, prompt: prompt || null }),
      })
      setJob(j)
      wsRef.current?.close()
      const ws = new WebSocket(wsUrl(j.stream))
      wsRef.current = ws
      ws.onmessage = (msg) => {
        const ev = JSON.parse(msg.data)
        if (ev.type === 'finding') {
          setFindings((prev) => (prev.some((f) => f.claim_id === ev.finding.claim_id) ? prev : [...prev, ev.finding]))
          setSelected((s) => s ?? ev.finding.claim_id)
        } else if (ev.type === 'done') {
          setSummary(ev.summary)
          setRunning(false)
          if (ev.error) setError(ev.error)
        } else if (ev.type === 'error') {
          setError(ev.detail)
          setRunning(false)
        }
      }
      ws.onerror = () => {
        setError('Lost the connection to the validator.')
        setRunning(false)
      }
    } catch (e) {
      setError(String(e.message || e))
      setRunning(false)
    }
  }

  const current = findings.find((f) => f.claim_id === selected)

  return (
    <div className="validate">
      <section className="card input">
        <div className="row between">
          <h2>LLM response</h2>
          {samples.length > 0 && (
            <select
              aria-label="Load a sample"
              value=""
              onChange={(e) => {
                const s = samples[Number(e.target.value)]
                if (s) {
                  setPrompt(s.prompt)
                  setResponse(s.response)
                }
              }}
            >
              <option value="">Load a sample…</option>
              {samples.map((s, i) => (
                <option key={i} value={i}>
                  {s.title}
                </option>
              ))}
            </select>
          )}
        </div>
        <label>
          Prompt <span className="hint">(optional)</span>
          <input value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="What the user asked the LLM" />
        </label>
        <label>
          Response to validate
          <textarea value={response} onChange={(e) => setResponse(e.target.value)} rows={7} placeholder="Paste the LLM answer here" />
        </label>
        <div className="row">
          <button className="primary" disabled={!ready || running || !response.trim()} onClick={run}>
            {running ? 'Validating…' : 'Validate'}
          </button>
          {job && summary && (
            <span className="exports">
              Export:{' '}
              <a href={`/api/v1/jobs/${job.job_id}/export?format=json`}>JSON</a> ·{' '}
              <a href={`/api/v1/jobs/${job.job_id}/export?format=pdf`}>PDF</a>
            </span>
          )}
        </div>
        {error && <p className="error">{error}</p>}
      </section>

      {(findings.length > 0 || running) && (
        <>
          <Summary summary={summary} findings={findings} running={running} />
          <div className="results">
            <section className="card claims" aria-label="Claims">
              <h2>Claims {running && <span className="spinner" aria-hidden />}</h2>
              <ul>
                {findings.map((f) => (
                  <ClaimRow key={f.claim_id} f={f} active={f.claim_id === selected} onClick={() => setSelected(f.claim_id)} />
                ))}
              </ul>
            </section>
            <section className="card evidence" aria-label="Evidence">
              {current ? <Evidence f={current} /> : <p className="hint">Select a claim to see its evidence.</p>}
            </section>
          </div>
        </>
      )}
    </div>
  )
}

function Summary({ summary, findings, running }) {
  const counts = useMemo(() => {
    const c = {}
    findings.forEach((f) => (c[f.verdict] = (c[f.verdict] || 0) + 1))
    return c
  }, [findings])
  const trust = summary?.trust_score
  return (
    <section className="card summary">
      <div className="trust">
        <span className="big">{trust != null ? Math.round(trust * 100) : '–'}</span>
        <span className="lbl">trust score{running ? ' (running)' : ''}</span>
      </div>
      <div className="counts">
        {Object.entries(VERDICTS).map(([k, v]) => (
          <div key={k} className={`count ${v.cls}`}>
            <span className="n">{counts[k] || 0}</span>
            <span className="lbl">{v.label}</span>
          </div>
        ))}
      </div>
      {summary && (
        <div className={`risk ${summary.risk_level}`}>
          risk: <b>{summary.risk_level}</b> · {summary.hallucinated_claims} of {summary.claims} claims flagged
        </div>
      )}
    </section>
  )
}

function ClaimRow({ f, active, onClick }) {
  const v = VERDICTS[f.verdict] || VERDICTS.unverifiable
  return (
    <li>
      <button className={`claim ${active ? 'active' : ''}`} onClick={onClick}>
        <div className="row between">
          <span className={`pill ${v.cls}`}>{v.label}</span>
          <span className="badges">
            {f.hallucination_type && <span className="tag">{TYPES[f.hallucination_type] || f.hallucination_type}</span>}
            {f.domain && <span className="tag domain">{DOMAINS[f.domain] || f.domain}</span>}
          </span>
        </div>
        <p className="text">{f.claim}</p>
        <TrustBar value={f.trust_score} />
      </button>
    </li>
  )
}

function TrustBar({ value }) {
  const pct = Math.round((value ?? 0) * 100)
  const cls = pct >= 70 ? 'ok' : pct >= 40 ? 'warn' : 'bad'
  return (
    <div className="trustbar" title={`trust ${pct}%`}>
      <div className={`fill ${cls}`} style={{ width: `${pct}%` }} />
      <span>trust {pct}%</span>
    </div>
  )
}

function Evidence({ f }) {
  const v = VERDICTS[f.verdict] || VERDICTS.unverifiable
  return (
    <div>
      <div className="row between">
        <span className={`pill ${v.cls}`}>{v.label}</span>
        <span className="meta">
          confidence {Math.round(f.confidence * 100)}% · path: {f.path}
        </span>
      </div>
      <p className="claimtext">{f.claim}</p>
      <p className="explain">{f.explanation}</p>
      {f.suggested_correction && (
        <div className="correction">
          <b>Suggested correction</b>
          <p>{f.suggested_correction}</p>
        </div>
      )}
      {f.asserted_sources?.length > 0 && <p className="meta">Credited source: {f.asserted_sources.join(', ')}</p>}
      <h3>Evidence</h3>
      {(f.evidence || []).length === 0 && <p className="hint">No evidence passage was found in the knowledge base.</p>}
      <ol className="evlist">
        {(f.evidence || []).map((e) => (
          <li key={e.evidence_id} className={`ev ${e.relation}`}>
            <div className="row between">
              <span className="tag">{e.relation}</span>
              <span className="meta">
                {e.document_id} · {e.source_entity} · {DOMAINS[e.bucket] || e.bucket}
                {e.is_current === false && ' · superseded'}
              </span>
            </div>
            <p>{e.matched_text || e.text}</p>
            {e.document_title && <p className="meta">{e.document_title}{e.relative_path ? ` — ${e.relative_path}` : ''}</p>}
            <p className="scores">
              {Object.entries(e.scores || {}).map(([k, val]) => (
                <span key={k}>
                  {k}: {typeof val === 'number' ? val.toFixed(2) : String(val)}
                </span>
              ))}
            </p>
          </li>
        ))}
      </ol>
    </div>
  )
}

/* ------------------------------------------------------------------ patterns */

function Patterns({ ready }) {
  const [q, setQ] = useState('What is the battery pass rate?')
  const [res, setRes] = useState(null)
  const [err, setErr] = useState(null)
  const go = async () => {
    setErr(null)
    try {
      setRes(
        await api('/api/v1/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q, k: 5 }),
        }),
      )
    } catch (e) {
      setErr(String(e.message || e))
    }
  }
  const cols = [
    ['lookup', '1 · Lookup', 'Exact attribute + subject match on the facts table (MongoDB find on attribute_keys)'],
    ['keyword', '2 · Inverted index', 'BM25 keyword ranking (Atlas Search / Lucene)'],
    ['vector', '3 · Vector', 'Embedding cosine similarity (Atlas $vectorSearch)'],
    ['hybrid', 'Hybrid (RRF)', 'Reciprocal-rank fusion of 2 and 3, used by the verifier'],
  ]
  return (
    <div>
      <section className="card">
        <h2>Compare the three lookup patterns</h2>
        <p className="hint">
          The same query against each retrieval pattern. Vector search often ranks a near-identical fact for the wrong
          component (camera vs. battery) first; the lookup pattern matches attribute <i>and</i> subject.
        </p>
        <div className="row">
          <input value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} aria-label="Query" />
          <button className="primary" disabled={!ready} onClick={go}>
            Search
          </button>
        </div>
        {err && <p className="error">{err}</p>}
      </section>
      {res && (
        <div className="patterns">
          {cols.map(([k, title, desc]) => (
            <section key={k} className="card">
              <h3>{title}</h3>
              <p className="hint">{desc}</p>
              <ol className="evlist">
                {(res[k] || []).map((r, i) => (
                  <li key={i} className="ev">
                    <span className="meta">
                      {r.document_id} · score {r.score}
                      {r.attribute_coverage != null && ` · attr ${r.attribute_coverage} · subject ${r.subject}`}
                    </span>
                    <p>{r.text}</p>
                  </li>
                ))}
                {(res[k] || []).length === 0 && <p className="hint">no match</p>}
              </ol>
            </section>
          ))}
        </div>
      )}
    </div>
  )
}

/* ------------------------------------------------------------------ history */

function History({ onOpen }) {
  const [jobs, setJobs] = useState(null)
  useEffect(() => {
    api('/api/v1/jobs').then(setJobs).catch(() => setJobs([]))
  }, [])
  if (jobs === null) return <p className="hint">Loading…</p>
  if (jobs.length === 0) return <p className="hint">No validation jobs yet.</p>
  return (
    <section className="card">
      <h2>Recent jobs</h2>
      <table className="history">
        <thead>
          <tr>
            <th>When</th>
            <th>Response</th>
            <th>Claims</th>
            <th>Flagged</th>
            <th>Trust</th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr
              key={j.job_id}
              tabIndex={0}
              onClick={async () => {
                const full = await api(`/api/v1/jobs/${j.job_id}`)
                onOpen()
                setTimeout(() => openJobFromHistory?.(full), 0)
              }}
            >
              <td>{(j.created_at || '').slice(0, 16).replace('T', ' ')}</td>
              <td>{j.response_preview}</td>
              <td>{j.summary?.claims ?? '–'}</td>
              <td>{j.summary?.hallucinated_claims ?? '–'}</td>
              <td>{j.summary?.trust_score != null ? Math.round(j.summary.trust_score * 100) : '–'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
