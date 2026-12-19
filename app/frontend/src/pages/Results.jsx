import { useCallback, useEffect, useRef, useState } from 'react'
import { api, isAbort } from '../api/client.js'
import { DataTable } from '../components/DataTable.jsx'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { useOnReconnect } from '../state/health.jsx'
import './Results.css'

const ORDER = ['T1', 'T2', 'T5', 'T6']

// "Table T2. Cross-generator accuracy (%) ... rest" -> {title, details}
// The title is the first sentence (or the part before the first colon), cut at a comma if long.
const ABBREV = /\b(al|e\.g|i\.e|vs|approx|cf|fig|no)$/i
function splitCaption(key, caption = '') {
  const text = caption.replace(new RegExp(`^\\s*\\**Table\\s+${key}\\.?\\**\\s*`, 'i'), '').trim()
  let end = -1
  for (const m of text.matchAll(/[.:](?=\s|$)/g)) {
    if (!ABBREV.test(text.slice(0, m.index))) {
      end = m.index
      break
    }
  }
  let title = end < 0 ? text : text.slice(0, end)
  let details = end < 0 ? '' : text.slice(end + 1).trim()
  if (title.length > 90) {
    const comma = title.indexOf(', ', 30)
    if (comma > 0) {
      details = `${title.slice(comma + 2)}. ${details}`.trim()
      title = title.slice(0, comma)
    }
  }
  return { title: title || `Table ${key}`, details }
}

let cached = null

export function Results() {
  const [data, setData] = useState(cached)
  const [error, setError] = useState(null)
  const [attempt, setAttempt] = useState(0)
  const [zoom, setZoom] = useState(null)

  useEffect(() => {
    if (cached && attempt === 0) return undefined
    const ctrl = new AbortController()
    setError(null)
    api
      .results({ signal: ctrl.signal })
      .then((d) => {
        if (!d || typeof d.tables !== 'object') throw new Error('bad results')
        cached = d
        setData(d)
      })
      .catch((err) => !isAbort(err) && setError(err))
    return () => ctrl.abort()
  }, [attempt])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  useOnReconnect(() => {
    if (error?.kind === 'offline') retry()
  })
  const keys = data ? [...ORDER.filter((k) => data.tables[k]), ...Object.keys(data.tables).filter((k) => !ORDER.includes(k))] : []
  const figures = Array.isArray(data?.figures) ? data.figures : []

  const jump = (id) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  return (
    <div className="page results">
      <header className="results__head">
        <p className="micro">Results</p>
        <h1 className="page-title">Tables and figures</h1>
        <p className="page-lead">
          Every number on this page comes from the backend (<span className="mono">GET /api/results</span>), which
          reads the tables the report scripts rebuilt from the run folders.
        </p>
      </header>

      {error && <ErrorBanner error={error.kind ? error : { message: 'The results could not be read.' }} onRetry={retry} />}
      {!data && !error && <p className="results__loading">Loading the results…</p>}

      {data && (
        <>
          <nav className="results__nav" aria-label="Jump to">
            {keys.map((k) => (
              <button key={k} type="button" className="chip" onClick={() => jump(`table-${k}`)}>
                {k}
              </button>
            ))}
            {figures.length > 0 && (
              <button type="button" className="chip" onClick={() => jump('figures')}>
                Figures
              </button>
            )}
          </nav>

          {keys.map((k) => {
            const table = data.tables[k]
            const { title, details } = splitCaption(k, table.caption)
            return (
              <section key={k} id={`table-${k}`} className="results__section">
                <div className="results__title">
                  <span className="results__key mono">{k}</span>
                  <h2>{title}</h2>
                </div>
                {details && (
                  <details className="results__details">
                    <summary>What this table shows</summary>
                    <p>{details}</p>
                  </details>
                )}
                <DataTable table={table} label={`Table ${k}`} />
              </section>
            )
          })}

          {figures.length > 0 && (
            <section id="figures" className="results__section">
              <div className="results__title">
                <span className="results__key mono">Fig</span>
                <h2>Figures</h2>
              </div>
              <ul className="results__figs">
                {figures.map((f) => (
                  <li key={f.name}>
                    <button type="button" className="fig" onClick={() => setZoom(f)}>
                      <span className="fig__frame">
                        <img src={f.url} alt={f.caption || f.name} loading="lazy" />
                      </span>
                      <span className="fig__cap">{f.caption || f.name}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}

      <Lightbox figure={zoom} onClose={() => setZoom(null)} />
    </div>
  )
}

function Lightbox({ figure, onClose }) {
  const ref = useRef(null)
  useEffect(() => {
    const d = ref.current
    if (!d) return
    if (figure && !d.open) d.showModal()
    if (!figure && d.open) d.close()
  }, [figure])
  return (
    <dialog
      ref={ref}
      className="lightbox"
      onClose={onClose}
      onClick={(e) => e.target === e.currentTarget && onClose()}
      aria-label={figure?.caption || figure?.name || 'Figure'}
    >
      {figure && (
        <figure>
          <img src={figure.url} alt={figure.caption || figure.name} />
          <figcaption>
            <span>{figure.caption || figure.name}</span>
            <button type="button" className="btn btn--ghost" onClick={onClose}>
              Close
            </button>
          </figcaption>
        </figure>
      )}
    </dialog>
  )
}
