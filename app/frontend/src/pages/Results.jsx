// Results: the tables and figures of the report, as GET /api/results sends them.
// Nothing on this page is typed by hand except the page title and the lead.
import { useEffect, useRef, useState } from 'react'
import { DataTable } from '../components/DataTable.jsx'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Headline } from '../components/Headline.jsx'
import { Rich } from '../components/Rich.jsx'
import { Serif } from '../components/Serif.jsx'
import { scrollToId, splitShortName } from '../lib/format.js'
import { useAbout } from '../state/about.js'
import { useResults } from '../state/results.js'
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

// "modelC_clip_lora_loss_curve.png" belongs to Model C. The caption starts with the model
// ("C: CLIP ViT-L/14 + LoRA. Loss curve of the training."): the rest is what the figure shows.
function splitFigure(f) {
  const letter = /^model([A-Z])/.exec(f.name ?? '')?.[1] ?? ''
  const m = /^(.*?)\.\s+(.+)$/.exec(f.caption ?? '')
  const who = m ? m[1] : ''
  const variant = /^([A-Z][^:]*):/.exec(who)?.[1] ?? ''
  let what = m ? m[2] : f.caption || f.name
  // A figure of an experiment ("E3_robustness.png") belongs to no single model, and the backend
  // sends its file name as the caption: turn the name into words.
  const e = /^E(\d+)[a-z]?_(.+?)(\.\w+)?$/.exec(what ?? '')
  if (e) what = `Experiment ${e[1]}: ${e[2].replaceAll('_', ' ')}.`
  return { letter, who, variant, what }
}

export function Results() {
  const { data, error, retry } = useResults()
  const about = useAbout()
  const [zoom, setZoom] = useState(null)

  const keys = data ? [...ORDER.filter((k) => data.tables[k]), ...Object.keys(data.tables).filter((k) => !ORDER.includes(k))] : []
  const tables = keys.map((k) => ({ key: k, table: data.tables[k], ...splitCaption(k, data.tables[k].caption) }))
  const figures = Array.isArray(data?.figures) ? data.figures : []

  // figures grouped by model letter, in the order they arrive
  const byModel = []
  for (const f of figures) {
    const info = splitFigure(f)
    let g = byModel.find((x) => x.letter === info.letter)
    if (!g) byModel.push((g = { letter: info.letter, items: [] }))
    g.items.push({ ...f, ...info })
  }
  // figures that belong to no single model (letter '') come after the models
  byModel.sort((a, b) => Number(!a.letter) - Number(!b.letter))
  // A figure of a variant of the model ("B + aug", "D v1", "... on the original files") says so
  // above its caption; a figure of the model itself (variant = the letter alone) does not.
  for (const g of byModel) {
    const base = g.items.find((f) => f.variant === g.letter)?.who
    for (const f of g.items) {
      if (f.who === base) f.note = ''
      else if (base && f.who.startsWith(base)) f.note = f.who.slice(base.length).replace(/^[\s,]+/, '')
      else f.note = f.who
    }
  }
  const modelName = (letter) => {
    if (!letter) return 'Experiments' // never match an empty letter to a model
    const m = (about?.models ?? []).find((x) => String(x.id).startsWith(letter))
    return m?.short_name ? splitShortName(m.short_name, letter).name : ''
  }

  return (
    <div className="doc results">
      <header className="doc__top">
        <div>
          <Headline lead="Tables and" accent="figures." size="l" />
          <p className="doc__lead">
            Everything below is read from <code>GET /api/results</code>: the tables and plots that the report scripts
            rebuilt from the run folders. Nothing is typed in by hand.
          </p>
        </div>
        {data && (
          <ul className="toc" aria-label="On this page">
            {tables.map((t) => (
              <li key={t.key}>
                <button type="button" onClick={() => scrollToId(`table-${t.key}`)}>
                  <span className="toc__key">{t.key}</span>
                  <span className="toc__name">{shortTitle(t.title)}</span>
                  <span />
                </button>
              </li>
            ))}
            {figures.length > 0 && (
              <li>
                <button type="button" onClick={() => scrollToId('figures')}>
                  <span className="toc__key">Fig</span>
                  <span className="toc__name">Figures</span>
                  <span className="toc__n">{figures.length}</span>
                </button>
              </li>
            )}
          </ul>
        )}
      </header>

      {error && <ErrorBanner error={error.kind ? error : { message: 'The results could not be read.' }} onRetry={retry} />}
      {!data && !error && <p className="doc__msg">Loading the results…</p>}

      {tables.map((t) => (
        <section key={t.key} id={`table-${t.key}`} className="rsec">
          <header className="rsec__head">
            <span className="rsec__key" aria-hidden="true">
              {t.key}
            </span>
            <h2>
              <span className="visually-hidden">Table {t.key}: </span>
              <Serif text={t.title} />
            </h2>
            {t.details && (
              <details className="rsec__details">
                <summary>How to read this table</summary>
                <p>
                  <Rich text={t.details} />
                </p>
              </details>
            )}
          </header>
          <DataTable table={t.table} label={`Table ${t.key}`} />
        </section>
      ))}

      {figures.length > 0 && (
        <section id="figures" className="rsec">
          <header className="rsec__head">
            <span className="rsec__key" aria-hidden="true">
              Fig
            </span>
            <h2>Figures</h2>
          </header>
          {byModel.map((g) => (
            <div key={g.letter || 'experiments'} className="figs">
              <p className="figs__who">
                {g.letter && <span className="figs__letter">{g.letter}</span>}
                {modelName(g.letter) && <span className="figs__name">{modelName(g.letter)}</span>}
              </p>
              <ul className="figs__list">
                {g.items.map((f) => (
                  <li key={f.name}>
                    <button type="button" className="fig" onClick={() => setZoom(f)} aria-label={`Enlarge: ${f.caption || f.name}`}>
                      <span className="fig__paper">
                        <img src={f.url} alt="" loading="lazy" />
                      </span>
                      <span className="fig__cap">
                        {f.note && <b>{f.note.charAt(0).toUpperCase() + f.note.slice(1)}</b>}
                        {f.what}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </section>
      )}

      <Lightbox figure={zoom} onClose={() => setZoom(null)} />
    </div>
  )
}

// The contents list has little room: "Cross-generator accuracy (%) (threshold 0.5) of all models"
// is cut before the first bracket.
const shortTitle = (title) => title.replace(/\s*\(.*$/, '')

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
            <button type="button" className="btn btn--line" onClick={onClose}>
              Close
            </button>
          </figcaption>
        </figure>
      )}
    </dialog>
  )
}
