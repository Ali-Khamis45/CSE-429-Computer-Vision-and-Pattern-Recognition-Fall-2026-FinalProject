// Strip of example images from GET /api/gallery, with filters.
import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, isAbort } from '../api/client.js'
import { generatorName } from '../lib/format.js'
import { useOnReconnect } from '../state/health.jsx'
import './Gallery.css'

let cached = null // the gallery does not change while the page is open

export function Gallery({ selectedId, onPick }) {
  const [items, setItems] = useState(cached)
  const [error, setError] = useState(null)
  const [filter, setFilter] = useState('all')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (cached) return undefined
    const ctrl = new AbortController()
    setError(null)
    api
      .gallery({ signal: ctrl.signal })
      .then((data) => {
        if (!Array.isArray(data)) throw new Error('bad gallery')
        cached = data
        setItems(data)
      })
      .catch((err) => !isAbort(err) && setError(err))
    return () => ctrl.abort()
  }, [attempt])

  const filters = useMemo(() => {
    if (!items) return []
    const gens = [...new Set(items.filter((i) => i.label === 'fake').map((i) => i.generator))]
    return [
      { id: 'all', label: 'All' },
      { id: 'real', label: 'Real' },
      { id: 'fake', label: 'AI-generated' },
      ...gens.map((g) => ({ id: `gen:${g}`, label: generatorName(g) })),
    ]
  }, [items])

  const shown = useMemo(() => {
    if (!items) return []
    if (filter === 'all') return items
    if (filter === 'real' || filter === 'fake') return items.filter((i) => i.label === filter)
    const gen = filter.slice(4)
    return items.filter((i) => i.label === 'fake' && i.generator === gen)
  }, [items, filter])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])

  // Reload by itself when the backend answers again (only on the change down -> up).
  useOnReconnect(() => {
    if (!cached) retry()
  })

  return (
    <section className="gallery" aria-label="Gallery">
      <div className="gallery__head">
        <h2 className="micro">Gallery</h2>
        <div className="gallery__filters" role="toolbar" aria-label="Filter the gallery">
          {filters.map((f) => (
            <button
              key={f.id}
              type="button"
              className="chip"
              aria-pressed={filter === f.id}
              onClick={() => setFilter(f.id)}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <p className="gallery__msg">
          The gallery did not load. <button type="button" className="linklike" onClick={retry}>Try again</button>
        </p>
      )}
      {!error && !items && <p className="gallery__msg">Loading the gallery…</p>}
      {items && items.length === 0 && <p className="gallery__msg">The gallery is empty.</p>}

      {items && items.length > 0 && (
        <ul className="gallery__strip">
          {shown.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                className="thumb"
                aria-pressed={selectedId === item.id}
                onClick={() => onPick(item)}
                title={`${item.id} · ${item.source ?? ''}`}
              >
                <Thumb src={item.thumb_url} />
                <span className="thumb__cap">
                  <span className={`thumb__dot thumb__dot--${item.label}`} aria-hidden="true" />
                  {item.label === 'real' ? 'Real photo' : generatorName(item.generator)}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

/** A thumbnail that loads again by itself if it failed while the backend was down. */
function Thumb({ src }) {
  const [failed, setFailed] = useState(false)
  const [reload, setReload] = useState(0)
  useOnReconnect(() => {
    if (failed) {
      setFailed(false)
      setReload((n) => n + 1)
    }
  })
  const url = reload ? `${src}${src.includes('?') ? '&' : '?'}reload=${reload}` : src
  return <img key={url} src={url} alt="" loading="lazy" draggable={false} onError={() => setFailed(true)} />
}
