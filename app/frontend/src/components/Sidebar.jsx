// The teal slab on the left: name, pages, sample library, backend status.
import { Fragment } from 'react'
import { DEMO_MODELS, USE_MOCK } from '../config.js'
import { loopPath } from '../lib/shapes.js'
import { ROUTES } from '../router.js'
import { isGpu, useHealth } from '../state/health.jsx'
import { IconBook, IconCompare, IconDetect, IconGrid, IconResults } from './icons.jsx'
import './Sidebar.css'

const ICONS = { detect: IconDetect, compare: IconCompare, results: IconResults, about: IconBook, library: IconGrid }

// The mark is the pen loop that circles the two photos on the Detect page, drawn small.
const MARK = loopPath({ cx: 24, cy: 14, rx: 20, ry: 9.5, tilt: -12, turns: 1.1, open: 0.12, steps: 72 })

export function Sidebar({ route }) {
  const pages = ROUTES.filter((r) => r.id !== 'library')
  const library = ROUTES.find((r) => r.id === 'library')
  return (
    <aside className="side">
      <a className="side__brand" href="#/" aria-label="CLIP Detector, home">
        <svg className="side__mark" viewBox="0 0 48 28" aria-hidden="true">
          <path d={MARK} />
        </svg>
        <span>CLIP Detector</span>
      </a>

      <nav className="side__nav" aria-label="Pages">
        {pages.map((r) => (
          <NavLink key={r.id} r={r} current={route === r.id} />
        ))}
        <hr className="side__rule" />
        <NavLink r={library} current={route === 'library'} />
      </nav>

      <div className="side__foot">
        <Status />
        <p className="side__course">
          CSE 429 <span aria-hidden="true">/</span> Fall 2026
        </p>
      </div>
    </aside>
  )
}

function NavLink({ r, current }) {
  const Icon = ICONS[r.id]
  return (
    <a href={r.href} className="side__link" aria-current={current ? 'page' : undefined}>
      <Icon />
      {r.label}
    </a>
  )
}

/**
 * From GET /api/health: a dot and one line ("GPU online", "CPU online" or "Backend offline"),
 * then the loaded models on their own line. Online is a filled dot, offline a hollow one in a
 * dark block, so the two differ by shape and by word, not only by colour.
 */
function Status() {
  const { phase, health } = useHealth()

  let tone = 'checking'
  let label = 'Checking backend'
  let title = 'Waiting for /api/health'
  if (phase === 'down') {
    tone = 'down'
    label = 'Backend offline'
    title = 'GET /api/health failed. Start the backend on port 8000.'
  } else if (phase === 'up') {
    tone = health.status === 'ok' ? 'up' : 'warn'
    label = `${isGpu(health) ? 'GPU' : 'CPU'} online`
    const mem = Number(health.gpu_memory_mb) > 0 ? `, ${Math.round(health.gpu_memory_mb)} MB GPU memory` : ''
    title = `${health.device ?? 'unknown device'}${mem}, status ${health.status}`
  }
  const loaded = new Set(health?.models_loaded ?? [])

  return (
    <div className={`status status--${tone}`} title={title} role="status" aria-live="polite">
      <p className="status__line">
        <span className="status__dot" aria-hidden="true" />
        <span className="status__label">{label}</span>
        {USE_MOCK && <span className="status__mock">Mock</span>}
      </p>
      {phase === 'up' && (
        <p className="status__models" aria-label={`Models loaded: ${[...loaded].join(', ') || 'none'}`}>
          Models
          {DEMO_MODELS.map((m, i) => (
            <Fragment key={m}>
              <span aria-hidden="true">{i ? '·' : ''}</span>
              {/* a model that did not load is struck through */}
              <b className={loaded.has(m) ? '' : 'is-off'}>{m}</b>
            </Fragment>
          ))}
        </p>
      )}
    </div>
  )
}
