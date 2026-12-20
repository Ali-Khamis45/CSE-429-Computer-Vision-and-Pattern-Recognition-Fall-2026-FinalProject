// The teal slab on the left: name, pages, sample library, and a warning when the backend is offline.
import { USE_MOCK } from '../config.js'
import { loopPath } from '../lib/shapes.js'
import { ROUTES } from '../router.js'
import { useHealth } from '../state/health.jsx'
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

      <Offline />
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
 * The bottom of the slab is empty while the backend answers. When GET /api/health fails, a dark
 * block with a hollow dot says "Backend offline"; it goes away by itself when the backend
 * answers again. The dev server with fake answers (VITE_USE_MOCK=true) says "Mock data" here.
 */
function Offline() {
  const { phase } = useHealth()
  return (
    <div className="side__foot" role="status" aria-live="polite">
      {phase === 'down' ? (
        <p className="status" title="GET /api/health failed. Start the backend on port 8000.">
          <span className="status__dot" aria-hidden="true" />
          Backend offline
        </p>
      ) : (
        USE_MOCK && <p className="side__mock">Mock data</p>
      )}
    </div>
  )
}
