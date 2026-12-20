import { Sidebar } from './components/Sidebar.jsx'
import { ROUTES, useRoute } from './router.js'
import { HealthProvider } from './state/health.jsx'
import { SelectionProvider } from './state/selection.jsx'
import { Detect } from './pages/Detect.jsx'
import { Compare } from './pages/Compare.jsx'
import { Results } from './pages/Results.jsx'
import { About } from './pages/About.jsx'
import { Library } from './pages/Library.jsx'

const PAGES = { detect: Detect, compare: Compare, results: Results, about: About, library: Library }

export function App() {
  const route = useRoute()
  const Page = PAGES[route]
  const index = ROUTES.findIndex((r) => r.id === route)
  return (
    <HealthProvider>
      <SelectionProvider>
        <div className="shell">
          <Sidebar route={route} />
          <div className="shell__main">
            <div className="topbar">
              <p className="crumb">
                {String(index + 1).padStart(2, '0')}
                <span className="crumb__slash" aria-hidden="true">/</span>
                {ROUTES[index].crumb}
              </p>
              {route !== 'about' && (
                <a className="help" href="#/about" aria-label="How it works" title="How it works">
                  ?
                </a>
              )}
            </div>
            <main id="main" className="shell__page">
              <Page />
            </main>
          </div>
        </div>
      </SelectionProvider>
    </HealthProvider>
  )
}
