import { Sidebar } from './components/Sidebar.jsx'
import { useRoute } from './router.js'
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
  return (
    <HealthProvider>
      <SelectionProvider>
        <div className="shell">
          <Sidebar route={route} />
          <div className="shell__main">
            <div className="topbar">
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
