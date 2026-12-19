import { Header } from './components/Header.jsx'
import { useRoute } from './router.js'
import { HealthProvider } from './state/health.jsx'
import { SelectionProvider } from './state/selection.jsx'
import { Detect } from './pages/Detect.jsx'
import { Compare } from './pages/Compare.jsx'
import { Results } from './pages/Results.jsx'
import { About } from './pages/About.jsx'

const PAGES = { detect: Detect, compare: Compare, results: Results, about: About }

export function App() {
  const route = useRoute()
  const Page = PAGES[route]
  return (
    <HealthProvider>
      <SelectionProvider>
        <Header route={route} />
        <main id="main">
          <Page />
        </main>
      </SelectionProvider>
    </HealthProvider>
  )
}
