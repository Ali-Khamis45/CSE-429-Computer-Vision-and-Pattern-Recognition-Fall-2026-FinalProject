// Hash routes (#/compare), so the backend can serve dist/index.html with no fallback rules.
import { useEffect, useState } from 'react'

export const ROUTES = [
  { id: 'detect', label: 'Detect', href: '#/' },
  { id: 'compare', label: 'Compare', href: '#/compare' },
  { id: 'results', label: 'Results', href: '#/results' },
  { id: 'about', label: 'How it works', href: '#/about' },
  { id: 'library', label: 'Sample library', href: '#/library' },
]

function current() {
  const id = window.location.hash.replace(/^#\/?/, '').split(/[/?]/)[0]
  return ROUTES.some((r) => r.id === id) ? id : 'detect'
}

export function useRoute() {
  const [route, setRoute] = useState(current)
  useEffect(() => {
    const onChange = () => {
      setRoute(current())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return route
}

export const navigate = (id) => {
  window.location.hash = ROUTES.find((r) => r.id === id)?.href ?? '#/'
}
