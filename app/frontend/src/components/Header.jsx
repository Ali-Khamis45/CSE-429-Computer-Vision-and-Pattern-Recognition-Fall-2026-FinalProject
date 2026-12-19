import { ROUTES } from '../router.js'
import { StatusBadge } from './StatusBadge.jsx'
import './Header.css'

export function Header({ route }) {
  return (
    <header className="header">
      <a className="header__brand" href="#/" aria-label="CLIP Detector, home">
        <span className="header__mark" aria-hidden="true" />
        <span className="header__name">CLIP Detector</span>
        <span className="header__course micro">CSE 429</span>
      </a>
      <nav className="header__nav" aria-label="Pages">
        {ROUTES.map((r) => (
          <a key={r.id} href={r.href} className="header__link" aria-current={route === r.id ? 'page' : undefined}>
            {r.label}
          </a>
        ))}
      </nav>
      <StatusBadge />
    </header>
  )
}
