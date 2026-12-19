import { DEMO_MODELS, USE_MOCK } from '../config.js'
import { isGpu, useHealth } from '../state/health.jsx'
import './StatusBadge.css'

export function StatusBadge() {
  const state = useHealth()
  const { phase, health } = state

  let tone = 'checking'
  let label = 'Checking backend'
  let title = 'Waiting for /api/health'
  if (phase === 'down') {
    tone = 'down'
    label = 'Backend offline'
    title = 'GET /api/health failed. Start the backend on port 8000.'
  } else if (phase === 'up') {
    const gpu = isGpu(health)
    tone = health.status === 'ok' ? 'up' : 'warn'
    label = gpu ? 'GPU' : 'CPU'
    const mem = Number(health.gpu_memory_mb) > 0 ? ` · ${Math.round(health.gpu_memory_mb)} MB GPU memory` : ''
    title = `${health.device ?? 'unknown device'}${mem} · status ${health.status}`
  }
  const loaded = new Set(health?.models_loaded ?? [])

  return (
    <div className={`status status--${tone}`} title={title} role="status" aria-live="polite">
      {USE_MOCK && <span className="status__mock">Mock</span>}
      <span className="status__dot" aria-hidden="true" />
      <span className="status__label">{label}</span>
      {phase === 'up' && (
        <span className="status__models" aria-label={`Models loaded: ${[...loaded].join(', ') || 'none'}`}>
          {DEMO_MODELS.map((m) => (
            <span key={m} className={loaded.has(m) ? 'is-on' : 'is-off'}>
              {m}
            </span>
          ))}
        </span>
      )}
    </div>
  )
}
