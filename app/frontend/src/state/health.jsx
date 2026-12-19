// Polls GET /api/health. The badge in the header and the pages read the same state.
import { createContext, useContext, useEffect, useState } from 'react'
import { api } from '../api/client.js'
import { HEALTH_POLL_MS, HEALTH_TIMEOUT_MS } from '../config.js'

const HealthContext = createContext({ phase: 'checking' })

export function HealthProvider({ children }) {
  const [state, setState] = useState({ phase: 'checking' })

  useEffect(() => {
    let alive = true
    let timer
    let ctrl
    const tick = async () => {
      ctrl = new AbortController()
      const timeout = setTimeout(() => ctrl.abort(), HEALTH_TIMEOUT_MS)
      try {
        const health = await api.health({ signal: ctrl.signal })
        if (alive) setState({ phase: 'up', health, checkedAt: Date.now() })
      } catch (error) {
        if (alive) setState({ phase: 'down', error, checkedAt: Date.now() })
      } finally {
        clearTimeout(timeout)
        if (alive) timer = setTimeout(tick, HEALTH_POLL_MS)
      }
    }
    tick()
    return () => {
      alive = false
      clearTimeout(timer)
      ctrl?.abort()
    }
  }, [])

  return <HealthContext.Provider value={state}>{children}</HealthContext.Provider>
}

export const useHealth = () => useContext(HealthContext)

export function isGpu(health) {
  if (!health) return false
  return /cuda|gpu|nvidia|mps/i.test(String(health.device ?? '')) || Number(health.gpu_memory_mb) > 0
}
