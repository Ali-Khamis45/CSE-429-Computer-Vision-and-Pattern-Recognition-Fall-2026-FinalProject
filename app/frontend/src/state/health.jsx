// Polls GET /api/health. The badge in the header and the pages read the same state.
// While the backend is down it is polled more often, and any request that cannot reach it
// triggers a check at once, so the badge and the pages notice quickly in both directions.
import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { api, onUnreachable } from '../api/client.js'
import { HEALTH_POLL_DOWN_MS, HEALTH_POLL_MS, HEALTH_TIMEOUT_MS } from '../config.js'

const HealthContext = createContext({ phase: 'checking', reconnects: 0, recheck: () => {} })

export function HealthProvider({ children }) {
  // reconnects counts the changes from "down" to "up": pages retry what failed when it grows.
  const [state, setState] = useState({ phase: 'checking', reconnects: 0 })
  const tickRef = useRef(() => {})

  useEffect(() => {
    let alive = true
    let timer
    let ctrl
    let inFlight = false
    const tick = async () => {
      if (inFlight) return
      inFlight = true
      clearTimeout(timer)
      ctrl = new AbortController()
      const timeout = setTimeout(() => ctrl.abort(), HEALTH_TIMEOUT_MS)
      let up = false
      try {
        const health = await api.health({ signal: ctrl.signal })
        up = true
        if (alive) {
          setState((s) => ({
            phase: 'up',
            health,
            checkedAt: Date.now(),
            reconnects: s.reconnects + (s.phase === 'down' ? 1 : 0),
          }))
        }
      } catch (error) {
        if (alive) setState((s) => ({ phase: 'down', error, checkedAt: Date.now(), reconnects: s.reconnects }))
      } finally {
        clearTimeout(timeout)
        inFlight = false
        if (alive) timer = setTimeout(tick, up ? HEALTH_POLL_MS : HEALTH_POLL_DOWN_MS)
      }
    }
    tickRef.current = tick
    tick()
    const unsubscribe = onUnreachable(() => tick())
    return () => {
      alive = false
      clearTimeout(timer)
      ctrl?.abort()
      unsubscribe()
    }
  }, [])

  const recheck = useCallback(() => tickRef.current(), [])
  return <HealthContext.Provider value={{ ...state, recheck }}>{children}</HealthContext.Provider>
}

export const useHealth = () => useContext(HealthContext)

/** Calls `fn` each time /api/health answers again after the backend was down. */
export function useOnReconnect(fn) {
  const { reconnects } = useHealth()
  const fnRef = useRef(fn)
  fnRef.current = fn
  const seen = useRef(reconnects)
  useEffect(() => {
    if (reconnects !== seen.current) {
      seen.current = reconnects
      fnRef.current()
    }
  }, [reconnects])
}

export function isGpu(health) {
  if (!health) return false
  return /cuda|gpu|nvidia|mps/i.test(String(health.device ?? '')) || Number(health.gpu_memory_mb) > 0
}
