// GET /api/results (tables and figures of the report), read once and shared by the Results
// page and the chart on "How it works".
import { useCallback, useEffect, useState } from 'react'
import { api, isAbort } from '../api/client.js'
import { useOnReconnect } from './health.jsx'

let cached = null

/** { data, error, retry }: data is null until the answer arrives. */
export function useResults() {
  const [data, setData] = useState(cached)
  const [error, setError] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (cached) return undefined
    const ctrl = new AbortController()
    setError(null)
    api
      .results({ signal: ctrl.signal })
      .then((d) => {
        if (!d || typeof d.tables !== 'object') throw new Error('bad results')
        cached = d
        setData(d)
      })
      .catch((err) => !isAbort(err) && setError(err))
    return () => ctrl.abort()
  }, [attempt])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  // Read it again by itself when the backend answers again.
  useOnReconnect(() => {
    if (!cached) retry()
  })
  return { data, error, retry }
}
