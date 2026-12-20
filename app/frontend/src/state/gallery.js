// GET /api/gallery, read once and shared by the Sample library and the Compare page.
import { useCallback, useEffect, useState } from 'react'
import { api, isAbort } from '../api/client.js'
import { useOnReconnect } from './health.jsx'

let cached = null // the gallery does not change while the page is open

/** { items, error, retry }: items is null until the list arrives. */
export function useGallery() {
  const [items, setItems] = useState(cached)
  const [error, setError] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (cached) return undefined
    const ctrl = new AbortController()
    setError(null)
    api
      .gallery({ signal: ctrl.signal })
      .then((data) => {
        if (!Array.isArray(data)) throw new Error('bad gallery')
        cached = data
        setItems(data)
      })
      .catch((err) => !isAbort(err) && setError(err))
    return () => ctrl.abort()
  }, [attempt])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  // Load by itself when the backend answers again.
  useOnReconnect(() => {
    if (!cached) retry()
  })
  return { items, error, retry }
}
