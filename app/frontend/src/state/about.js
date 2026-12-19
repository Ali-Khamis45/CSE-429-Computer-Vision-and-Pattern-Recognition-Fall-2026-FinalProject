// GET /api/about, read once and shared: the "How it works" page uses all of it, the other pages
// only the screen names of the models (models[].short_name).
import { useEffect, useState } from 'react'
import { api } from '../api/client.js'
import { MODEL_INFO } from '../lib/format.js'

let cached = null
let pending = null

export const cachedAbout = () => cached

/** Resolves to the /api/about answer. Requests in flight are shared; a failure is not cached. */
export function loadAbout() {
  if (cached) return Promise.resolve(cached)
  if (!pending) {
    pending = api
      .about()
      .then((d) => {
        if (!d || typeof d !== 'object') throw new Error('bad about')
        cached = d
        return d
      })
      .finally(() => {
        pending = null
      })
  }
  return pending
}

/** { A: 'A · ResNet-50', ... }: short_name from /api/about, or the built-in name until it arrives. */
export function useShortNames() {
  const [about, setAbout] = useState(cached)
  useEffect(() => {
    if (cached) return undefined
    let live = true
    loadAbout().then(
      (d) => live && setAbout(d),
      () => {},
    )
    return () => {
      live = false
    }
  }, [])

  const models = Array.isArray(about?.models) ? about.models : []
  const out = {}
  for (const id of Object.keys(MODEL_INFO)) {
    const short = models.find((m) => m?.id === id)?.short_name
    out[id] = typeof short === 'string' && short.trim() ? short : MODEL_INFO[id].name
  }
  return out
}
