// GET /api/about, read once and shared: the "How it works" page uses all of it, the other pages
// only the screen names of the models (models[].short_name).
import { useEffect, useState } from 'react'
import { api } from '../api/client.js'
import { HEATMAP_FALLBACK_MS } from '../config.js'
import { useOnReconnect } from './health.jsx'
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

/** The /api/about answer, or null until it arrives (or if it fails: callers fall back). */
export function useAbout() {
  const [about, setAbout] = useState(cached)
  const [attempt, setAttempt] = useState(0)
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
  }, [attempt])
  // If it failed because the backend was down, read it again when the backend answers again.
  useOnReconnect(() => {
    if (!cached) setAttempt((n) => n + 1)
  })
  return about
}

/**
 * Expected heatmap time in ms for `model`: heatmap.seconds_per_image, measured on the server.
 * The backend measures it on the demo model (threshold.model, "C"), the only model the Detect
 * page asks for a heatmap; for any other model, or without the field, HEATMAP_FALLBACK_MS.
 */
export function useHeatmapExpectedMs(model) {
  const about = useAbout()
  const s = Number(about?.heatmap?.seconds_per_image)
  const measuredFor = about?.threshold?.model ?? 'C'
  return model === measuredFor && Number.isFinite(s) && s > 0 ? s * 1000 : HEATMAP_FALLBACK_MS
}

/** { A: 'A · ResNet-50', ... }: short_name from /api/about, or the built-in name until it arrives. */
export function useShortNames() {
  const about = useAbout()
  const models = Array.isArray(about?.models) ? about.models : []
  const out = {}
  for (const id of Object.keys(MODEL_INFO)) {
    const short = models.find((m) => m?.id === id)?.short_name
    out[id] = typeof short === 'string' && short.trim() ? short : MODEL_INFO[id].name
  }
  return out
}
