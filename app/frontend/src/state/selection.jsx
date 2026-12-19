// The current image, shared by Detect and Compare, and a cache of the answers for it.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, api, isAbort } from '../api/client.js'

const SelectionContext = createContext(null)
let counter = 0

export function fromFile(file) {
  counter += 1
  return {
    key: `file:${counter}:${file.name}:${file.size}`,
    kind: 'file',
    file,
    url: URL.createObjectURL(file),
    name: file.name || 'pasted image',
  }
}

export function fromGallery(item) {
  return { key: `gallery:${item.id}`, kind: 'gallery', item, url: item.image_url, name: item.id }
}

export function SelectionProvider({ children }) {
  const [selection, setSelectionState] = useState(null)
  const cache = useRef(new Map()) // "<selection key>|<what>" -> response

  const setSelection = useCallback((next) => {
    cache.current.clear()
    setSelectionState(next)
  }, [])

  // Free the object URL of an uploaded file once it is replaced.
  useEffect(() => {
    return () => {
      if (selection?.kind === 'file') URL.revokeObjectURL(selection.url)
    }
  }, [selection])

  const value = useMemo(() => ({ selection, setSelection, cache: cache.current }), [selection, setSelection])
  return <SelectionContext.Provider value={value}>{children}</SelectionContext.Provider>
}

export const useSelection = () => useContext(SelectionContext)

function checkPredict(data) {
  if (!data || !Array.isArray(data.results) || !data.image_id) throw new ApiError('bad_response')
  return data
}

/** POST /api/predict for the current image. models: "C" or "A,B,C". */
export function usePrediction(models) {
  const { selection, cache } = useSelection()
  const [state, setState] = useState({ status: 'idle' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!selection) {
      setState({ status: 'idle' })
      return undefined
    }
    const key = `${selection.key}|predict|${models}`
    const hit = cache.get(key)
    if (hit) {
      setState({ status: 'done', data: hit, key: selection.key })
      return undefined
    }
    const ctrl = new AbortController()
    setState({ status: 'loading', key: selection.key })
    api
      .predict(selection, models, { signal: ctrl.signal })
      .then(checkPredict)
      .then((data) => {
        cache.set(key, data)
        setState({ status: 'done', data, key: selection.key })
      })
      .catch((error) => {
        if (!isAbort(error)) setState({ status: 'error', error, key: selection.key })
      })
    return () => ctrl.abort()
  }, [selection, models, cache, attempt])

  // Retry always asks the backend again (it may have restarted and forgotten the image_id).
  const retry = useCallback(() => {
    if (selection) cache.delete(`${selection.key}|predict|${models}`)
    setAttempt((n) => n + 1)
  }, [selection, models, cache])
  return { ...state, retry }
}

function checkHeatmap(data) {
  const okGrid = Array.isArray(data?.grid) && data.grid.length > 0 && data.grid.every(Array.isArray)
  const okBox = Array.isArray(data?.crop_box) && data.crop_box.length === 4 && data.crop_box.every(Number.isFinite)
  if (!okBox || (!okGrid && !data?.overlay_png_base64)) throw new ApiError('bad_response')
  return data
}

/** POST /api/heatmap for the image of a finished prediction. Runs only when run() is called. */
export function useHeatmap(imageId, model = 'C') {
  const { selection, cache } = useSelection()
  const key = selection && imageId ? `${selection.key}|heatmap|${model}|${imageId}` : null
  const [state, setState] = useState({ status: 'idle', key })
  const ctrlRef = useRef(null)

  useEffect(() => {
    ctrlRef.current?.abort()
    const hit = key ? cache.get(key) : null
    setState(hit ? { status: 'done', data: hit, key } : { status: 'idle', key })
    return () => ctrlRef.current?.abort()
  }, [key, cache])

  const run = useCallback(() => {
    if (!key) return
    ctrlRef.current?.abort()
    const ctrl = new AbortController()
    ctrlRef.current = ctrl
    setState({ status: 'loading', startedAt: performance.now(), key })
    api
      .heatmap(imageId, model, { signal: ctrl.signal })
      .then(checkHeatmap)
      .then((data) => {
        cache.set(key, data)
        setState({ status: 'done', data, key })
      })
      .catch((error) => {
        if (!isAbort(error)) setState({ status: 'error', error, key })
      })
  }, [key, imageId, model, cache])

  return state.key === key ? { ...state, run } : { status: 'idle', key, run }
}
