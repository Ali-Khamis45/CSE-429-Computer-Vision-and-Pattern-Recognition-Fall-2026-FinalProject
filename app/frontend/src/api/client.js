// Every call to the backend goes through here. Errors become ApiError with a `kind`
// that the UI turns into one plain message.
import { MAX_UPLOAD_MB } from '../config.js'

export const MESSAGES = {
  offline: "Can't reach the backend. Start it on port 8000, then try again.",
  too_large: `This image is larger than ${MAX_UPLOAD_MB} MB. Pick a smaller file.`,
  unsupported: "This file type isn't supported. Use a JPEG, PNG, WebP or BMP image.",
  heic: "iPhone HEIC photos aren't supported. Export the photo as JPEG and try again.",
  not_found: 'The backend no longer knows this image. Load it again.',
  bad_request: 'The backend could not use this request.',
  bad_response: 'The backend sent an answer this page cannot read.',
  server: 'The backend hit an error. Try again; if it repeats, check the backend log.',
}

export class ApiError extends Error {
  constructor(kind, message = MESSAGES[kind], { status, detail } = {}) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.status = status
    this.detail = detail
  }
}

async function toError(res) {
  let detail
  try {
    const data = await res.json()
    if (typeof data?.detail === 'string') detail = data.detail
  } catch {
    /* no JSON body */
  }
  const s = res.status
  const meta = { status: s, detail }
  if (s === 502 || s === 503 || s === 504) return new ApiError('offline', undefined, meta)
  if (s === 413) return new ApiError('too_large', undefined, meta)
  if (s === 415) return new ApiError(/hei[cf]/i.test(detail ?? '') ? 'heic' : 'unsupported', undefined, meta)
  if (s === 404) return new ApiError('not_found', undefined, meta)
  if (s === 400 || s === 422) return new ApiError('bad_request', detail || MESSAGES.bad_request, meta)
  return new ApiError('server', undefined, meta)
}

// Listeners told when a request (other than the health check itself) could not reach the
// backend; the health state uses this to check at once instead of waiting for its next poll.
const unreachableListeners = new Set()
export function onUnreachable(fn) {
  unreachableListeners.add(fn)
  return () => unreachableListeners.delete(fn)
}

async function request(path, opts = {}) {
  try {
    return await send(path, opts)
  } catch (err) {
    if (err?.kind === 'offline' && path !== '/health') unreachableListeners.forEach((fn) => fn())
    throw err
  }
}

async function send(path, { method = 'GET', json, form, signal } = {}) {
  const init = { method, signal, headers: { Accept: 'application/json' } }
  if (json !== undefined) {
    init.body = JSON.stringify(json)
    init.headers['Content-Type'] = 'application/json'
  } else if (form) {
    init.body = form
  }
  let res
  try {
    res = await fetch(`/api${path}`, init)
  } catch (err) {
    if (err?.name === 'AbortError') throw err
    throw new ApiError('offline')
  }
  if (!res.ok) throw await toError(res)
  try {
    return await res.json()
  } catch {
    throw new ApiError('bad_response', undefined, { status: res.status })
  }
}

export const api = {
  health: (opts) => request('/health', opts),

  /** source: {kind: 'file', file} | {kind: 'gallery', item}; models: "C" or "A,B,C" */
  predict(source, models = 'C', opts) {
    if (source.kind === 'gallery') {
      return request('/predict', { method: 'POST', json: { gallery_id: source.item.id, models }, ...opts })
    }
    const form = new FormData()
    form.append('file', source.file)
    form.append('models', models)
    return request('/predict', { method: 'POST', form, ...opts })
  },

  heatmap: (imageId, model = 'C', opts) =>
    request('/heatmap', { method: 'POST', json: { image_id: imageId, model }, ...opts }),

  gallery: (opts) => request('/gallery', opts),
  results: (opts) => request('/results', opts),
  about: (opts) => request('/about', opts),
}

export const isAbort = (err) => err?.name === 'AbortError'
