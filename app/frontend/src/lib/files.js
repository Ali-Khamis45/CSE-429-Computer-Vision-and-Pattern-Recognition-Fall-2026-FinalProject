import { ApiError } from '../api/client.js'
import { ACCEPTED_EXTENSIONS, ACCEPTED_TYPES, MAX_UPLOAD_MB } from '../config.js'

export const ACCEPT_ATTR = [...ACCEPTED_TYPES, ...ACCEPTED_EXTENSIONS].join(',')

/** Returns an ApiError if the file cannot be sent, otherwise null. */
export function validateFile(file) {
  const name = (file?.name ?? '').toLowerCase()
  const type = (file?.type ?? '').toLowerCase()
  if (/\.(heic|heif)$/.test(name) || /hei[cf]/.test(type)) return new ApiError('heic')
  const known = ACCEPTED_TYPES.includes(type) || ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext))
  if (!known) return new ApiError('unsupported')
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return new ApiError('too_large')
  return null
}

/** First image file in a clipboard or drop event, or the first file at all. */
export function fileFromTransfer(dt) {
  if (!dt) return null
  const files = [...(dt.files ?? [])]
  if (files.length) return files.find((f) => f.type.startsWith('image/')) ?? files[0]
  for (const item of dt.items ?? []) {
    if (item.kind === 'file') return item.getAsFile()
  }
  return null
}
