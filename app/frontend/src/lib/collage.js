// The two photos of the collage on the Detect page. They are images from our own gallery
// (GET /api/gallery/{id}/image), treated in the browser so they sit in the palette.
// Both get exactly the same treatment, a grainy ink-and-paper print, so the picture does not
// say which of the two was generated. Nothing is stored: no image file of the collage exists
// in the repository.

const INK = [11, 19, 43]
const PAPER = [230, 236, 243]

async function loadBitmap(url, signal) {
  const res = await fetch(url, { signal })
  if (!res.ok) throw new Error(`image ${res.status}`)
  return createImageBitmap(await res.blob())
}

/** Draws the image so it covers w x h, centred on `focus` (0..1 in the image), enlarged by `zoom`. */
function cover(bitmap, w, h, { focus = [0.5, 0.5], zoom = 1 } = {}) {
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const scale = Math.max(w / bitmap.width, h / bitmap.height) * zoom
  const sw = w / scale
  const sh = h / scale
  const sx = Math.min(Math.max(focus[0] * bitmap.width - sw / 2, 0), bitmap.width - sw)
  const sy = Math.min(Math.max(focus[1] * bitmap.height - sh / 2, 0), bitmap.height - sh)
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, w, h)
  return canvas
}

/** Brightness 0..1 of every pixel. */
function brightness(canvas) {
  const { width, height } = canvas
  const px = canvas.getContext('2d').getImageData(0, 0, width, height).data
  const out = new Float32Array(width * height)
  for (let i = 0; i < out.length; i += 1) {
    out[i] = (0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]) / 255
  }
  return out
}

/** Black-and-white print with film grain: dark pixels become ink, light pixels become paper. */
function print(canvas) {
  const { width, height } = canvas
  const ctx = canvas.getContext('2d')
  const lum = brightness(canvas)
  const img = ctx.createImageData(width, height)
  let seed = 20261220
  for (let i = 0; i < lum.length; i += 1) {
    seed = (seed * 1664525 + 1013904223) >>> 0 // cheap fixed noise: the same grain every time
    const grain = (seed / 4294967296 - 0.5) * 0.1
    // more contrast than the snapshot has, like a photocopy
    const t = Math.min(1, Math.max(0, (lum[i] - 0.5) * 1.22 + 0.5 + grain))
    img.data[i * 4] = INK[0] + (PAPER[0] - INK[0]) * t
    img.data[i * 4 + 1] = INK[1] + (PAPER[1] - INK[1]) * t
    img.data[i * 4 + 2] = INK[2] + (PAPER[2] - INK[2]) * t
    img.data[i * 4 + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
  return canvas
}

/**
 * Loads a gallery image and returns the printed copy as a data URL. w, h: size in canvas pixels.
 */
export async function treatedPhoto(url, { w, h, focus, zoom, signal }) {
  const bitmap = await loadBitmap(url, signal)
  const canvas = print(cover(bitmap, w, h, { focus, zoom }))
  bitmap.close?.()
  return canvas.toDataURL('image/jpeg', 0.9)
}
