// The two photos of the collage on the Detect page. They are images from our own gallery
// (GET /api/gallery/{id}/image), treated in the browser so they sit in the palette.
// Both get the same halftone, one in warm dots and one in teal dots. Which photo gets which
// colour is chosen at random by the page, so the colour does not say which one was generated.
// Nothing is stored: no image file of the collage exists in the repository.

const INK = [11, 19, 43]
export const DOTS = { warm: '#ff8a5b', teal: '#5bc0be' }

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

/** Halftone: one dot per cell on ink, larger where the picture is brighter. Rows are staggered. */
function halftone(canvas, colour, cell = 9) {
  const { width, height } = canvas
  const lum = brightness(canvas)
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = `rgb(${INK.join(' ')})`
  ctx.fillRect(0, 0, width, height)
  ctx.fillStyle = colour
  const rowH = cell * 0.866 // rows of a triangular grid
  for (let row = 0; row * rowH < height + cell; row += 1) {
    const cy = row * rowH
    for (let col = -1; col * cell < width + cell; col += 1) {
      const cx = col * cell + (row % 2 ? cell / 2 : 0)
      // average brightness around the cell centre (5 samples)
      let sum = 0
      let n = 0
      for (const [dx, dy] of [[0, 0], [-0.3, -0.3], [0.3, -0.3], [-0.3, 0.3], [0.3, 0.3]]) {
        const x = Math.round(cx + dx * cell)
        const y = Math.round(cy + dy * cell)
        if (x >= 0 && y >= 0 && x < width && y < height) {
          sum += lum[y * width + x]
          n += 1
        }
      }
      if (!n) continue
      const t = Math.min(1, Math.max(0, (sum / n - 0.12) * 1.25))
      const r = cell * 0.62 * Math.sqrt(t)
      if (r < 0.6) continue
      ctx.beginPath()
      ctx.arc(cx, cy, r, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  return canvas
}

/**
 * Loads a gallery image and returns the halftone copy as a data URL.
 * tone: 'warm' or 'teal' (the colour of the dots). w, h: size in canvas pixels.
 */
export async function treatedPhoto(url, { tone, w, h, focus, zoom, signal }) {
  const bitmap = await loadBitmap(url, signal)
  const canvas = halftone(cover(bitmap, w, h, { focus, zoom }), DOTS[tone])
  bitmap.close?.()
  return canvas.toDataURL('image/jpeg', 0.9)
}
