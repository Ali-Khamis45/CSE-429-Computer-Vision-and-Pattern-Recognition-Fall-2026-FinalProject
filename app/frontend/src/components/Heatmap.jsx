// Occlusion map: the 16 x 16 grid drawn inside crop_box (the square the model saw, in original
// image pixels), the progress bar while it is computed, and the notes beside it.
import { useEffect, useRef, useState } from 'react'
import { HEATMAP_FALLBACK_MS } from '../config.js'
import './Heatmap.css'

// One colour, #FF8A5B, from transparent to solid: a warmer cell = more evidence for "AI-generated".
const WARM = [255, 138, 91]
const alpha = (t) => Math.round(255 * 0.94 * Math.pow(t, 0.8))

/** Positive part of the grid, scaled to [0, 1] by its largest value. */
export function normaliseGrid(grid) {
  const flat = grid.flat().map(Number)
  const max = Math.max(...flat.filter(Number.isFinite), 0)
  if (max <= 0) return { cells: grid.map((row) => row.map(() => 0)), empty: true }
  return { cells: grid.map((row) => row.map((v) => (Number.isFinite(+v) ? Math.max(0, +v) / max : 0))), empty: false }
}

/** frame: {w, h} of the displayed image in screen pixels. */
export function HeatmapOverlay({ frame, imageWidth, imageHeight, heatmap, opacity }) {
  const canvasRef = useRef(null)
  const [x0, y0, x1, y1] = heatmap.crop_box
  const sx = frame.w / imageWidth
  const sy = frame.h / imageHeight
  const box = { left: x0 * sx, top: y0 * sy, width: (x1 - x0) * sx, height: (y1 - y0) * sy }
  // The model sees a centre square. If that is not the whole image, outline what it saw.
  const partial = box.width < frame.w - 2 || box.height < frame.h - 2

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const dpr = window.devicePixelRatio || 1
    const w = Math.max(1, Math.round(box.width * dpr))
    const h = Math.max(1, Math.round(box.height * dpr))
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, w, h)
    ctx.imageSmoothingEnabled = false // the map has 16 x 16 cells: show them as cells

    if (Array.isArray(heatmap.grid) && heatmap.grid.length) {
      const { cells } = normaliseGrid(heatmap.grid)
      const rows = cells.length
      const cols = cells[0].length
      const small = document.createElement('canvas')
      small.width = cols
      small.height = rows
      const img = small.getContext('2d').createImageData(cols, rows)
      cells.forEach((row, r) => row.forEach((t, c) => img.data.set([...WARM, alpha(t)], (r * cols + c) * 4)))
      small.getContext('2d').putImageData(img, 0, 0)
      ctx.drawImage(small, 0, 0, w, h)
    } else if (heatmap.overlay_png_base64) {
      const img = new Image()
      img.onload = () => ctx.drawImage(img, 0, 0, w, h)
      img.src = `data:image/png;base64,${heatmap.overlay_png_base64}`
    }
  }, [heatmap, box.width, box.height])

  return (
    <div className="hm-overlay" aria-hidden="true">
      <div className={`hm-overlay__box ${partial ? 'is-partial' : ''}`} style={box}>
        <canvas ref={canvasRef} className="hm-overlay__canvas" style={{ opacity }} />
        {partial && <span className="hm-overlay__tag">model input</span>}
      </div>
    </div>
  )
}

const secs = (ms) => (ms / 1000).toFixed(1)

/** Progress while the backend covers the patches. expectedMs comes from /api/about. */
export function HeatmapProgress({ startedAt, expectedMs = HEATMAP_FALLBACK_MS, positions = 225 }) {
  const [now, setNow] = useState(() => performance.now())
  useEffect(() => {
    let raf
    const tick = () => {
      setNow(performance.now())
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])
  const elapsed = Math.max(0, now - startedAt)
  // Linear to 90% at the expected time, then creeps towards 97% until the answer comes.
  const r = elapsed / expectedMs
  const fill = r <= 1 ? 0.9 * r : 0.9 + 0.07 * (1 - Math.exp(-(r - 1) * 1.5))
  return (
    <div
      className="hm-progress"
      role="progressbar"
      aria-label="Computing the occlusion map"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(fill * 100)}
    >
      <div className="hm-progress__row">
        <span>Covering {positions} patches, one at a time…</span>
        <span className="mono">
          {secs(elapsed)} s <span className="hm-progress__exp">of about {secs(expectedMs)} s</span>
        </span>
      </div>
      <div className="hm-progress__bar">
        <div className="hm-progress__fill" style={{ transform: `scaleX(${fill})` }} />
      </div>
    </div>
  )
}

/** One-line legend and the opacity slider, shown when the map is there. */
export function HeatmapLegend({ data, opacity, onOpacity }) {
  const empty = data?.grid ? normaliseGrid(data.grid).empty : false
  if (empty) {
    return (
      <p className="hm-legend__text">
        No patch stands out: covering any part of this image did not lower the AI score.
      </p>
    )
  }
  return (
    <div className="hm-legend">
      <p className="hm-legend__text">
        <span className="hm-legend__ramp" aria-hidden="true">
          <i /><i /><i /><i /><i />
        </span>
        Warmer = covering this patch lowered the AI score more.
      </p>
      <label className="hm-slider">
        <span className="label">Opacity</span>
        <input
          type="range"
          min="0"
          max="100"
          step="5"
          value={Math.round(opacity * 100)}
          onChange={(e) => onOpacity(Number(e.target.value) / 100)}
          style={{ '--fill': `${Math.round(opacity * 100)}%` }}
        />
        <span className="mono hm-slider__val">{Math.round(opacity * 100)}%</span>
      </label>
    </div>
  )
}
