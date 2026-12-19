// Occlusion heatmap: the 16 x 16 grid drawn inside crop_box (the square the model saw,
// in original image pixels), plus the controls under the verdict.
import { useEffect, useRef, useState } from 'react'
import { HEATMAP_FALLBACK_MS } from '../config.js'
import './Heatmap.css'

// Transparent -> orange -> pale yellow: brighter = more evidence for "AI-generated".
function colour(t) {
  const a = Math.min(1, Math.pow(t, 0.85))
  const r = 255
  const g = Math.round(110 + 130 * t)
  const b = Math.round(40 + 140 * t * t)
  return [r, g, b, Math.round(235 * a)]
}

/** Positive part of the grid, scaled to [0, 1] by its largest value. */
export function normaliseGrid(grid) {
  const flat = grid.flat().map(Number)
  const max = Math.max(...flat.filter(Number.isFinite), 0)
  if (max <= 0) return { cells: grid.map((row) => row.map(() => 0)), empty: true }
  return { cells: grid.map((row) => row.map((v) => (Number.isFinite(+v) ? Math.max(0, +v) / max : 0))), empty: false }
}

export function HeatmapOverlay({ frame, imageWidth, imageHeight, heatmap, opacity, smooth }) {
  const canvasRef = useRef(null)
  const [x0, y0, x1, y1] = heatmap.crop_box
  const sx = frame.w / imageWidth
  const sy = frame.h / imageHeight
  const box = { left: x0 * sx, top: y0 * sy, width: (x1 - x0) * sx, height: (y1 - y0) * sy }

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
    ctx.imageSmoothingEnabled = smooth
    ctx.imageSmoothingQuality = 'high'

    if (Array.isArray(heatmap.grid) && heatmap.grid.length) {
      const { cells } = normaliseGrid(heatmap.grid)
      const rows = cells.length
      const cols = cells[0].length
      const small = document.createElement('canvas')
      small.width = cols
      small.height = rows
      const img = small.getContext('2d').createImageData(cols, rows)
      cells.forEach((row, r) =>
        row.forEach((t, c) => img.data.set(colour(t), (r * cols + c) * 4)),
      )
      small.getContext('2d').putImageData(img, 0, 0)
      ctx.drawImage(small, 0, 0, w, h)
    } else if (heatmap.overlay_png_base64) {
      const img = new Image()
      img.onload = () => ctx.drawImage(img, 0, 0, w, h)
      img.src = `data:image/png;base64,${heatmap.overlay_png_base64}`
    }
  }, [heatmap, box.width, box.height, smooth])

  return (
    <div className="hm-overlay" aria-hidden="true">
      <div className="hm-overlay__box" style={box}>
        <canvas ref={canvasRef} className="hm-overlay__canvas" style={{ opacity }} />
        <span className="hm-overlay__tag micro">What the model sees</span>
      </div>
    </div>
  )
}

const secs = (ms) => (ms / 1000).toFixed(1)

function Progress({ startedAt, expectedMs }) {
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
    <div className="hm-progress" role="progressbar" aria-label="Computing the occlusion heatmap" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(fill * 100)}>
      <div className="hm-progress__row">
        <span>Hiding 225 patches, one at a time…</span>
        <span className="mono">
          {secs(elapsed)} s <span className="hm-progress__exp">/ ~{secs(expectedMs)} s</span>
        </span>
      </div>
      <div className="hm-progress__bar">
        <div className="hm-progress__fill" style={{ transform: `scaleX(${fill})` }} />
      </div>
    </div>
  )
}

export function HeatmapControls({ state, expectedMs = HEATMAP_FALLBACK_MS, visible, onShow, onToggle, opacity, onOpacity, smooth, onSmooth }) {
  const { status, data } = state
  const empty = data?.grid ? normaliseGrid(data.grid).empty : false

  if (status === 'loading') return <Progress startedAt={state.startedAt} expectedMs={expectedMs} />

  if (status !== 'done') {
    return (
      <div className="hm-controls">
        <button type="button" className="btn" onClick={onShow}>
          Show heatmap
        </button>
        <span className="hm-controls__hint">Occlusion map · 225 positions · about {secs(expectedMs)} s</span>
      </div>
    )
  }

  return (
    <div className="hm-controls hm-controls--done">
      <div className="hm-controls__row">
        <button type="button" className="btn btn--ghost" onClick={onToggle} aria-pressed={visible}>
          {visible ? 'Hide heatmap' : 'Show heatmap'}
        </button>
        <label className="hm-slider">
          <span className="micro">Opacity</span>
          <input
            type="range"
            min="0"
            max="100"
            step="5"
            value={Math.round(opacity * 100)}
            onChange={(e) => onOpacity(Number(e.target.value) / 100)}
            disabled={!visible}
          />
          <span className="mono hm-slider__val">{Math.round(opacity * 100)}%</span>
        </label>
        <label className="hm-check">
          <input type="checkbox" checked={smooth} onChange={(e) => onSmooth(e.target.checked)} disabled={!visible} />
          Smooth
        </label>
      </div>
      <div className="hm-controls__row hm-controls__row--info">
        {empty ? (
          <p className="hm-controls__note">
            No patch raised the fake score: hiding any part of this image did not make it look less AI-generated.
          </p>
        ) : (
          <div className="hm-legend">
            <span className="hm-legend__ramp" aria-hidden="true" />
            <span className="hm-legend__labels">
              <span>no effect</span>
              <span>hiding it lowers the fake score most</span>
            </span>
          </div>
        )}
        <p className="hm-controls__hint">
          Model {data.model} · 16 × 16 occlusion cells · <span className="mono">{(data.time_ms / 1000).toFixed(1)} s</span>
        </p>
      </div>
    </div>
  )
}
