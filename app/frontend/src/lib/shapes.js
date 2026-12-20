// Hand-made shapes: torn paper outlines and a pen loop. Each one is built from a fixed seed,
// so it looks irregular but is the same on every load.

/** Small seeded random generator (mulberry32): returns a function that gives numbers in [0, 1). */
export function seeded(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * Outline of a torn piece of paper as an SVG path.
 * corners: [[x, y], ...] clockwise. Every edge is cut into short steps; each point is pushed
 * in or out by a slow wobble (the tear wanders) plus a fine tooth (the fibres).
 * `straight` lists the edges (by index) that were cut with scissors instead: they stay straight.
 */
export function tornPath(corners, { seed = 1, step = 11, wobble = 4, tooth = 1.8, straight = [] } = {}) {
  const rand = seeded(seed)
  const pts = []
  corners.forEach(([x0, y0], i) => {
    const [x1, y1] = corners[(i + 1) % corners.length]
    const len = Math.hypot(x1 - x0, y1 - y0)
    const n = Math.max(2, Math.round(len / step))
    // unit normal of this edge
    const nx = (y1 - y0) / len
    const ny = -(x1 - x0) / len
    const cut = straight.includes(i)
    let drift = 0
    for (let k = 0; k < n; k += 1) {
      const t = k / n
      drift = drift * 0.82 + (rand() - 0.5) * wobble * 0.9
      const edge = Math.sin(Math.PI * t) // 0 at the corners, so corners stay where they are
      const off = cut ? (rand() - 0.5) * 0.5 : (drift + (rand() - 0.5) * tooth * 2) * (0.35 + 0.65 * edge)
      pts.push([x0 + (x1 - x0) * t + nx * off, y0 + (y1 - y0) * t + ny * off])
    }
  })
  return `M${pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join('L')}Z`
}

/** Corners moved towards the centre by `by` (used for the photo inside its paper border). */
export function inset(corners, by) {
  const cx = corners.reduce((s, c) => s + c[0], 0) / corners.length
  const cy = corners.reduce((s, c) => s + c[1], 0) / corners.length
  return corners.map(([x, y]) => {
    const d = Math.hypot(x - cx, y - cy)
    return [x + ((cx - x) / d) * by, y + ((cy - y) / d) * by]
  })
}

/**
 * An ellipse drawn in one pen movement: it goes round a little more than once and does not
 * close exactly, like a circle drawn by hand around something.
 */
export function loopPath({ cx, cy, rx, ry, tilt = -10, turns = 1.07, start = 200, open = 0.06, steps = 96 }) {
  const rot = (tilt * Math.PI) / 180
  const pts = []
  for (let i = 0; i <= steps; i += 1) {
    const p = i / steps
    const a = ((start + 360 * turns * p) * Math.PI) / 180
    const grow = 1 - open / 2 + open * p // the radius grows a little on the way round
    const x = rx * grow * Math.cos(a)
    const y = ry * grow * Math.sin(a)
    pts.push([cx + x * Math.cos(rot) - y * Math.sin(rot), cy + x * Math.sin(rot) + y * Math.cos(rot)])
  }
  return `M${pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join('L')}`
}
