// The picture on the empty Detect page: two torn photos taped side by side, one real and one
// generated, both from our own gallery. Both are printed as the same halftone, one in warm dots
// and one in teal dots, and which photo gets the warm dots is picked at random on every page
// load, so the colour does not say which is which. A pen loop runs across both; a sticker on the
// seam marks the footnote. Clicking a photo loads that gallery image into the detector.
import { useEffect, useState } from 'react'
import { api, isAbort } from '../api/client.js'
import { treatedPhoto } from '../lib/collage.js'
import { inset, loopPath, tornPath } from '../lib/shapes.js'
import { useOnReconnect } from '../state/health.jsx'
import './Collage.css'

// Which gallery images to show. If one is missing on this computer, the first real photo and
// the first generated image of the gallery are used instead.
export const COLLAGE = { real: 'biggan_real_1', made: 'chatgpt_03', subject: 'dogs' }

// Picked once when the page loads (not on every render): the dot colour of each photo.
const TONES = Math.random() < 0.5 ? { real: 'warm', made: 'teal' } : { real: 'teal', made: 'warm' }

// Everything is drawn in one 1240 x 560 box, so the collage scales as a whole.
// Corners go clockwise from the top left. The two pieces overlap along the tear in the middle.
const LEFT = {
  corners: [[40, 58], [672, 38], [626, 510], [30, 526]],
  box: { x: 26, y: 36, w: 650, h: 494 },
  seed: 11,
  focus: [0.55, 0.4],
  zoom: 1.12,
}
const RIGHT = {
  corners: [[650, 62], [1194, 80], [1204, 520], [600, 540]],
  box: { x: 596, y: 60, w: 612, h: 484 },
  seed: 47,
  focus: [0.6, 0.3],
  zoom: 1.75,
}
for (const piece of [LEFT, RIGHT]) {
  piece.paper = tornPath(piece.corners, { seed: piece.seed, wobble: 5.5, tooth: 2.2 })
  piece.photo = tornPath(inset(piece.corners, 9), { seed: piece.seed + 3, wobble: 3.2, tooth: 1.3, step: 14 })
}

const LOOP = loopPath({ cx: 636, cy: 292, rx: 208, ry: 120, tilt: -9, turns: 1.1, start: 228, open: 0.11 })

// A strip of tape: straight long sides, short sides cut with a zigzag.
const TAPE = (() => {
  const w = 168
  const h = 40
  const teeth = 5
  const left = Array.from({ length: teeth * 2 + 1 }, (_, i) => [i % 2 ? 5 : 0, (h * i) / (teeth * 2)])
  const right = left.map(([x, y]) => [w - x, y])
  return `M${[...left.slice().reverse(), ...right].map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join('L')}Z`
})()

/** The two gallery items of the collage, or null until the gallery answers. */
function useCollageItems() {
  const [items, setItems] = useState(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const ctrl = new AbortController()
    api
      .gallery({ signal: ctrl.signal })
      .then((list) => {
        if (!Array.isArray(list)) return
        const real = list.find((i) => i.id === COLLAGE.real)
        const made = list.find((i) => i.id === COLLAGE.made)
        setItems({
          real: real ?? list.find((i) => i.label === 'real'),
          made: made ?? list.find((i) => i.label === 'fake'),
          asPlanned: Boolean(real && made),
        })
      })
      .catch((err) => !isAbort(err) && setItems(null))
    return () => ctrl.abort()
  }, [attempt])
  useOnReconnect(() => setAttempt((n) => n + 1))
  return items
}

/** The halftone picture of one gallery item as a data URL, or null while it is made. */
function useTreated(item, piece, tone) {
  const [src, setSrc] = useState(null)
  const url = item?.image_url
  useEffect(() => {
    if (!url) {
      setSrc(null)
      return undefined
    }
    const ctrl = new AbortController()
    treatedPhoto(url, {
      tone,
      w: Math.round(piece.box.w * 1.5),
      h: Math.round(piece.box.h * 1.5),
      focus: piece.focus,
      zoom: piece.zoom,
      signal: ctrl.signal,
    })
      .then(setSrc)
      .catch(() => {})
    return () => ctrl.abort()
  }, [url, piece, tone])
  return src
}

function Piece({ piece, id, src, label, onPick }) {
  const act = onPick ? { role: 'button', tabIndex: 0, 'aria-label': label, onClick: onPick } : {}
  return (
    <g
      className={`collage__piece ${onPick ? 'is-live' : ''}`}
      filter="url(#collage-lift)"
      onKeyDown={(e) => {
        if (onPick && (e.key === 'Enter' || e.key === ' ')) {
          e.preventDefault()
          onPick()
        }
      }}
      {...act}
    >
      <path className="collage__paper" d={piece.paper} />
      <clipPath id={`collage-clip-${id}`}>
        <path d={piece.photo} />
      </clipPath>
      <g clipPath={`url(#collage-clip-${id})`}>
        <rect className="collage__blank" x={piece.box.x} y={piece.box.y} width={piece.box.w} height={piece.box.h} />
        {src && (
          <image
            className="collage__photo"
            href={src}
            x={piece.box.x}
            y={piece.box.y}
            width={piece.box.w}
            height={piece.box.h}
            preserveAspectRatio="none"
          />
        )}
      </g>
    </g>
  )
}

/** onPick(item) is called with the gallery item of the photo that was clicked. */
export function Collage({ onPick, onReady }) {
  const items = useCollageItems()
  const left = useTreated(items?.real, LEFT, TONES.real)
  const right = useTreated(items?.made, RIGHT, TONES.made)

  // Tell the page whether the planned pair is shown, so the footnote can name the subject.
  useEffect(() => {
    onReady?.(items ? { shown: Boolean(items.real && items.made), asPlanned: items.asPlanned } : null)
  }, [items]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <svg className="collage" viewBox="0 0 1240 560" role="group" aria-label="Two photos side by side: one is real, one was generated">
      <defs>
        {/* contact shadow under paper, tape and sticker */}
        <filter id="collage-lift" x="-10%" y="-10%" width="120%" height="130%">
          <feDropShadow dx="0" dy="6" stdDeviation="7" floodColor="#03060f" floodOpacity="0.55" />
        </filter>
      </defs>

      <Piece
        piece={LEFT}
        id="left"
        src={left}
        label="Check the photo on the left"
        onPick={items?.real && onPick ? () => onPick(items.real) : undefined}
      />
      <Piece
        piece={RIGHT}
        id="right"
        src={right}
        label="Check the photo on the right"
        onPick={items?.made && onPick ? () => onPick(items.made) : undefined}
      />

      <path className="collage__tape" d={TAPE} transform="translate(-22 104) rotate(-33)" />
      <path className="collage__loop" d={LOOP} />

      {/* on the seam, touching both photos: it belongs to neither */}
      <g className="collage__sticker" transform="translate(618 508) rotate(11)" filter="url(#collage-lift)">
        <circle r="52" />
        <path d="M0 -27V27M-27 0H27M-19 -19 19 19M-19 19 19 -19" />
      </g>
    </svg>
  )
}
