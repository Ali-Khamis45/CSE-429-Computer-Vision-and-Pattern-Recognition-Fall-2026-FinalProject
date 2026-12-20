// The large serif headline of a page: plain words, then one italic word in the accent colour.
// With `underline`, a hand-drawn stroke is drawn once under the italic word.
import { Serif } from './Serif.jsx'
import './Headline.css'

/**
 * lead: the upright words. accent: the italic word(s).
 * tone: 'teal' | 'warm' | 'quiet'. size: 'xl' (empty Detect page), 'l' or 'm'.
 * stack: the italic words start a second line. muted: the upright words are quiet too ("Not sure.").
 */
export function Headline({ lead, accent, tone = 'teal', size = 'l', underline = false, stack = false, muted = false }) {
  return (
    <h1 className={`headline headline--${size} ${stack ? 'headline--stack' : ''} ${muted ? 'headline--muted' : ''}`}>
      {lead}{' '}
      <em className={`headline__accent headline__accent--${tone}`}>
        <Serif text={accent} />
        {underline && <Underline />}
      </em>
    </h1>
  )
}

// Two passes of a marker: a long stroke that thickens in the middle, then a shorter one back.
// Filled shapes, not lines, so the thickness can be uneven.
function Underline() {
  return (
    <svg className="headline__stroke" viewBox="0 0 300 30" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        {/* pushes the outline around a little, so the edge is dry and uneven like a marker */}
        <filter id="marker-edge" x="-2%" y="-30%" width="104%" height="160%">
          <feTurbulence type="fractalNoise" baseFrequency="0.035 0.6" numOctaves="2" seed="4" result="noise" />
          <feDisplacementMap in="SourceGraphic" in2="noise" scale="3.2" xChannelSelector="R" yChannelSelector="G" />
        </filter>
      </defs>
      <g filter="url(#marker-edge)">
        <path
          className="headline__pass headline__pass--1"
          d="M4 17C50 9 110 7.5 170 8S268 5.5 296 4c2.5 1 2.5 4 0 5.5C262 12 214 15.5 160 17S52 19.5 9 25C5 24.5 2.5 20 4 17z"
        />
        <path
          className="headline__pass headline__pass--2"
          d="M112 24.5c48-4 118-6 172-9.5 2 .8 2 3 .5 3.8C232 22 164 24.2 114 27.6c-2.5-.4-3.2-2-2-3.1z"
        />
      </g>
    </svg>
  )
}
