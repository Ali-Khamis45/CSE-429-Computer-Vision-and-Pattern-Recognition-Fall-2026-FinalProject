// The round paper sticker with an asterisk. It always points to a footnote that starts with
// the same asterisk. tone: 'warm' (AI-generated, the heatmap) or 'teal'.
export function Sticker({ tone = 'warm', className = '' }) {
  return (
    <svg className={`sticker sticker--${tone} ${className}`} viewBox="-56 -56 112 112" aria-hidden="true">
      <circle r="52" />
      <path d="M0 -27V27M-27 0H27M-19 -19 19 19M-19 19 19 -19" />
    </svg>
  )
}

/** t95 with the 95 as a subscript, as it is written in the report. */
export const T95 = () => (
  <span className="t95">
    t<sub>95</sub>
  </span>
)

/** A sentence that contains "t_95" (from lib/explain.js, lib/verdict.js), with the subscript. */
export function WithT95({ text }) {
  const parts = String(text).split('t_95')
  return parts.flatMap((part, i) => (i ? [<T95 key={i} />, part] : [part]))
}
