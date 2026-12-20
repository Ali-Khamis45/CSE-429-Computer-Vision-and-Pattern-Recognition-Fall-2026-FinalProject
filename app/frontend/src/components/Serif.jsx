// Text set in the serif face. Its hyphen is as long as a dash and has wide gaps beside it, so
// "AI-generated" reads like "AI – generated". The character stays a plain hyphen; it is only
// drawn narrower and pulled closer to the letters (.hy in global.css). "t_95" and "t_99" get
// their subscript, and `code` in backticks is set in mono, as in components/Rich.jsx.
export function Serif({ text }) {
  const out = []
  const s = String(text ?? '')
  const re = /-|`([^`]+)`|\bt_(\d\d)\b/g
  let last = 0
  for (const m of s.matchAll(re)) {
    if (m.index > last) out.push(s.slice(last, m.index))
    if (m[0] === '-') {
      out.push(
        <span key={m.index} className="hy">
          -
        </span>,
      )
    } else if (m[1]) {
      out.push(<code key={m.index}>{m[1]}</code>)
    } else {
      out.push(
        <span key={m.index} className="t95">
          t<sub>{m[2]}</sub>
        </span>,
      )
    }
    last = m.index + m[0].length
  }
  if (last < s.length) out.push(s.slice(last))
  return out
}
