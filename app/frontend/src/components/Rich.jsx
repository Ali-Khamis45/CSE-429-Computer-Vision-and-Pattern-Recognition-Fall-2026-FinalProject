// Text that comes from the backend (table captions, column names): `code` in backticks is set
// in mono, and t_95 / t_99 get their subscript, as in the report.
export function Rich({ text }) {
  const out = []
  const s = String(text ?? '')
  const re = /`([^`]+)`|\bt_(\d\d)\b/g
  let last = 0
  for (const m of s.matchAll(re)) {
    if (m.index > last) out.push(s.slice(last, m.index))
    out.push(
      m[1] ? (
        <code key={m.index}>{m[1]}</code>
      ) : (
        <span key={m.index} className="t95">
          t<sub>{m[2]}</sub>
        </span>
      ),
    )
    last = m.index + m[0].length
  }
  if (last < s.length) out.push(s.slice(last))
  return out
}
