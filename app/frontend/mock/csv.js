// Reads the report tables in results/tables/*.csv (first line "# caption", then a normal CSV)
// into the {caption, columns, rows} shape of GET /api/results. Mock only.
import fs from 'node:fs'

export function parseCsv(text) {
  const rows = []
  let row = []
  let field = ''
  let quoted = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++ } else quoted = false
      } else field += c
    } else if (c === '"') quoted = true
    else if (c === ',') { row.push(field); field = '' }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++
      row.push(field); rows.push(row); row = []; field = ''
    } else field += c
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row) }
  return rows.filter((r) => !(r.length === 1 && r[0] === ''))
}

// Numbers become numbers and empty cells null, as pandas -> JSON would send them.
const NUMBER = /^[+-]?\d+(\.\d+)?$/
const toValue = (s) => (s === '' ? null : NUMBER.test(s.trim()) ? Number(s) : s)

export function readTable(file) {
  const text = fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '')
  const nl = text.indexOf('\n')
  const first = text.slice(0, nl).replace(/\r$/, '')
  const hasCaption = first.startsWith('#')
  const caption = hasCaption ? first.replace(/^#\s*/, '') : ''
  const [columns, ...rows] = parseCsv(hasCaption ? text.slice(nl + 1) : text)
  return { caption, columns, rows: rows.map((r) => r.map(toValue)) }
}
