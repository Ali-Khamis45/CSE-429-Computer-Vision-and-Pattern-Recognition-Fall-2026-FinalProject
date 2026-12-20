// Renders one {caption, columns, rows} table from GET /api/results. Nothing is typed by hand:
// - rows may be lists (in column order) or objects keyed by column name
// - a first column "Part" splits the table into parts; one part is shown at a time, chosen
//   from a numbered list above the table. Columns that are empty in the whole part are hidden
// - numbers keep the decimals of their column (97 next to 85.5 is shown as 97.0); strings as sent
// - accuracy cells (generator / mean columns of an accuracy part) get a faint paper tint,
//   from none at 50% to the strongest at 100%
import { useMemo, useState } from 'react'
import { generatorName } from '../lib/format.js'
import { Rich } from './Rich.jsx'
import './DataTable.css'

const GENERATORS = ['midjourney', 'sdv14', 'sdv15', 'adm', 'glide', 'wukong', 'vqdm', 'biggan']
const MINUS = '\u2212'

const isEmpty = (v) => v === null || v === undefined || v === ''
const isNum = (v) => typeof v === 'number' && Number.isFinite(v)
const decimalsOf = (n) => {
  const s = String(n)
  if (s.includes('e')) return 0
  const i = s.indexOf('.')
  return i < 0 ? 0 : s.length - i - 1
}
// "-0.77 [-1.17, -0.39]": a string made of numbers. Set in mono, with real minus signs.
const NUMERIC_TEXT = /^[\s\d.,+\-[\]%of]+$/
const looksNumeric = (v) => typeof v === 'string' && /\d/.test(v) && NUMERIC_TEXT.test(v)

function toRows(table) {
  const cols = table.columns ?? []
  return (table.rows ?? []).map((r) => (Array.isArray(r) ? r : cols.map((c) => r?.[c])))
}

function isTintColumn(name) {
  const n = String(name).toLowerCase()
  return GENERATORS.includes(n) || n.startsWith('mean')
}

function buildGroups(table) {
  const columns = table.columns ?? []
  const rows = toRows(table)
  const grouped = String(columns[0]).toLowerCase() === 'part'
  const groups = []
  if (grouped) {
    for (const row of rows) {
      const name = String(row[0] ?? '')
      let g = groups.find((x) => x.name === name)
      if (!g) groups.push((g = { name, rows: [] }))
      g.rows.push(row)
    }
  } else {
    groups.push({ name: null, rows })
  }

  return groups.map((g) => {
    const start = grouped ? 1 : 0
    const keep = []
    for (let c = start; c < columns.length; c++) {
      if (g.rows.some((r) => !isEmpty(r[c]))) keep.push(c)
    }
    const decimals = {}
    for (const c of keep) {
      decimals[c] = Math.max(0, ...g.rows.map((r) => (isNum(r[c]) ? decimalsOf(r[c]) : 0)))
    }
    const metricCol = columns.findIndex((c) => String(c).toLowerCase() === 'metric')
    const context = `${g.name ?? ''} ${table.caption ?? ''}`.toLowerCase()
    const accuracyTable = grouped ? /accuracy/.test(String(g.name).toLowerCase()) : /accuracy/.test(context)
    return { ...g, keep, decimals, metricCol, accuracyTable }
  })
}

// "A: ResNet-50, fine-tuned" -> the letter is set apart; "(published)" rows are quieter.
function rowKind(first) {
  return /\(published\)/i.test(String(first ?? '')) ? 'is-published' : ''
}
function firstCell(text) {
  const m = /^([A-D](?: v\d)?(?: \+ aug)?)(?::\s*(.+))?$/.exec(text)
  if (!m) return <Rich text={text} />
  return (
    <>
      <b className="dtable__letter">{m[1]}</b>
      {m[2] && <Rich text={m[2]} />}
    </>
  )
}

function formatCell(v, decimals) {
  if (isEmpty(v)) return ''
  if (isNum(v)) return v.toFixed(decimals).replace('-', MINUS)
  if (looksNumeric(v)) return v.replace(/-(?=\d)/g, MINUS)
  return String(v)
}

export function DataTable({ table, label }) {
  const groups = useMemo(() => buildGroups(table), [table])
  const columns = table.columns ?? []
  const [part, setPart] = useState(0)
  const g = groups[Math.min(part, groups.length - 1)]
  if (!g) return null

  return (
    <div className="dtable">
      {groups.length > 1 && (
        <ol className="dtable__parts" aria-label={`Parts of ${label}`}>
          {groups.map((x, i) => (
            <li key={i}>
              <button type="button" aria-pressed={i === part} onClick={() => setPart(i)} title={x.name}>
                <span className="dtable__no">{i + 1}</span>
                <span className="dtable__partname">
                  <Rich text={x.name} />
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}
      {g.name && (
        <p className="dtable__caption">
          <span className="dtable__no">{part + 1}</span>
          <Rich text={g.name} />
        </p>
      )}

      <div className="dtable__scroll" tabIndex={0} role="region" aria-label={`${label}${g.name ? `, ${g.name}` : ''}`}>
        <table>
          <thead>
            <tr>
              {g.keep.map((c) => (
                <th key={c} scope="col" className={g.rows.some((r) => isNum(r[c]) || looksNumeric(r[c])) ? 'is-num' : ''}>
                  {GENERATORS.includes(String(columns[c]).toLowerCase()) ? generatorName(columns[c]) : <Rich text={columns[c]} />}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {g.rows.map((row, ri) => {
              const accuracyRow = g.accuracyTable || (g.metricCol >= 0 && /accuracy/i.test(String(row[g.metricCol] ?? '')))
              // a little air before a new model starts (A, A, A, B, B ...), instead of a rule per row
              const newBlock = ri > 0 && g.keep.length > 1 && String(row[g.keep[0]] ?? '') !== String(g.rows[ri - 1][g.keep[0]] ?? '') && g.rows.length > 8
              return (
                <tr key={ri} className={`${rowKind(row[g.keep[0]])} ${newBlock ? 'is-new' : ''}`}>
                  {g.keep.map((c, ci) => {
                    const v = row[c]
                    const tint =
                      accuracyRow && isNum(v) && isTintColumn(columns[c]) && v > 50 && v <= 100 ? Math.min(1, (v - 50) / 50) : 0
                    const Cell = ci === 0 ? 'th' : 'td'
                    return (
                      <Cell
                        key={c}
                        scope={ci === 0 ? 'row' : undefined}
                        className={isNum(v) || looksNumeric(v) ? 'is-num' : ''}
                        style={tint ? { '--tint': tint.toFixed(3) } : undefined}
                      >
                        {ci === 0 && typeof v === 'string' ? firstCell(v) : formatCell(v, g.decimals[c])}
                      </Cell>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
