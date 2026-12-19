// Renders one {caption, columns, rows} table from GET /api/results. Nothing is typed by hand:
// - rows may be lists (in column order) or objects keyed by column name
// - a first column "Part" splits the table into groups; columns empty in a whole group are hidden
// - numbers keep the decimals of their column (97 next to 85.5 is shown as 97.0); strings as sent
// - accuracy cells (generator / mean columns of an accuracy part) get a faint tint from 50 to 100
import { Fragment, useMemo } from 'react'
import { generatorName } from '../lib/format.js'
import './DataTable.css'

const GENERATORS = ['midjourney', 'sdv14', 'sdv15', 'adm', 'glide', 'wukong', 'vqdm', 'biggan']

const isEmpty = (v) => v === null || v === undefined || v === ''
const isNum = (v) => typeof v === 'number' && Number.isFinite(v)
const decimalsOf = (n) => {
  const s = String(n)
  if (s.includes('e')) return 0
  const i = s.indexOf('.')
  return i < 0 ? 0 : s.length - i - 1
}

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

function rowKind(first) {
  const s = String(first ?? '')
  if (/\(published\)/i.test(s)) return 'published'
  const m = s.match(/^([ABC])(:|$)/)
  return m ? `model-${m[1]}` : ''
}

function formatCell(v, decimals) {
  if (isEmpty(v)) return ''
  if (isNum(v)) return v.toFixed(decimals)
  return String(v)
}

export function DataTable({ table, label }) {
  const groups = useMemo(() => buildGroups(table), [table])
  const columns = table.columns ?? []

  return (
    <div className="dtable">
      {groups.map((g, gi) => (
        <Fragment key={gi}>
          {g.name && <h4 className="dtable__part">{g.name}</h4>}
          <div className="dtable__scroll" tabIndex={0} role="region" aria-label={`${label}${g.name ? `, ${g.name}` : ''}`}>
            <table>
              <thead>
                <tr>
                  {g.keep.map((c) => (
                    <th key={c} scope="col" className={g.rows.some((r) => isNum(r[c])) ? 'is-num' : ''}>
                      {GENERATORS.includes(String(columns[c]).toLowerCase()) ? generatorName(columns[c]) : columns[c]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {g.rows.map((row, ri) => {
                  const accuracyRow =
                    g.accuracyTable || (g.metricCol >= 0 && /accuracy/i.test(String(row[g.metricCol] ?? '')))
                  return (
                    <tr key={ri} className={rowKind(row[g.keep[0]])}>
                      {g.keep.map((c, ci) => {
                        const v = row[c]
                        const tint =
                          accuracyRow && isNum(v) && isTintColumn(columns[c]) && v > 50 && v <= 100
                            ? Math.min(1, (v - 50) / 50)
                            : 0
                        const Cell = ci === 0 ? 'th' : 'td'
                        return (
                          <Cell
                            key={c}
                            scope={ci === 0 ? 'row' : undefined}
                            className={isNum(v) ? 'is-num' : ''}
                            style={tint ? { '--tint': tint.toFixed(3) } : undefined}
                          >
                            {formatCell(v, g.decimals[c])}
                          </Cell>
                        )
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Fragment>
      ))}
    </div>
  )
}
