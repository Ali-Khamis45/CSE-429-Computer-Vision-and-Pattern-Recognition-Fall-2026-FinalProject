// Builds the SVG pictures of the root README into assets/readme/.
//
//   cd scripts/readme
//   npm install            (once; also run "npm install" in app/frontend, the fonts come from there)
//   node build_svgs.mjs
//
// Every number in the pictures is read from results/tables/*.md, results/index.csv or the
// saved scores of Model C (runs/20261211-0714_cliplora_jpeg/logits/). Nothing is typed in by hand.
//
// GitHub shows a README picture through <img>, where web fonts do not load. So all text is
// turned into outlines here, with the same three fonts as the app. Each picture is written twice:
// name.svg for GitHub's dark theme and name-light.svg for the light theme.
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import opentype from 'opentype.js'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const OUT = path.join(ROOT, 'assets/readme')
const RUN_C = 'runs/20261211-0714_cliplora_jpeg'
const UNSEEN = ['midjourney', 'sdv15', 'adm', 'glide', 'wukong', 'vqdm', 'biggan']

// ---------------------------------------------------------------- fonts and colours

const fontFile = (pkg, file) =>
  opentype.loadSync(path.join(ROOT, 'app/frontend/node_modules/@fontsource', pkg, 'files', file))
const F = {
  serif: fontFile('instrument-serif', 'instrument-serif-latin-400-normal.woff'),
  serifI: fontFile('instrument-serif', 'instrument-serif-latin-400-italic.woff'),
  sans: fontFile('ibm-plex-sans', 'ibm-plex-sans-latin-400-normal.woff'),
  sansM: fontFile('ibm-plex-sans', 'ibm-plex-sans-latin-500-normal.woff'),
  mono: fontFile('ibm-plex-mono', 'ibm-plex-mono-latin-400-normal.woff'),
}

// The dark theme is the app's palette. The light theme keeps the hues and darkens the two
// accents until they are readable on a pale ground.
const THEMES = [
  { file: '', plate: '#0B132B', panel: '#1C2541', rule: '#3A506B', text: '#E6ECF3', text2: '#A3B3C7', teal: '#5BC0BE', warm: '#FF8A5B', grain: 0.5 },
  { file: '-light', plate: '#F3F6FA', panel: '#E3E9F0', rule: '#BFCBD8', text: '#0B132B', text2: '#3A506B', teal: '#2A9896', warm: '#E0633A', grain: 0.35 },
]

// ---------------------------------------------------------------- text as outlines

const r1 = (n) => Math.round(n * 10) / 10
const MINUS = '\u2212'
const signed = (n, digits = 1) => (n < 0 ? MINUS : '') + Math.abs(n).toFixed(digits)

// Lays out one run of text. Returns the glyph positions and the width.
function layout(str, f, size, track = 0) {
  const glyphs = f.stringToGlyphs(str)
  const scale = size / f.unitsPerEm
  const items = []
  let x = 0
  glyphs.forEach((g, i) => {
    if (g.index === 0) throw new Error(`"${str}": a character is missing in the font`)
    items.push({ g, x })
    x += g.advanceWidth * scale + track * size
    if (i < glyphs.length - 1) x += f.getKerningValue(g, glyphs[i + 1]) * scale
  })
  return { items, width: glyphs.length ? x - track * size : 0 }
}

// A line made of parts: [{ s, f, size, fill, dy, track }]. dy moves a part down (for the 95 in t95).
// anchor: 'start' | 'middle' | 'end'. Returns { svg, width }.
function line(parts, { x, y, anchor = 'start', attrs = '' }) {
  const runs = parts.map((p) => ({ ...p, ...layout(p.s, p.f, p.size, p.track || 0) }))
  const width = runs.reduce((w, r) => w + r.width, 0)
  let x0 = anchor === 'end' ? x - width : anchor === 'middle' ? x - width / 2 : x
  let svg = ''
  for (const r of runs) {
    const d = r.items.map((it) => it.g.getPath(x0 + it.x, y + (r.dy || 0), r.size).toPathData(2)).join('')
    svg += `<path fill="${r.fill}" d="${d}"/>`
    x0 += r.width
  }
  return { svg: attrs ? `<g ${attrs}>${svg}</g>` : svg, width }
}
const text = (s, o) => line([{ s, f: o.f || F.sans, size: o.size, fill: o.fill, track: o.track }], o).svg
const widthOf = (s, f, size, track = 0) => layout(s, f, size, track).width
// Small capitals label in the mono font, as in the app.
const label = (s, o) => text(s.toUpperCase(), { f: F.mono, size: 13, track: 0.08, ...o })
// "t95" with a lowered 95.
const t95 = (f, size, fill) => [
  { s: 't', f, size, fill },
  { s: '95', f, size: size * 0.68, fill, dy: size * 0.16 },
]

// Breaks a sentence into lines that fit a width.
function wrap(s, f, size, max) {
  const lines = []
  let cur = ''
  for (const word of s.split(' ')) {
    const next = cur ? `${cur} ${word}` : word
    if (cur && widthOf(next, f, size) > max) { lines.push(cur); cur = word } else cur = next
  }
  if (cur) lines.push(cur)
  return lines
}
const paragraph = (s, { x, y, max, size, lead, fill, f = F.sans }) =>
  wrap(s, f, size, max).map((l, i) => text(l, { f, size, fill, x, y: y + i * lead })).join('')

// ---------------------------------------------------------------- data

// One markdown table of results/tables/<file>: the first table after the line that starts with `after`.
function table(file, after) {
  const lines = fs.readFileSync(path.join(ROOT, 'results/tables', file), 'utf8').split(/\r?\n/)
  let i = after ? lines.findIndex((l) => l.startsWith(after)) : 0
  if (i < 0) throw new Error(`${file}: no line starts with "${after}"`)
  while (!lines[i].startsWith('|')) i++
  const cells = (l) => l.split('|').slice(1, -1).map((c) => c.trim())
  const head = cells(lines[i])
  const rows = []
  for (i += 2; i < lines.length && lines[i].startsWith('|'); i++) {
    rows.push(Object.fromEntries(cells(lines[i]).map((c, k) => [head[k], c])))
  }
  return rows
}
const rowOf = (rows, test) => {
  const row = rows.find(test)
  if (!row) throw new Error('row not found')
  return row
}
const isC = (r) => r.Model.startsWith('C')

const T5 = 'T5_threshold.md'
const NUM = {
  t95: Number(rowOf(table(T5, 'Thresholds'), isC)['t_95 (logit)']),
  accAt05: Number(rowOf(table(T5, 'Accuracy at the usual threshold 0.5'), isC)['mean unseen (7)']),
  accAtT95: Number(rowOf(table(T5, 'Accuracy at t_95'), isC)['mean unseen (7)']),
  images: fs.readFileSync(path.join(ROOT, 'results/index.csv'), 'utf8').trim().split(/\r?\n/).length - 1,
}
{
  const t1 = table('T1_format_shortcut.md').filter((r) => r.Metric.startsWith('accuracy'))
  const mean = (name) => Number(rowOf(t1, (r) => r.Model === name).mean)
  NUM.shortcut = r1(mean('B on jpeg') - mean('B on orig'))
  // Heatmap methods in the main deletion test (detected fakes, blur fill). A method passes when
  // it beats the best control for at least one model.
  const t6 = table('T6_faithfulness.md', 'Detected fakes, deleted cells replaced by a blurred copy')
    .filter((r) => !r.Map.includes('control'))
  const methods = [...new Set(t6.map((r) => r.Map))]
  NUM.methods = methods.length
  NUM.passed = methods.filter((m) => t6.some((r) => r.Map === m && r['Beats the best control'] === 'yes'))
}

// Model C's scores (logits) on the 7 unseen generators: { real: [...], fake: [...] }, sorted.
function scoresC() {
  const out = { real: [], fake: [] }
  for (const g of UNSEEN) {
    const rows = fs.readFileSync(path.join(ROOT, RUN_C, 'logits', `${g}.csv`), 'utf8').trim().split(/\r?\n/).slice(1)
    for (const row of rows) {
      const [, lab, logit] = row.split(',')
      out[lab === '1' ? 'fake' : 'real'].push(Number(logit))
    }
  }
  out.real.sort((a, b) => a - b)
  out.fake.sort((a, b) => a - b)
  return out
}
const SCORES = scoresC()
// n values that follow the distribution: every (i + 0.5) / n quantile.
const quantiles = (sorted, n) => Array.from({ length: n }, (_, i) => sorted[Math.floor(((i + 0.5) / n) * sorted.length)])

// The size test of Model C (clean): per generator and for the mean, "own size -> resized".
function sizeArm(after) {
  const row = rowOf(table('T9_robustness.md', after), (r) => r.Model === 'C' && r.Condition === 'clean')
  const pairs = []
  for (const [col, cell] of Object.entries(row)) {
    if (!cell.includes('->')) continue
    const [own, resized] = cell.split('->').map(Number)
    pairs.push({ name: col, own, resized, mean: col.startsWith('mean') })
  }
  return pairs
}

// ---------------------------------------------------------------- shared drawing

// The frame of every picture: a rounded plate, a hairline edge and a little grain.
function frame(T, W, H, body, css = '', title = '') {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">
<title>${title}</title>
<defs>
<clipPath id="plate"><rect width="${W}" height="${H}" rx="14"/></clipPath>
<filter id="grain" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="7"/><feColorMatrix values="0 0 0 0 0.5  0 0 0 0 0.5  0 0 0 0 0.5  0 0 0 ${T.grain * 0.14} 0"/></filter>
<filter id="marker" x="-2%" y="-30%" width="104%" height="160%"><feTurbulence type="fractalNoise" baseFrequency="0.035 0.6" numOctaves="2" seed="4" result="n"/><feDisplacementMap in="SourceGraphic" in2="n" scale="3.2" xChannelSelector="R" yChannelSelector="G"/></filter>
</defs>
${css ? `<style>${css}@media (prefers-reduced-motion: reduce){*{animation:none!important}}</style>` : ''}
<g clip-path="url(#plate)">
<rect width="${W}" height="${H}" fill="${T.plate}"/>
<rect width="${W}" height="${H}" filter="url(#grain)"/>
${body}
</g>
<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="13.5" fill="none" stroke="${T.rule}" stroke-opacity="0.55"/>
</svg>
`
}

// The marker underline of the app's headline (two passes), stretched to a width.
const PASS_1 = 'M4 17C50 9 110 7.5 170 8S268 5.5 296 4c2.5 1 2.5 4 0 5.5C262 12 214 15.5 160 17S52 19.5 9 25C5 24.5 2.5 20 4 17z'
const PASS_2 = 'M112 24.5c48-4 118-6 172-9.5 2 .8 2 3 .5 3.8C232 22 164 24.2 114 27.6c-2.5-.4-3.2-2-2-3.1z'
function underline(x, y, w, fill, animated = false) {
  const pass = (d, mask) => `<path d="${d}" fill="${fill}"${animated ? ` mask="url(#${mask})"` : ''}/>`
  const masks = animated
    ? `<mask id="m1" maskUnits="userSpaceOnUse" x="-5" y="-12" width="310" height="54"><path class="draw d1" d="M0 14H300" stroke="#fff" stroke-width="44" fill="none"/></mask>
<mask id="m2" maskUnits="userSpaceOnUse" x="-5" y="-12" width="310" height="54"><path class="draw d2" d="M300 22H100" stroke="#fff" stroke-width="30" fill="none"/></mask>`
    : ''
  return `<g transform="translate(${r1(x)} ${r1(y)}) scale(${(w / 300).toFixed(4)} 1)">${masks}<g filter="url(#marker)">${pass(PASS_1, 'm1')}${pass(PASS_2, 'm2')}</g></g>`
}

// Time (0 to 1) at which a cubic-bezier(x1, 0, x2, 1) animation has covered the share p of its way.
function timeOfProgress(p, x1, x2) {
  const bez = (s, a, b) => 3 * (1 - s) * (1 - s) * s * a + 3 * (1 - s) * s * s * b + s * s * s
  let lo = 0, hi = 1
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2
    if (bez(mid, 0, 1) < p) lo = mid; else hi = mid
  }
  return bez((lo + hi) / 2, x1, x2)
}

// ---------------------------------------------------------------- 1. banner

// Title, subtitle, and below them 90 real and 90 fake test images placed by Model C's score.
// The threshold line starts at 0.5 and moves once to t95: the fakes it passes are now caught.
function banner(T) {
  const W = 1000, H = 424, PAD = 48
  const X0 = -10, X1 = 9
  const sx = (v) => PAD + ((v - X0) / (X1 - X0)) * (W - 2 * PAD)

  // title
  const size = 104, base = 140
  const lead = 'Real or '
  const wLead = widthOf(lead, F.serif, size)
  const wAcc = widthOf('imagined?', F.serifI, size)
  let body = text(lead, { f: F.serif, size, fill: T.text, x: PAD, y: base })
  body += text('imagined?', { f: F.serifI, size, fill: T.warm, x: PAD + wLead, y: base })
  body += underline(PAD + wLead - 6, base + 12, wAcc + 14, T.warm, true)
  body += text('Detecting AI-generated images from generators the model never saw', { size: 23, fill: T.text2, x: PAD, y: 202 })

  // the dots: bins of 6 px, stacked from the middle of the row outwards
  const PITCH = 6, R = 2.3, N = 90
  const swarm = (values, cy) => {
    const filled = new Map()
    return values.map((v) => {
      const bin = Math.round(sx(v) / PITCH)
      const k = filled.get(bin) || 0
      filled.set(bin, k + 1)
      const step = Math.ceil(k / 2) * (k % 2 ? 1 : -1)
      return { v, x: bin * PITCH, y: cy + step * PITCH }
    })
  }
  const yReal = 272, yFake = 338, yAxis = 378
  const xT = sx(NUM.t95), xHalf = sx(0), travel = xHalf - xT
  const START = 1.7, MOVE = 2.6 // seconds: when the line starts and how long it moves

  for (const d of swarm(quantiles(SCORES.real, N), yReal)) {
    body += `<circle cx="${d.x}" cy="${d.y}" r="${R}" fill="${T.teal}"/>`
  }
  for (const d of swarm(quantiles(SCORES.fake, N), yFake)) {
    const ring = `cx="${d.x}" cy="${d.y}" r="${R - 0.5}" stroke="${T.warm}" stroke-width="1" fill="${T.warm}"`
    if (d.v <= NUM.t95) body += `<circle ${ring} fill-opacity="0"/>` // missed at both thresholds
    else if (d.v > 0) body += `<circle ${ring}/>` // caught at both
    else {
      // caught when the line arrives
      const delay = START + MOVE * timeOfProgress((xHalf - d.x) / travel, 0.65, 0.35)
      body += `<circle ${ring} class="catch" style="animation-delay:${delay.toFixed(2)}s"/>`
    }
  }

  // axis, the place of 0.5, and the moving line
  body += `<path d="M${PAD} ${yAxis}H${W - PAD}" stroke="${T.rule}"/>`
  body += `<path d="M${r1(xHalf)} 232V${yAxis}" stroke="${T.rule}" stroke-dasharray="2 4"/>`
  body += label('0.5', { x: xHalf, y: 222, anchor: 'middle', fill: T.text2 })
  body += `<path class="thr" d="M${r1(xT)} 232V${yAxis}" stroke="${T.text}" stroke-width="1.5"/>`
  body += line(t95(F.mono, 14, T.text), { x: xT, y: 222, anchor: 'middle', attrs: 'class="arrive"' }).svg

  // legend
  let lx = PAD
  const key = (name, filled, colour) => {
    body += `<circle cx="${lx + 3}" cy="${H - 26.5}" r="2.8" stroke="${colour}" fill="${colour}" fill-opacity="${filled ? 1 : 0}"/>`
    body += label(name, { x: lx + 13, y: H - 22, fill: T.text2, size: 12 })
    lx += 13 + widthOf(name.toUpperCase(), F.mono, 12, 0.08) + 26
  }
  key('real photo', true, T.teal)
  key('fake, missed', false, T.warm)
  key('fake, caught', true, T.warm)
  body += label('Model C scores, 7 unseen generators', { x: W - PAD, y: H - 22, anchor: 'end', fill: T.text2, size: 12 })

  const css = `
.draw{stroke-dasharray:300;animation:draw .6s cubic-bezier(.23,1,.32,1) .5s both}
.d2{animation-duration:.4s;animation-delay:1.05s}
@keyframes draw{from{stroke-dashoffset:300}to{stroke-dashoffset:0}}
.thr{animation:slide ${MOVE}s cubic-bezier(.65,0,.35,1) ${START}s both}
@keyframes slide{from{transform:translateX(${r1(travel)}px)}to{transform:translateX(0)}}
.catch{animation:catch .45s ease-out both}
@keyframes catch{from{fill-opacity:0}to{fill-opacity:1}}
.arrive{animation:arrive .5s ease-out ${(START + MOVE - 0.2).toFixed(1)}s both}
@keyframes arrive{from{opacity:0}to{opacity:1}}
`
  return frame(T, W, H, body, css, 'Real or imagined? Detecting AI-generated images from generators the model never saw')
}

// ---------------------------------------------------------------- 2. results at a glance

function glance(T) {
  const W = 1000, H = 440, PAD = 48
  let body = ''
  const cell = (name, source, x, y, w) => {
    body += label(name, { x, y, fill: T.text2 })
    body += label(source, { x: x + w, y, anchor: 'end', fill: T.teal })
  }

  // the main result, across the top
  cell('Model C on 7 unseen generators', 'Table T5', PAD, 62, W - 2 * PAD)
  const size = 92, base = 160
  const before = `${NUM.accAt05.toFixed(1)}%`, after = `${NUM.accAtT95.toFixed(1)}%`
  const wB = widthOf(before, F.serif, size), wA = widthOf(after, F.serif, size)
  body += text(before, { f: F.serif, size, fill: T.text2, x: PAD, y: base })
  const ax = PAD + wB + 28, ay = base - 30 // arrow, drawn (the fonts have no arrow glyph)
  body += `<path d="M${r1(ax)} ${ay}h52m-13-10l13 10l-13 10" fill="none" stroke="${T.teal}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>`
  const xA = ax + 52 + 28
  body += text(after, { f: F.serif, size, fill: T.text, x: xA, y: base })
  body += underline(xA - 4, base + 10, wA + 8, T.teal)
  const xP = Math.max(612, xA + wA + 56)
  body += paragraph('Accuracy with the usual 0.5 threshold, then with a threshold set from 2,000 real photos. Same weights, no retraining.',
    { x: xP, y: 106, max: W - PAD - xP, size: 19, lead: 28, fill: T.text2 })

  body += `<path d="M${PAD} 224H${W - PAD}" stroke="${T.rule}"/>`

  // three smaller results
  const cols = [
    { name: 'File-format shortcut', source: 'Table T1', big: `${signed(NUM.shortcut)} points`,
      note: 'Accuracy lost once real and fake images get the same JPEG encoding.' },
    { name: 'Heatmaps', source: 'Table T6', big: `${NUM.passed.length} of ${NUM.methods}`,
      note: `methods passed the deletion test: ${NUM.passed.join(', ')}.` },
    { name: 'Data', source: 'index.csv', big: NUM.images.toLocaleString('en-US'),
      note: 'images. Training on SD v1.4 only, testing on 8 generators.' },
  ]
  const GAP = 48, CW = (W - 2 * PAD - 2 * GAP) / 3
  cols.forEach((c, i) => {
    const x = PAD + i * (CW + GAP)
    if (i) body += `<path d="M${r1(x - GAP / 2)} 248V${H - 34}" stroke="${T.rule}"/>`
    cell(c.name, c.source, x, 264, CW)
    body += text(c.big, { f: F.serif, size: 62, fill: T.text, x, y: 332 })
    body += paragraph(c.note, { x, y: 366, max: CW, size: 17.5, lead: 25, fill: T.text2 })
  })
  const title = `Results at a glance. Model C on 7 unseen generators: ${before} accuracy at 0.5, ${after} at t95. File-format shortcut: ${signed(NUM.shortcut)} points. ${cols[1].big} heatmap ${cols[1].note} ${cols[2].big} images.`
  return frame(T, W, H, body, '', title)
}

// ---------------------------------------------------------------- 3. threshold figure

// Histogram of Model C's scores: real photos above the line, fakes below, with both thresholds.
function threshold(T) {
  const W = 1000, H = 466, PAD = 48
  const X0 = -10, X1 = 9, BIN = 0.25
  const sx = (v) => PAD + ((v - X0) / (X1 - X0)) * (W - 2 * PAD)
  const count = (values) => {
    const bins = new Array(Math.round((X1 - X0) / BIN)).fill(0)
    for (const v of values) bins[Math.min(bins.length - 1, Math.max(0, Math.floor((v - X0) / BIN)))]++
    return bins
  }
  const real = count(SCORES.real), fake = count(SCORES.fake)
  const top = Math.max(...real, ...fake)
  const Y0 = 262, TALL = 132 // the middle line, and the height of the tallest bar
  const bw = sx(X0 + BIN) - sx(X0)
  const xT = sx(NUM.t95), xHalf = sx(0)

  let body = text('Where Model C puts 14,000 test images', { f: F.serif, size: 31, fill: T.text, x: PAD, y: 58 })
  body += label('7 unseen generators, 1,000 real and 1,000 fake each', { x: PAD, y: 82, fill: T.text2 })
  body += label(`${RUN_C}/logits`, { x: W - PAD, y: 82, anchor: 'end', fill: T.text2, size: 12 })

  // the band between the two thresholds
  body += `<rect x="${r1(xT)}" y="${Y0 - TALL - 14}" width="${r1(xHalf - xT)}" height="${2 * TALL + 28}" fill="${T.panel}" fill-opacity="0.75"/>`
  body += label('Called real at 0.5, caught at ', { x: (xT + xHalf) / 2 - 12, y: Y0 + TALL - 4, anchor: 'middle', fill: T.text2, size: 12 })
  body += line(t95(F.mono, 12.5, T.text2), { x: (xT + xHalf) / 2 - 12 + widthOf('CALLED REAL AT 0.5, CAUGHT AT ', F.mono, 12, 0.08) / 2 + 2, y: Y0 + TALL - 4 }).svg

  const bars = (bins, colour, dir) => bins.map((n, i) => {
    if (!n) return ''
    const h = Math.max(1.5, (n / top) * TALL)
    return `<rect x="${r1(sx(X0 + i * BIN) + 1)}" y="${r1(dir < 0 ? Y0 - 1 - h : Y0 + 1)}" width="${r1(bw - 2)}" height="${r1(h)}" rx="1.2" fill="${colour}"/>`
  }).join('')
  body += bars(real, T.teal, -1) + bars(fake, T.warm, 1)
  body += `<path d="M${PAD} ${Y0}H${W - PAD}" stroke="${T.rule}"/>`

  // thresholds with the accuracy each one gives
  const mark = (x, name, acc, strong) => {
    body += `<path d="M${r1(x)} ${Y0 - TALL - 14}V${Y0 + TALL + 14}" stroke="${strong ? T.text : T.text2}" stroke-width="${strong ? 1.5 : 1}"${strong ? '' : ' stroke-dasharray="3 4"'}/>`
    body += line(name, { x: x + 10, y: Y0 - TALL + 2 }).svg
    body += text(`${acc.toFixed(1)}%`, { f: F.serif, size: 38, fill: strong ? T.text : T.text2, x: x + 10, y: Y0 - TALL + 40 })
    body += text('accuracy', { size: 14, fill: T.text2, x: x + 10, y: Y0 - TALL + 60 })
  }
  mark(xT, [...t95(F.mono, 14, T.text), { s: ` = ${signed(NUM.t95, 2)}`, f: F.mono, size: 14, fill: T.text }], NUM.accAtT95, true)
  mark(xHalf, [{ s: '0.5 (logit 0)', f: F.mono, size: 14, fill: T.text2 }], NUM.accAt05, false)

  // names of the two groups, next to their bars
  body += text('7,000 real photos', { f: F.sansM, size: 16, fill: T.text, x: xT + 10, y: Y0 - 14 })
  body += text('7,000 AI-generated images', { f: F.sansM, size: 16, fill: T.text, x: sx(6.3), y: Y0 + 30, anchor: 'end' })

  // axis
  for (const v of [-8, -4, 0, 4, 8]) {
    body += `<path d="M${r1(sx(v))} ${Y0 + TALL + 14}v5" stroke="${T.rule}"/>`
    body += text(signed(v, 0), { f: F.mono, size: 12.5, fill: T.text2, x: sx(v), y: Y0 + TALL + 36, anchor: 'middle' })
  }
  body += label('score (logit)', { x: W - PAD, y: Y0 + TALL + 56, anchor: 'end', fill: T.text2, size: 12 })
  const title = `Histogram of Model C's scores for 7,000 real photos and 7,000 AI-generated images from 7 unseen generators. With the threshold at 0.5 accuracy is ${NUM.accAt05}%. With t95 = ${NUM.t95} it is ${NUM.accAtT95}%.`
  return frame(T, W, H, body, '', title)
}

// ---------------------------------------------------------------- 4. size test

// Two slope charts: what resizing does to Model C at t95. Thin lines are the generators,
// the thick line is the mean of the 7 unseen ones.
function sizeTest(T) {
  const W = 1000, H = 452, PAD = 48
  const armR = sizeArm('Size test, arm R (real photos resized to the fake size): FPR')
  const armF = sizeArm('Size test, arm F (fakes resized to 375 px): TPR')
  let body = ''

  const panel = (x, w, heading, sub, pairs, right) => {
    body += text(heading, { f: F.serif, size: 29, fill: T.text, x, y: 58 })
    body += label(sub, { x, y: 82, fill: T.text2 })
    const top = 128, bottom = 372
    const sy = (v) => bottom - (v / 100) * (bottom - top)
    const xa = x + 132, xb = x + w - 88
    for (const v of [0, 50, 100]) {
      body += `<path d="M${xa} ${sy(v)}H${xb}" stroke="${T.rule}" stroke-opacity="${v ? 0.45 : 1}"/>`
      body += text(`${v}%`, { f: F.mono, size: 12.5, fill: T.text2, x, y: sy(v) + 4 })
    }
    for (const p of pairs.filter((q) => !q.mean)) {
      body += `<path d="M${xa} ${r1(sy(p.own))}L${xb} ${r1(sy(p.resized))}" stroke="${T.text2}" stroke-opacity="0.5" stroke-width="1.2"/>`
    }
    const m = pairs.find((q) => q.mean)
    body += `<path d="M${xa} ${r1(sy(m.own))}L${xb} ${r1(sy(m.resized))}" stroke="${T.warm}" stroke-width="3" stroke-linecap="round"/>`
    // the two values of the mean, beside the ends of its line
    for (const [px, v, anchor, dx] of [[xa, m.own, 'end', -14], [xb, m.resized, 'start', 14]]) {
      body += `<circle cx="${px}" cy="${r1(sy(v))}" r="5.5" fill="${T.warm}" stroke="${T.plate}" stroke-width="2"/>`
      body += text(`${v.toFixed(1)}%`, { f: F.serif, size: 30, fill: T.text, x: px + dx, y: sy(v) + 10, anchor })
    }
    body += label('own size', { x: xa, y: 400, anchor: 'middle', fill: T.text2, size: 12 })
    body += label(right, { x: xb, y: 400, anchor: 'middle', fill: T.text2, size: 12 })
  }
  const half = (W - 2 * PAD - 56) / 2
  panel(PAD, half, 'Real photos called AI-generated', 'Photos resized to the size of the fakes', armR, 'resized')
  panel(PAD + half + 56, half, 'AI-generated images caught', 'Fakes resized to 375 px, the size of the photos', armF, 'resized')
  body += `<path d="M${W / 2} 40V${H - 60}" stroke="${T.rule}"/>`
  body += `<path d="M${PAD} ${H - 26}h26" stroke="${T.warm}" stroke-width="3" stroke-linecap="round"/>`
  body += label('mean of the 7 unseen generators', { x: PAD + 36, y: H - 22, fill: T.text2, size: 12 })
  body += `<path d="M${PAD + 330} ${H - 26}h26" stroke="${T.text2}" stroke-opacity="0.5" stroke-width="1.2"/>`
  body += label('one generator', { x: PAD + 366, y: H - 22, fill: T.text2, size: 12 })
  body += label('Model C at t95, Table T9', { x: W - PAD, y: H - 22, anchor: 'end', fill: T.text2, size: 12 })
  const mR = armR.find((q) => q.mean), mF = armF.find((q) => q.mean)
  const title = `Size test of Model C. Real photos called AI-generated: ${mR.own}% at their own size, ${mR.resized}% when resized to the size of the fakes. AI-generated images caught: ${mF.own}% at their own size, ${mF.resized}% when resized to 375 px. Means of the 7 unseen generators.`
  return frame(T, W, H, body, '', title)
}

// ---------------------------------------------------------------- write the files

fs.mkdirSync(OUT, { recursive: true })
const pictures = { banner, glance, threshold, 'size-test': sizeTest }
for (const T of THEMES) {
  for (const [name, draw] of Object.entries(pictures)) {
    const file = path.join(OUT, `${name}${T.file}.svg`)
    const svg = draw(T)
    fs.writeFileSync(file, svg)
    console.log(`${path.relative(ROOT, file)}  ${(svg.length / 1024).toFixed(0)} KB`)
  }
}
console.log(NUM)
