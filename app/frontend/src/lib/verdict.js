// The plain sentences under the verdicts, on Detect and on Compare. Every word and number comes
// from the answer of POST /api/predict for this image: logit, t_95, verdict_at_t95, verdict_at_05.
// One thing is added here: a score very close to the threshold reads "Not sure" (UNSURE_BAND).
// "t_95" in a sentence is shown as t95 with a subscript (components/Sticker.jsx, WithT95).
import { VERDICT_LABEL, generatorName } from './format.js'

/**
 * A score closer than this to the threshold, in logits, is shown as "Not sure" and not as a
 * verdict. This is a display choice of the demo. It was not tuned on any data.
 */
export const UNSURE_BAND = 1
export const UNSURE_BAND_TEXT = UNSURE_BAND === 1 ? '1 logit' : `${UNSURE_BAND} logits`

/**
 * An upload whose shorter side is below this many pixels gets the small-image note on Detect.
 * The size test (finding F10) found that the models react to image size.
 */
export const SMALL_SIDE_PX = 300
/** The part of "How it works" that the note links to: #/about?at=size-test */
export const SIZE_TEST_ID = 'size-test'

/**
 * What the screen says for one model at one threshold: 'fake', 'real' or 'unsure'.
 * r: one entry of results. mode: 't95' (the model's own threshold) or '05' (logit 0).
 * Outside the band the verdict is the one the backend sent.
 */
export function shownVerdict(r, mode = 't95') {
  const threshold = mode === 't95' ? r.t_95 : 0
  if (Math.abs(r.logit - threshold) < UNSURE_BAND) return 'unsure'
  return mode === 't95' ? r.verdict_at_t95 : r.verdict_at_05
}

/** 4.7234 -> "4.72" (a distance between two logits, never negative). */
const dist = (v) => Math.abs(v).toFixed(2)

/**
 * r: one entry of results. Returns { where, at05 }:
 *   where: "The score is 4.72 above the calibrated threshold."
 *          "The score is within 1 logit of the calibrated threshold (0.42 above), so the model cannot tell."
 *   at05:  "At 0.5, the verdict changes to Real."  or  "At 0.5, the verdict is the same."
 */
export function explainDecision(r) {
  const shown = shownVerdict(r, 't95')
  const other = shownVerdict(r, '05')
  const side = r.verdict_at_t95 === 'fake' ? 'above' : 'below' // AI-generated means: logit above t_95
  const gap = Math.abs(r.logit - r.t_95)
  // inside the band the gap is cut, not rounded, so 0.997 reads "0.99" and never "1.00"
  const where =
    shown === 'unsure'
      ? `The score is within ${UNSURE_BAND_TEXT} of the calibrated threshold (${(Math.floor(gap * 100) / 100).toFixed(2)} ${side}), so the model cannot tell.`
      : `The score is ${dist(gap)} ${side} the calibrated threshold.`
  let at05 = `At 0.5, the verdict changes to ${VERDICT_LABEL[other]}.`
  if (other === shown) at05 = shown === 'unsure' ? 'At 0.5, it cannot tell either.' : 'At 0.5, the verdict is the same.'
  else if (other === 'unsure') at05 = `At 0.5, the score is within ${UNSURE_BAND_TEXT} of that threshold, so the model cannot tell.`
  else if (shown === 'unsure') at05 = `At 0.5, the verdict is ${VERDICT_LABEL[other]}.`
  return { where, at05, changes: other !== shown }
}

/** "an ADM image", "an SD v1.4 image", "a Midjourney image": the article follows the sound. */
const article = (name) => (/^(ADM|SD)\b/.test(name) ? 'an' : 'a')

/** What a gallery image really is, or null when its label is not known. */
export function sampleKind(item) {
  if (item?.label === 'real') return 'a real photo'
  if (item?.label !== 'fake' || !item.generator) return null
  const name = generatorName(item.generator)
  return `${article(name)} ${name} image`
}

/**
 * For a gallery image the truth is known: say what it is and whether the verdict is right.
 * selection: the current image. Returns null for an upload, and for a gallery image whose label
 * is missing, because then nobody knows the answer. With "Not sure" there is no verdict to judge,
 * so the sentence only says what the sample is (right: null).
 */
export function explainTruth(selection, verdict) {
  if (selection?.kind !== 'gallery' || !VERDICT_LABEL[verdict]) return null
  const what = sampleKind(selection.item)
  if (!what) return null
  if (verdict === 'unsure') return { text: `This sample is ${what}.`, right: null }
  const right = selection.item.label === verdict
  return { text: `This sample is ${what}, so the verdict is ${right ? 'right' : 'wrong'}.`, right }
}

/* ------------------------------------------------------------------ Compare */

const AT = { t95: 't_95', '05': '0.5' }

const and = (items) => (items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`)
const unsureOf = (rows) => rows.filter((r) => r.verdict === 'unsure')

/** "Frozen CLIP is right", "ResNet-50 and Frozen CLIP are wrong", "CLIP + LoRA is not sure" */
const group = (rows, one, many) => `${and(rows.map((r) => r.name))} ${rows.length === 1 ? one : many}`

/** One model by name, two as "two models": "two models call this image real", "Frozen CLIP calls it real". */
const sayGroup = (rows, one, many) => (rows.length === 1 ? `${rows[0].name} ${one}` : `two models ${many}`)

/** The verdicts of three rows in words, for rows where at least one model is not sure. */
function tally(rows) {
  const reals = rows.filter((r) => r.verdict === 'real')
  const fakes = rows.filter((r) => r.verdict === 'fake')
  const unsure = unsureOf(rows)
  if (unsure.length === rows.length) return 'none of the three can tell'
  const parts = []
  if (reals.length) parts.push(sayGroup(reals, 'calls this image real', 'call this image real'))
  const it = reals.length ? 'it' : 'this image' // "this image" once, in the first part that needs it
  if (fakes.length) parts.push(sayGroup(fakes, `flags ${it} as AI-generated`, `flag ${it} as AI-generated`))
  parts.push(sayGroup(unsure, 'is not sure', 'are not sure'))
  return and(parts)
}

/**
 * One sentence about the verdicts of the three models at one threshold.
 * rows: [{ name, verdict }] with verdict 'fake' | 'real' | 'unsure', mode: 't95' | '05'.
 * Returns a list of pieces [{ text, mark }]; the marked piece is the part to stress
 * (mark: 'quiet' for a piece about a model that is not sure: it takes no side, so it gets no colour).
 *   "All three models agree at t_95."
 *   "At 0.5, only Frozen CLIP flags this image as AI-generated."
 *   "CLIP + LoRA is not sure at t_95; the other two say real."
 */
export function compareMain(rows, mode) {
  if (rows.length < 3) return [{ text: 'Not every model answered, so they cannot be compared here.' }]
  const unsure = unsureOf(rows)
  if (unsure.length > 0) {
    const sure = rows.filter((r) => r.verdict !== 'unsure')
    if (sure.length === 0) return [{ text: `At ${AT[mode]}, ` }, { text: 'none of the three', mark: 'quiet' }, { text: ' can tell.' }]
    if (sure.length === 1) return [{ text: `At ${AT[mode]}, ` }, { text: `only ${sure[0].name}`, mark: true }, { text: ' gives a verdict.' }]
    if (sure[0].verdict !== sure[1].verdict) {
      return [{ text: `At ${AT[mode]}, the models give ` }, { text: 'three different answers', mark: true }, { text: '.' }]
    }
    return [
      { text: `${unsure[0].name} is not sure`, mark: 'quiet' },
      { text: ` at ${AT[mode]}; the other two say ${sure[0].verdict === 'fake' ? 'AI-generated' : 'real'}.` },
    ]
  }
  const fakes = rows.filter((r) => r.verdict === 'fake')
  if (fakes.length === 0 || fakes.length === rows.length) {
    return [{ text: 'All three', mark: true }, { text: ` models agree at ${AT[mode]}.` }]
  }
  const alone = fakes.length === 1 ? fakes[0] : rows.find((r) => r.verdict === 'real')
  return [
    { text: `At ${AT[mode]}, ` },
    { text: `only ${alone.name}`, mark: true },
    { text: alone.verdict === 'fake' ? ' flags this image as AI-generated.' : ' calls this image real.' },
  ]
}

/** The same image at the other threshold, as one plain sentence. `shown` are the rows on screen. */
export function compareOther(rows, mode, shown) {
  if (rows.length < 3 || shown.length < 3) return null
  if (rows.every((r, i) => r.verdict === shown[i].verdict)) return `At ${AT[mode]}, every verdict is the same.`
  if (unsureOf(rows).length > 0) return `At ${AT[mode]}, ${tally(rows)}.`
  const fakes = rows.filter((r) => r.verdict === 'fake')
  if (fakes.length === 0) return `At ${AT[mode]}, all three call this image real.`
  if (fakes.length === rows.length) return `At ${AT[mode]}, all three flag this image as AI-generated.`
  const alone = fakes.length === 1 ? fakes[0] : rows.find((r) => r.verdict === 'real')
  return alone.verdict === 'fake'
    ? `At ${AT[mode]}, only ${alone.name} flags this image as AI-generated.`
    : `At ${AT[mode]}, only ${alone.name} calls this image real.`
}

/**
 * For a gallery image with a known label: what it is and which models are right at this threshold.
 * A model that is not sure is neither right nor wrong.
 * Returns null for uploads and for samples without a label.
 */
export function compareTruth(selection, rows, mode) {
  if (selection?.kind !== 'gallery' || rows.length < 3) return null
  const what = sampleKind(selection.item)
  if (!what) return null
  const right = rows.filter((r) => r.verdict === selection.item.label)
  const unsure = unsureOf(rows)
  if (unsure.length === rows.length) return `This sample is ${what}. At ${AT[mode]} none of the three can tell.`
  if (unsure.length > 0) {
    const wrong = rows.filter((r) => r.verdict !== 'unsure' && r.verdict !== selection.item.label)
    const parts = []
    if (right.length) parts.push(group(right, 'is right', 'are right'))
    if (wrong.length) parts.push(group(wrong, 'is wrong', 'are wrong'))
    parts.push(group(unsure, 'is not sure', 'are not sure'))
    return `This sample is ${what}, so at ${AT[mode]} ${and(parts)}.`
  }
  let who = 'all three are right'
  if (right.length === 0) who = 'all three are wrong'
  else if (right.length === 1) who = `only ${right[0].name} is right`
  else if (right.length === 2) who = `${right[0].name} and ${right[1].name} are right`
  return `This sample is ${what}, so at ${AT[mode]} ${who}.`
}
