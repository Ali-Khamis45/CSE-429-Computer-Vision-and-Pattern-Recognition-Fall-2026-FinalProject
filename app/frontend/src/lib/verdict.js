// The plain sentences under the verdicts, on Detect and on Compare. Every word and number comes
// from the answer of POST /api/predict for this image: logit, t_95, verdict_at_t95, verdict_at_05.
// "t_95" in a sentence is shown as t95 with a subscript (components/Sticker.jsx, WithT95).
import { VERDICT_LABEL, generatorName } from './format.js'

/** 4.7234 -> "4.72" (a distance between two logits, never negative). */
const dist = (v) => Math.abs(v).toFixed(2)

/**
 * r: one entry of results. Returns { where, at05 }:
 *   where: "The score is 4.72 above the calibrated threshold."
 *   at05:  "At 0.5, the verdict changes to Real."  or  "At 0.5, the verdict is the same."
 */
export function explainDecision(r) {
  const above = r.verdict_at_t95 === 'fake' // AI-generated means: logit above t_95
  const where = `The score is ${dist(r.logit - r.t_95)} ${above ? 'above' : 'below'} the calibrated threshold.`
  const at05 =
    r.verdict_at_05 === r.verdict_at_t95
      ? 'At 0.5, the verdict is the same.'
      : `At 0.5, the verdict changes to ${VERDICT_LABEL[r.verdict_at_05]}.`
  return { where, at05, changes: r.verdict_at_05 !== r.verdict_at_t95 }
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
 * is missing, because then nobody knows the answer.
 */
export function explainTruth(selection, verdict) {
  if (selection?.kind !== 'gallery' || (verdict !== 'real' && verdict !== 'fake')) return null
  const what = sampleKind(selection.item)
  if (!what) return null
  const right = selection.item.label === verdict
  return { text: `This sample is ${what}, so the verdict is ${right ? 'right' : 'wrong'}.`, right }
}

/* ------------------------------------------------------------------ Compare */

const AT = { t95: 't_95', '05': '0.5' }

/**
 * One sentence about the verdicts of the three models at one threshold.
 * rows: [{ name, verdict }], mode: 't95' | '05'.
 * Returns a list of pieces [{ text, mark }]; the marked piece is the part to stress.
 *   "All three models agree at t_95."
 *   "At 0.5, only Frozen CLIP flags this image as AI-generated."
 */
export function compareMain(rows, mode) {
  if (rows.length < 3) return [{ text: 'Not every model answered, so they cannot be compared here.' }]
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
 * Returns null for uploads and for samples without a label.
 */
export function compareTruth(selection, rows, mode) {
  if (selection?.kind !== 'gallery' || rows.length < 3) return null
  const what = sampleKind(selection.item)
  if (!what) return null
  const right = rows.filter((r) => r.verdict === selection.item.label)
  let who = 'all three are right'
  if (right.length === 0) who = 'all three are wrong'
  else if (right.length === 1) who = `only ${right[0].name} is right`
  else if (right.length === 2) who = `${right[0].name} and ${right[1].name} are right`
  return `This sample is ${what}, so at ${AT[mode]} ${who}.`
}
