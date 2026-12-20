// One plain line that explains why Models A, B and C agree or disagree on an image.
// Every sentence restates a finding of the project (results/FINDINGS.md), never a number:
//   F2  A (ResNet-50 trained on SD v1.4) calls the fakes of most other generators "real".
//   F7  SD v1.5 and Wukong are easy for every model; ADM, VQDM and BigGAN are hard for every model.
//   F8/F11 C scores unseen generators just above real photos but far below 0.5; t_95, set from
//       real photos only, catches many of them.
//   F3  B (frozen CLIP features) carries over to other generators better than A.
import { VERDICT_LABEL, generatorName } from './format.js'

const SD_LIKE = ['sdv14', 'sdv15', 'wukong']
const HARD = ['adm', 'vqdm', 'biggan']

/**
 * results: [{model, verdict_at_05, verdict_at_t95}], truth: gallery item or null.
 * Returns {text, tone} with tone 'agree' | 'disagree'. `plain: true` marks the two sentences
 * that only count the verdicts and give no reason (the Compare page already says that itself).
 */
export function explain(results, truth) {
  const by = Object.fromEntries(results.map((r) => [r.model, r]))
  const A = by.A
  const B = by.B
  const C = by.C
  if (!A || !B || !C) return { text: 'Not every model answered, so they cannot be compared here.', tone: 'disagree' }

  const all = [A, B, C].flatMap((r) => [r.verdict_at_05, r.verdict_at_t95])
  const gen = truth?.label === 'fake' ? String(truth.generator).toLowerCase() : null
  const cFlips = C.verdict_at_05 === 'real' && C.verdict_at_t95 === 'fake'
  const aReal = A.verdict_at_t95 === 'real'
  const othersFake = B.verdict_at_t95 === 'fake' || C.verdict_at_t95 === 'fake'

  if (all.every((v) => v === all[0])) {
    if (all[0] === 'real' && gen && HARD.includes(gen)) {
      return {
        text: `All three call it real, but ${generatorName(gen)} made it: ADM, VQDM and BigGAN fakes are hard for every model.`,
        tone: 'agree',
      }
    }
    if (all[0] === 'fake' && gen === 'sdv14') {
      return { text: 'All three call it AI-generated: SD v1.4 is the generator every model was trained on.', tone: 'agree' }
    }
    if (all[0] === 'fake' && gen && SD_LIKE.includes(gen)) {
      return {
        text: `All three call it AI-generated: ${generatorName(gen)} images look like the SD v1.4 images every model was trained on.`,
        tone: 'agree',
      }
    }
    return { text: `All three models agree at both thresholds: ${VERDICT_LABEL[all[0]]}.`, tone: 'agree', plain: true }
  }

  if (aReal && cFlips) {
    return {
      text: 'A was trained on SD v1.4 and calls most other generators real. C scores this image just above real photos, so only its t_95 threshold calls it AI-generated.',
      tone: 'disagree',
    }
  }
  if (aReal && othersFake) {
    const both = B.verdict_at_t95 === 'fake' && C.verdict_at_t95 === 'fake'
    const who = both ? 'both CLIP models call' : `${B.verdict_at_t95 === 'fake' ? 'B' : 'C'} calls`
    return {
      text: `A was trained on SD v1.4 and calls most other generators real; ${who} this one AI-generated.`,
      tone: 'disagree',
    }
  }
  if (cFlips) {
    return {
      text: 'C scores this image just above real photos but far below 0.5, so only its t_95 threshold, set from real photos, calls it AI-generated.',
      tone: 'disagree',
    }
  }
  if (A.verdict_at_t95 === 'fake' && B.verdict_at_t95 === 'real' && C.verdict_at_t95 === 'real') {
    return { text: 'Only A, the ResNet-50 trained on pixels, calls it AI-generated; both CLIP models see a real photo.', tone: 'disagree' }
  }
  if (B.verdict_at_t95 !== C.verdict_at_t95) {
    return {
      text: `At t_95, B (frozen CLIP features) says ${VERDICT_LABEL[B.verdict_at_t95]} and C (CLIP adapted with LoRA) says ${VERDICT_LABEL[C.verdict_at_t95]}.`,
      tone: 'disagree',
    }
  }
  return { text: 'The models agree at t_95 but not at 0.5: the threshold decides the verdict here.', tone: 'disagree', plain: true }
}
