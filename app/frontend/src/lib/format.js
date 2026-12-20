const MINUS = '\u2212'

/** -3.1234 -> "−3.12", 2 -> "+2.00" */
export function fmtLogit(v, digits = 2) {
  if (v == null || !Number.isFinite(Number(v))) return 'n/a'
  const n = Number(v)
  const s = Math.abs(n).toFixed(digits)
  if (Number(s) === 0) return s
  return (n < 0 ? MINUS : '+') + s
}

export const fmtInt = (v) => (v == null ? 'n/a' : Number(v).toLocaleString('en-US'))

export function fmtPct(v, digits = 1) {
  if (v == null || !Number.isFinite(Number(v))) return 'n/a'
  return `${Number(v).toFixed(digits)}%`
}

const WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
/** 8 -> "eight" (numbers up to ten are written as words in the prose); 12 -> "12" */
export const numberWord = (n) => WORDS[n] ?? String(n)

/** Scrolls to a part of a long page. (Not a link: the hash is already used by the routes.) */
export function scrollToId(id) {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  document.getElementById(id)?.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' })
}

export const VERDICT_LABEL = { real: 'Real', fake: 'AI-generated', unsure: 'Not sure' }

/** "C · CLIP + LoRA" -> { letter: 'C', name: 'CLIP + LoRA' } (short_name of /api/about). */
export function splitShortName(short, fallbackLetter = '') {
  const m = /^\s*([A-Z])\s*[·:.-]\s*(.+)$/.exec(String(short ?? ''))
  return m ? { letter: m[1], name: m[2] } : { letter: fallbackLetter, name: String(short ?? '') }
}

const GENERATOR_NAMES = {
  midjourney: 'Midjourney',
  sdv14: 'SD v1.4',
  sdv15: 'SD v1.5',
  adm: 'ADM',
  glide: 'GLIDE',
  wukong: 'Wukong',
  vqdm: 'VQDM',
  biggan: 'BigGAN',
  chatgpt: 'ChatGPT',
  gemini: 'Gemini',
}

export function generatorName(id) {
  if (!id) return ''
  return GENERATOR_NAMES[String(id).toLowerCase()] ?? String(id).replace(/[_-]+/g, ' ').replace(/^\w/, (c) => c.toUpperCase())
}

// `name` is the screen name used until /api/about answers (its models[].short_name replaces it);
// `short` is the one-line description under it on the Compare cards.
export const MODEL_INFO = {
  A: { name: 'A · ResNet-50', short: 'ResNet-50, fine-tuned on pixels' },
  B: { name: 'B · Frozen CLIP', short: 'Linear probe on frozen CLIP ViT-L/14' },
  C: { name: 'C · CLIP + LoRA', short: 'CLIP ViT-L/14, adapted with LoRA' },
}
