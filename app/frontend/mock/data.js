// Fake data for the mock API. Nothing here is a result: the gallery images are generated
// pictures, the logits are drawn around rough centres so that the demo behaves like the real
// models (Model C puts unseen generators just above the real band, below 0.5, and so on).
// The thresholds and the report tables are read from results/ (see mockApi.js).

// ---------- deterministic randomness ----------
export function hash32(input) {
  let h = 0x811c9dc5
  const bytes = typeof input === 'string' ? Buffer.from(input) : input
  // Large uploads: hashing a sample is enough to make the result stable per file.
  const step = Math.max(1, Math.floor(bytes.length / 65536))
  for (let i = 0; i < bytes.length; i += step) {
    h ^= bytes[i]
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

export function rng(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(rand) {
  const u = Math.max(rand(), 1e-9)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand())
}

// ---------- gallery ----------
const GENIMAGE = 'GenImage val (mock picture)'
const EXTRA = 'Extra test set, newer tool (mock picture)'
export const GALLERY = [
  { id: 'real-01', generator: 'sdv14', label: 'real', w: 500, h: 375, source: GENIMAGE },
  { id: 'real-02', generator: 'midjourney', label: 'real', w: 375, h: 500, source: GENIMAGE },
  { id: 'real-03', generator: 'biggan', label: 'real', w: 640, h: 427, source: GENIMAGE },
  { id: 'real-04', generator: 'glide', label: 'real', w: 500, h: 333, source: GENIMAGE },
  { id: 'sdv14-01', generator: 'sdv14', label: 'fake', w: 512, h: 512, source: GENIMAGE },
  { id: 'sdv15-01', generator: 'sdv15', label: 'fake', w: 512, h: 512, source: GENIMAGE },
  { id: 'wukong-01', generator: 'wukong', label: 'fake', w: 512, h: 512, source: GENIMAGE },
  { id: 'midjourney-01', generator: 'midjourney', label: 'fake', w: 1024, h: 1024, source: GENIMAGE },
  { id: 'glide-01', generator: 'glide', label: 'fake', w: 256, h: 256, source: GENIMAGE },
  { id: 'adm-01', generator: 'adm', label: 'fake', w: 256, h: 256, source: GENIMAGE },
  { id: 'vqdm-01', generator: 'vqdm', label: 'fake', w: 256, h: 256, source: GENIMAGE },
  { id: 'biggan-01', generator: 'biggan', label: 'fake', w: 128, h: 128, source: GENIMAGE },
  { id: 'chatgpt-01', generator: 'chatgpt', label: 'fake', w: 1024, h: 1536, source: EXTRA },
  { id: 'gemini-01', generator: 'gemini', label: 'fake', w: 1024, h: 1024, source: EXTRA },
]

export function galleryJson() {
  return GALLERY.map(({ id, generator, label, source }) => ({
    id,
    generator,
    label,
    source,
    thumb_url: `/api/gallery/${id}/thumb`,
    image_url: `/api/gallery/${id}/image`,
  }))
}

// A generated picture. The dashed square is the crop Model C sees, to check overlay alignment.
export function gallerySvg(item, thumb = false) {
  const { w, h } = item
  const rand = rng(hash32(item.id))
  const bgHue = Math.floor(rand() * 360)
  const blobs = Array.from({ length: 7 }, () => ({
    cx: rand() * w,
    cy: rand() * h,
    r: (0.15 + rand() * 0.35) * Math.min(w, h),
    hue: Math.floor(rand() * 360),
  }))
  const s = Math.min(w, h)
  const x0 = (w - s) / 2
  const y0 = (h - s) / 2
  const fs = Math.max(9, Math.round(s / 16))
  const outW = thumb ? 256 : w
  const outH = thumb ? Math.round((256 * h) / w) : h
  const defs = blobs
    .map(
      (b, i) =>
        `<radialGradient id="g${i}"><stop offset="0" stop-color="hsl(${b.hue} 65% 62%)" stop-opacity=".9"/>` +
        `<stop offset="1" stop-color="hsl(${b.hue} 65% 40%)" stop-opacity="0"/></radialGradient>`,
    )
    .join('')
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${outW}" height="${outH}" viewBox="0 0 ${w} ${h}">
<defs>${defs}<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="hsl(${bgHue} 28% 20%)"/><stop offset="1" stop-color="hsl(${(bgHue + 50) % 360} 28% 8%)"/></linearGradient></defs>
<rect width="${w}" height="${h}" fill="url(#bg)"/>
${blobs.map((b, i) => `<circle cx="${b.cx.toFixed(1)}" cy="${b.cy.toFixed(1)}" r="${b.r.toFixed(1)}" fill="url(#g${i})"/>`).join('\n')}
<rect x="${x0}" y="${y0}" width="${s}" height="${s}" fill="none" stroke="rgba(255,255,255,.4)" stroke-width="${Math.max(1, s / 200)}" stroke-dasharray="${fs / 2} ${fs / 2}"/>
<text x="${fs * 0.7}" y="${h - fs * 0.7}" font-family="monospace" font-size="${fs}" fill="rgba(255,255,255,.8)">MOCK ${item.generator} ${item.label}</text>
</svg>`
}

// ---------- fake model outputs ----------
// Rough logit centres per model and kind of image, in the spirit of FINDINGS F2, F8 and F11.
const CENTRE = {
  A: { real: -14.7, sdlike: 11, midjourney: -5, glide: -13, adm: -14.9, vqdm: -14.8, biggan: -15, newer: -10 },
  B: { real: -3.0, sdlike: 4.5, midjourney: 1.6, glide: 0.6, adm: -1.2, vqdm: -1.5, biggan: -1.5, newer: -0.5 },
  C: { real: -9.0, sdlike: 8.0, midjourney: -3.1, glide: -5.5, adm: -8.4, vqdm: -8.0, biggan: -7.3, newer: -6.0 },
}
const SPREAD = { A: 2.5, B: 1.2, C: 0.9 }
const UPLOAD_KINDS = ['real', 'real', 'real', 'sdlike', 'midjourney', 'glide', 'biggan', 'newer']

export function kindOf(item) {
  if (item.label === 'real') return 'real'
  if (['sdv14', 'sdv15', 'wukong'].includes(item.generator)) return 'sdlike'
  if (item.generator in CENTRE.C) return item.generator
  return 'newer'
}

export function kindForUpload(seed) {
  return UPLOAD_KINDS[seed % UPLOAD_KINDS.length]
}

export function fakeLogit(model, kind, seed) {
  const rand = rng(seed ^ hash32(model))
  return CENTRE[model][kind] + SPREAD[model] * gaussian(rand)
}

// Occlusion-like 16 x 16 grid in logit units: two blobs of evidence and some noise.
export function fakeGrid(seed) {
  const rand = rng(seed)
  const blobs = Array.from({ length: 2 }, () => ({
    x: 3 + rand() * 10,
    y: 3 + rand() * 10,
    s: 1.5 + rand() * 2.5,
    a: 1 + rand() * 2.5,
  }))
  const grid = []
  for (let y = 0; y < 16; y++) {
    const row = []
    for (let x = 0; x < 16; x++) {
      let v = 0.25 * gaussian(rand)
      for (const b of blobs) v += b.a * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.s ** 2))
      row.push(Math.round(v * 1000) / 1000)
    }
    grid.push(row)
  }
  return grid
}

// The square each model sees, in original pixels.
// B and C (CLIP preprocess): shorter side to 224, centre 224 -> the central square.
// A: shorter side to 256, centre 224 -> the central 224/256 of that square.
export function cropBox(model, width, height) {
  const side = Math.min(width, height) * (model === 'A' ? 224 / 256 : 1)
  const x0 = (width - side) / 2
  const y0 = (height - side) / 2
  return [x0, y0, x0 + side, y0 + side].map((v) => Math.round(v * 100) / 100)
}

// ---------- /api/about ----------
// The example of the shape documented in README.md ("API: /api/about shape").
export const ABOUT = {
  task: {
    question: 'Is this image a real photo, or was it made by an image generator?',
    train_generator: 'sdv14',
    n_test_generators: 8,
    n_unseen_generators: 7,
  },
  data: {
    source: 'GenImage',
    real_source: 'ImageNet photos',
    train_real: 18000,
    train_fake: 18000,
    holdout_real: 2000,
    holdout_fake: 2000,
    test_real_per_generator: 1000,
    test_fake_per_generator: 1000,
    generators: [
      { id: 'midjourney', name: 'Midjourney', resolution_px: 1024 },
      { id: 'sdv14', name: 'Stable Diffusion v1.4', resolution_px: 512 },
      { id: 'sdv15', name: 'Stable Diffusion v1.5', resolution_px: 512 },
      { id: 'adm', name: 'ADM', resolution_px: 256 },
      { id: 'glide', name: 'GLIDE', resolution_px: 256 },
      { id: 'wukong', name: 'Wukong', resolution_px: 512 },
      { id: 'vqdm', name: 'VQDM', resolution_px: 256 },
      { id: 'biggan', name: 'BigGAN', resolution_px: 128 },
    ],
  },
  jpeg_protocol: {
    quality: 95,
    real_format: 'JPEG',
    fake_format: 'PNG',
    model: 'B',
    mean_acc_orig: 82.3,
    mean_acc_jpeg: 77.9,
    largest_drop: { generator: 'biggan', points: 15.4 },
  },
  // name: the full label of the project's tables (matches the Model column of T2/T5);
  // short_name: the name for the screen (the dot is U+00B7).
  models: [
    { id: 'A', name: 'A: ResNet-50, fine-tuned', short_name: 'A · ResNet-50', input: 'pixels', in_demo: true, unseen_acc_05: 65.8, unseen_acc_t95: 66.8, mean_ap: 73.4 },
    { id: 'B', name: 'B: linear probe on frozen CLIP (UnivFD-style)', short_name: 'B · Frozen CLIP', input: 'CLIP features', in_demo: true, unseen_acc_05: 75.1, unseen_acc_t95: 77.3, mean_ap: 88.4 },
    { id: 'C', name: 'C: CLIP ViT-L/14 + LoRA', short_name: 'C · CLIP + LoRA', input: 'pixels', in_demo: true, unseen_acc_05: 66.6, unseen_acc_t95: 81.2, mean_ap: 92.0 },
    { id: 'D', name: 'D v2: CausalCLIP as in the paper (faithful)', short_name: 'D · CausalCLIP', input: 'CLIP features', in_demo: false, unseen_acc_05: 74.7, unseen_acc_t95: 76.8, mean_ap: 86.9 },
  ],
  threshold: {
    model: 'C',
    real_holdout_images: 2000,
    percentile: 95,
    t_95_logit: -7.59,
    real_median_logit: -8.96,
    unseen_acc_at_05: 66.6,
    unseen_acc_at_t95: 81.2,
    fpr_on_real_test_mean_unseen7: 4.6,
    tpr_at_5fpr_unseen: 68.2,
  },
  heatmap: {
    method: 'occlusion',
    grid: 16,
    patch_px: 28,
    positions: 225,
    seconds_per_image: 2.4,
    passes_deletion_test: ['A', 'C'],
    gradcam_passes: false,
    rollout_passes: false,
    rollout_rank_corr_b_vs_c: 1.0,
    flips_at_30pct: { A: 14.5, B: 14.2, C: 9.8 },
  },
  limits: {
    hard_generators: [
      { id: 'adm', acc_t95: 54.2 },
      { id: 'vqdm', acc_t95: 62.4 },
    ],
    real_photos_source: 'ImageNet',
    seeds: 1,
    noise_points: 2.0,
    robustness_tested: true,
    size_test: {
      model: 'C',
      real_to_train_size: { px: 512, fpr_own: 4.3, fpr_resized: 44.2 },
      real_to_smallest: { px: 128, fpr_own: 4.7, fpr_resized: 20.8 },
      fakes: { px: 375, tpr_own: 67.0, tpr_resized: 31.4 },
    },
    edited_photos: {
      model: 'C',
      photos_source: 'COCO',
      photos: 200,
      false_alarms: 23,
      tagged_false_alarms: 23,
      edited_false_alarms: 15,
      tagged_other: 37,
      edited_other: 1,
    },
  },
}
