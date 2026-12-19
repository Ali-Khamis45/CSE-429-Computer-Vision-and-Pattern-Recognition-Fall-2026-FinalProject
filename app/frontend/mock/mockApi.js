// Vite dev-server plugin that answers /api/* with fake responses that follow the API contract.
// Turned on by VITE_USE_MOCK=true (see vite.config.js). Never part of the build.
//
// MOCK_SCENARIO: ok (default) | cpu (no GPU) | down (every call fails like a stopped backend)
//                | slow (every call takes 1.5 s longer)
import fs from 'node:fs'
import path from 'node:path'
import { readTable } from './csv.js'
import { imageInfo } from './imageInfo.js'
import { encodePng } from './png.js'
import {
  ABOUT, GALLERY, cropBox, fakeGrid, fakeLogit, gallerySvg, galleryJson, hash32, kindForUpload, kindOf,
} from './data.js'

const MAX_BYTES = 20 * 1024 * 1024
const MODELS = ['A', 'B', 'C']
const HEATMAP_MS = Math.round(ABOUT.heatmap.seconds_per_image * 1000)
const TABLES = {
  T1: 'T1_format_shortcut.csv',
  T2: 'T2_main.csv',
  T5: 'T5_threshold.csv',
  T6: 'T6_faithfulness.csv',
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const sigmoid = (x) => 1 / (1 + Math.exp(-x))

function send(res, status, body, type = 'application/json') {
  const data = type === 'application/json' ? JSON.stringify(body) : body
  res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store' })
  res.end(data)
}
const fail = (res, status, detail) => send(res, status, { detail })

function readBody(req) {
  return new Promise((resolve, reject) => {
    const parts = []
    req.on('data', (c) => parts.push(c))
    req.on('end', () => resolve(Buffer.concat(parts)))
    req.on('error', reject)
  })
}

async function readForm(req, body) {
  const request = new Request('http://mock/', { method: 'POST', headers: { 'content-type': req.headers['content-type'] }, body })
  return request.formData()
}

export function mockApi({ repoRoot, scenario = 'ok' }) {
  const tablesDir = path.join(repoRoot, 'results', 'tables')
  const figuresDir = path.join(repoRoot, 'results', 'figures_report')
  const images = new Map() // image_id -> {width, height, seed, kind}

  // t_95 and t_99 of every model, read from table T5 (thresholds part).
  function thresholds() {
    const t5 = readTable(path.join(tablesDir, TABLES.T5))
    const col = (name) => t5.columns.indexOf(name)
    const out = {}
    for (const row of t5.rows) {
      if (!String(row[0]).startsWith('Thresholds')) continue
      const id = String(row[col('Model')]).split(':')[0]
      if (MODELS.includes(id)) out[id] = { t_95: row[col('t_95 (logit)')], t_99: row[col('t_99 (logit)')] }
    }
    return out
  }

  function parseModels(value) {
    const list = String(value || 'C').split(',').map((m) => m.trim().toUpperCase()).filter(Boolean)
    return list.length && list.every((m) => MODELS.includes(m)) ? [...new Set(list)] : null
  }

  function predict(entry, models) {
    const th = thresholds()
    const results = models.map((model) => {
      const logit = Math.round(fakeLogit(model, entry.kind, entry.seed) * 1000) / 1000
      const { t_95, t_99 } = th[model]
      return {
        model,
        logit,
        prob: sigmoid(logit),
        t_95,
        t_99,
        verdict_at_05: logit > 0 ? 'fake' : 'real',
        verdict_at_t95: logit > t_95 ? 'fake' : 'real',
      }
    })
    const image_id = `img_${entry.seed.toString(16)}`
    images.set(image_id, entry)
    return {
      image_id,
      width: entry.width,
      height: entry.height,
      time_ms: Math.round(models.length * (35 + Math.random() * 40)),
      results,
    }
  }

  const routes = [
    ['GET', /^\/health$/, async (req, res) => {
      send(res, 200, scenario === 'cpu'
        ? { status: 'ok', device: 'cpu', models_loaded: MODELS, gpu_memory_mb: 0 }
        : { status: 'ok', device: 'cuda (mock: RTX 3060 Laptop GPU)', models_loaded: MODELS, gpu_memory_mb: 3120 })
    }],

    ['POST', /^\/predict$/, async (req, res) => {
      if (Number(req.headers['content-length'] || 0) > MAX_BYTES + 64 * 1024) {
        req.resume()
        return fail(res, 413, 'Image is larger than 20 MB')
      }
      const body = await readBody(req)
      const type = String(req.headers['content-type'] || '')

      if (type.startsWith('application/json')) {
        let json
        try { json = JSON.parse(body.toString('utf8')) } catch { return fail(res, 400, 'Invalid JSON') }
        const models = parseModels(json.models)
        if (!models) return fail(res, 400, 'models must be a comma-separated subset of A,B,C')
        const item = GALLERY.find((g) => g.id === json.gallery_id)
        if (!item) return fail(res, 404, `Unknown gallery_id: ${json.gallery_id}`)
        await sleep(models.length * 60)
        return send(res, 200, predict({ width: item.w, height: item.h, seed: hash32(item.id), kind: kindOf(item) }, models))
      }

      if (type.startsWith('multipart/form-data')) {
        let form
        try { form = await readForm(req, body) } catch { return fail(res, 400, 'Could not read the upload') }
        const file = form.get('file')
        const models = parseModels(form.get('models'))
        if (!models) return fail(res, 400, 'models must be a comma-separated subset of A,B,C')
        if (!file || typeof file === 'string') return fail(res, 400, 'No file in the upload')
        if (file.size > MAX_BYTES) return fail(res, 413, 'Image is larger than 20 MB')
        const bytes = Buffer.from(await file.arrayBuffer())
        const info = imageInfo(bytes)
        if (/\.(heic|heif)$/i.test(file.name) || info?.type === 'heic') return fail(res, 415, 'HEIC not supported, export as JPEG')
        if (!info || !info.width || !info.height) return fail(res, 415, 'Unsupported image format (use JPEG, PNG, WebP or BMP)')
        const seed = hash32(bytes)
        await sleep(models.length * 60)
        return send(res, 200, predict({ width: info.width, height: info.height, seed, kind: kindForUpload(seed) }, models))
      }

      return fail(res, 415, 'Send multipart/form-data with a file, or JSON with gallery_id')
    }],

    ['POST', /^\/heatmap$/, async (req, res) => {
      let json
      try { json = JSON.parse((await readBody(req)).toString('utf8')) } catch { return fail(res, 400, 'Invalid JSON') }
      const model = String(json.model || 'C').toUpperCase()
      if (!MODELS.includes(model)) return fail(res, 400, 'model must be A, B or C')
      const entry = images.get(json.image_id)
      if (!entry) return fail(res, 404, `Unknown image_id: ${json.image_id}`)
      const started = Date.now()
      await sleep(HEATMAP_MS + Math.random() * 300)
      const grid = fakeGrid(entry.seed ^ hash32(model))
      const max = Math.max(...grid.flat(), 1e-6)
      const rgba = Buffer.alloc(16 * 16 * 4)
      grid.flat().forEach((v, i) => {
        const t = Math.max(0, v) / max
        rgba.set([255, Math.round(138 + 100 * t), Math.round(61 + 120 * t * t), Math.round(220 * t)], i * 4)
      })
      send(res, 200, {
        image_id: json.image_id,
        model,
        grid,
        overlay_png_base64: encodePng(16, 16, rgba).toString('base64'),
        crop_box: cropBox(model, entry.width, entry.height),
        time_ms: Date.now() - started,
      })
    }],

    ['GET', /^\/gallery$/, async (req, res) => send(res, 200, galleryJson())],

    ['GET', /^\/gallery\/([\w-]+)\/(image|thumb)$/, async (req, res, [, id, kind]) => {
      const item = GALLERY.find((g) => g.id === id)
      if (!item) return fail(res, 404, `Unknown gallery id: ${id}`)
      send(res, 200, gallerySvg(item, kind === 'thumb'), 'image/svg+xml')
    }],

    ['GET', /^\/results$/, async (req, res) => {
      const tables = Object.fromEntries(
        Object.entries(TABLES).map(([key, file]) => [key, readTable(path.join(tablesDir, file))]),
      )
      const figures = fs.readdirSync(figuresDir)
        .filter((f) => f.endsWith('.png'))
        .sort()
        .map((name) => ({ name, url: `/api/results/figures/${name}`, caption: figureCaption(name) }))
      send(res, 200, { tables, figures })
    }],

    ['GET', /^\/results\/figures\/([\w.-]+\.png)$/, async (req, res, [, name]) => {
      const file = path.join(figuresDir, name)
      if (!fs.existsSync(file)) return fail(res, 404, `Unknown figure: ${name}`)
      send(res, 200, fs.readFileSync(file), 'image/png')
    }],

    ['GET', /^\/about$/, async (req, res) => {
      const th = thresholds()
      send(res, 200, { ...ABOUT, threshold: { ...ABOUT.threshold, t_95_logit: th.C.t_95 } })
    }],
  ]

  async function handle(req, res, next) {
    const url = new URL(req.url, 'http://mock')
    if (!url.pathname.startsWith('/api/')) return next()
    const sub = url.pathname.slice(4)

    if (scenario === 'down') {
      req.resume()
      return fail(res, 502, 'Backend unreachable (mock scenario "down")')
    }
    if (scenario === 'slow') await sleep(1500)

    for (const [method, pattern, fn] of routes) {
      const match = sub.match(pattern)
      if (!match) continue
      if (req.method !== method) return fail(res, 405, 'Method not allowed')
      try {
        return await fn(req, res, match)
      } catch (err) {
        console.error('[mock api]', err)
        return fail(res, 500, 'Mock server error')
      }
    }
    fail(res, 404, 'Not found')
  }

  return {
    name: 'mock-api',
    configureServer(server) {
      server.middlewares.use(handle)
      server.config.logger.info('  \u279c  API:     mock (VITE_USE_MOCK=true, scenario ' + scenario + ')')
    },
  }
}

// "modelC_clip_lora_heatmap_deletion.png" -> "Model C, CLIP + LoRA: heatmap deletion"
function figureCaption(name) {
  const MODEL = {
    modelA_resnet50: 'Model A, ResNet-50',
    modelB_linear_probe: 'Model B, linear probe',
    modelC_clip_lora: 'Model C, CLIP + LoRA',
    modelDv1_simplified_mask: 'Model D v1, simplified mask',
    modelDv2_causalclip: 'Model D v2, CausalCLIP',
  }
  const stem = name.replace(/\.png$/, '')
  const key = Object.keys(MODEL).find((k) => stem.startsWith(k + '_'))
  if (!key) return stem.replace(/_/g, ' ')
  return `${MODEL[key]}: ${stem.slice(key.length + 1).replace(/_/g, ' ')}`
}
