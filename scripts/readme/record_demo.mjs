// Records the demo video of the README from the real app, then makes demo.mp4 and demo.gif.
//
//   1. Start the app (run_app.bat in the project root) and wait until http://127.0.0.1:8000 answers.
//   2. cd scripts/readme && npm install && npx playwright install ffmpeg     (once)
//   3. node record_demo.mjs
//
// Needs Google Chrome and ffmpeg on the PATH. The raw recording goes to scripts/readme/out/
// (not in git), the two finished files to assets/readme/.
//
// The script only does what a visitor would do: it moves a pointer, clicks and scrolls.
// Headless Chrome draws no mouse pointer, so the page gets a drawn one that follows the mouse.
import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ASSETS = path.resolve(HERE, '../../assets/readme')
const RAW = path.join(HERE, 'out')
const BASE = process.env.APP_URL || 'http://127.0.0.1:8000'
const W = 1920, H = 1080
const FAKE = 'midjourney_fake_1' // the Midjourney sample that is opened first

// ---------------------------------------------------------------- pick the real photo

// The first real photo of the library that Model C calls real and that is not in the "Not sure" band.
async function pickRealPhoto() {
  const gallery = await (await fetch(`${BASE}/api/gallery`)).json()
  const items = gallery.items || gallery
  for (const item of items.filter((i) => i.label === 'real').slice(0, 16)) {
    const res = await fetch(`${BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ gallery_id: item.id, models: ['C'] }),
    })
    const r = (await res.json()).results[0]
    if (r.verdict_at_t95 === 'real' && r.t_95 - r.logit > 1) return item.id
  }
  throw new Error('no real photo with a clear "real" verdict')
}

// ---------------------------------------------------------------- the drawn pointer

// Runs inside the page before anything else: an arrow that follows the mouse, and a ring on click.
function drawPointer() {
  const make = () => {
    if (document.getElementById('demo-pointer')) return
    const el = document.createElement('div')
    el.id = 'demo-pointer'
    el.innerHTML =
      '<svg width="34" height="34" viewBox="0 0 24 24"><path d="M5 2.5v17l4.6-4.3 2.9 6.6 2.6-1.1-2.9-6.5H19z" fill="#0B132B" stroke="#E6ECF3" stroke-width="1.4" stroke-linejoin="round"/></svg>'
    el.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none;transform:translate(-100px,-100px)'
    document.documentElement.appendChild(el)
    addEventListener('mousemove', (e) => { el.style.transform = `translate(${e.clientX - 7}px,${e.clientY - 4}px)` }, true)
    addEventListener('mousedown', (e) => {
      const ring = document.createElement('div')
      ring.style.cssText = `position:fixed;left:${e.clientX - 16}px;top:${e.clientY - 16}px;width:32px;height:32px;border-radius:50%;border:2px solid #E6ECF3;z-index:2147483646;pointer-events:none`
      document.documentElement.appendChild(ring)
      ring.animate([{ transform: 'scale(.4)', opacity: 0.9 }, { transform: 'scale(1.5)', opacity: 0 }], { duration: 450, easing: 'ease-out' }).onfinish = () => ring.remove()
    }, true)
  }
  if (document.documentElement) make()
  document.addEventListener('DOMContentLoaded', make)
}

// ---------------------------------------------------------------- slow, even movements

const wait = (ms) => new Promise((r) => setTimeout(r, ms))
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2)
let mouse = { x: W * 0.44, y: H * 0.95 }

// Moves the pointer to a point along a slightly bent path. Longer ways take longer.
// The position follows the clock, so a slow machine does not make the move longer.
async function moveTo(page, x, y) {
  const from = { ...mouse }
  const dist = Math.hypot(x - from.x, y - from.y)
  const ms = Math.min(1000, Math.max(450, 380 + dist * 0.5))
  const bend = Math.min(50, dist * 0.1)
  const start = Date.now()
  for (;;) {
    const t = ease(Math.min(1, (Date.now() - start) / ms))
    const arc = Math.sin(Math.PI * t) * bend
    await page.mouse.move(from.x + (x - from.x) * t, from.y + (y - from.y) * t - arc)
    if (t >= 1) break
    await wait(8)
  }
  mouse = { x, y }
}
async function centre(page, selector) {
  const box = await page.locator(selector).first().boundingBox()
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 }
}
async function click(page, selector) {
  const c = await centre(page, selector)
  await moveTo(page, c.x, c.y)
  await wait(220)
  await page.mouse.down()
  await wait(80)
  await page.mouse.up()
}
// Scrolls the page by dy pixels in small steps, in ms milliseconds.
async function scrollBy(page, dy, ms) {
  const start = Date.now()
  let done = 0
  for (;;) {
    const t = Math.min(1, (Date.now() - start) / ms)
    const target = dy * ease(t)
    await page.mouse.wheel(0, target - done)
    done = target
    if (t >= 1) break
    await wait(8)
  }
}
// Scrolls until an element sits in the middle of the window.
async function bringIntoView(page, selector) {
  const box = await page.locator(selector).first().boundingBox()
  const dy = box.y + box.height / 2 - H / 2
  if (Math.abs(dy) > 40) await scrollBy(page, dy, 1000)
}

// ---------------------------------------------------------------- the recording

async function record() {
  const real = await pickRealPhoto()
  console.log('real photo:', real)
  fs.rmSync(RAW, { recursive: true, force: true })
  fs.mkdirSync(RAW, { recursive: true })

  const browser = await chromium.launch({ channel: 'chrome' })
  const context = await browser.newContext({
    viewport: { width: W, height: H },
    recordVideo: { dir: RAW, size: { width: W, height: H } },
  })
  await context.addInitScript(drawPointer)
  const page = await context.newPage()
  const started = Date.now()

  // 1. Detect, empty
  await page.goto(`${BASE}/#/`)
  await page.waitForSelector('.btn--big')
  await page.evaluate(() => document.fonts.ready)
  await wait(700)
  const skip = (Date.now() - started) / 1000 // the loading time, cut from the video later
  await page.mouse.move(mouse.x, mouse.y)
  await wait(900)
  await moveTo(page, W * 0.31, H * 0.93) // rests on the button, away from the collage
  await wait(500)

  // 2. Sample library, pick a Midjourney image
  await click(page, '.side a[href="#/library"]')
  await page.waitForSelector(`.lib__thumb[data-id="${FAKE}"]`)
  await wait(600)
  await bringIntoView(page, `.lib__thumb[data-id="${FAKE}"]`)
  await wait(200)
  await click(page, `.lib__thumb[data-id="${FAKE}"]`)

  // 3. the verdict, then the heatmap
  await page.waitForSelector('main input[type=range]', { timeout: 60000 })
  await moveTo(page, W * 0.7, H * 0.34)
  await wait(1500)

  // 4. the opacity slider: down, then up again
  const slider = await page.locator('main input[type=range]').boundingBox()
  const value = await page.locator('main input[type=range]').evaluate((el) => (el.value - el.min) / (el.max - el.min))
  const sy = slider.y + slider.height / 2
  await moveTo(page, slider.x + slider.width * value, sy)
  await wait(200)
  await page.mouse.down()
  await moveTo(page, slider.x + slider.width * 0.18, sy)
  await wait(500)
  await moveTo(page, slider.x + slider.width * 0.8, sy)
  await page.mouse.up()
  await wait(500)

  // 5. Compare: 0.5, then back to t95
  await click(page, 'a.strip__go')
  await page.waitForSelector('.seg__opt')
  await wait(1800)
  await click(page, '.seg__opt >> nth=0')
  await wait(2300)
  await click(page, '.seg__opt >> nth=1')
  await wait(1500)

  // 6. a real photo that is called real
  await click(page, '.side a[href="#/library"]')
  await page.waitForSelector(`.lib__thumb[data-id="${real}"]`)
  await wait(400)
  await bringIntoView(page, `.lib__thumb[data-id="${real}"]`)
  await click(page, `.lib__thumb[data-id="${real}"]`)
  await page.waitForSelector('main input[type=range]', { timeout: 60000 })
  await moveTo(page, W * 0.72, H * 0.4)
  await wait(1900)

  // 7. Results, scrolled slowly
  await click(page, '.side a[href="#/results"]')
  await wait(1100)
  await moveTo(page, W * 0.62, H * 0.6)
  // one short scroll, then a rest: every scrolled frame is a full picture in the gif
  await wait(600)
  await scrollBy(page, 860, 900)
  await wait(1900)

  const total = (Date.now() - started) / 1000
  await context.close()
  const webm = path.join(RAW, 'demo.webm')
  fs.renameSync(await page.video().path(), webm)
  await browser.close()
  return { webm, skip, length: total - skip }
}

// ---------------------------------------------------------------- mp4 and gif

function convert({ webm, skip, length }) {
  const mp4 = path.join(ASSETS, 'demo.mp4')
  const gif = path.join(ASSETS, 'demo.gif')
  const cut = ['-ss', skip.toFixed(2), '-i', webm]
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...cut, '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4])
  // gif: 1100 px wide, 12 frames a second, its own palette, no dithering (dithering triples the size)
  const filter = 'fps=12,scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle'
  // made from the mp4, not from the raw recording: the mp4 has less flicker, and the gif gets half as large
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', mp4, '-filter_complex', filter, gif])
  const mb = (f) => `${(fs.statSync(f).size / 1048576).toFixed(2)} MB`
  console.log(`length ${length.toFixed(1)} s | demo.mp4 ${mb(mp4)} | demo.gif ${mb(gif)}`)
}

convert(await record())
