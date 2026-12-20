// Sample library: every image of GET /api/gallery, grouped by what it really is.
// Real photos first, then the test generators (two images each), then the larger sets.
// Picking an image opens it on Detect or on Compare (the switch at the top).
// Nothing here is warm: that colour is kept for a verdict.
import { memo, useCallback, useMemo, useState } from 'react'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Headline } from '../components/Headline.jsx'
import { Segmented } from '../components/Segmented.jsx'
import { fmtInt, generatorName, numberWord, scrollToId } from '../lib/format.js'
import { navigate } from '../router.js'
import { useAbout } from '../state/about.js'
import { useGallery } from '../state/gallery.js'
import { useOnReconnect } from '../state/health.jsx'
import { fromGallery, useSelection } from '../state/selection.jsx'
import './Library.css'

const TARGETS = [
  { id: 'detect', label: 'Detect' },
  { id: 'compare', label: 'Compare' },
]
let lastTarget = 'detect' // remembered while the app is open

// A generator with more images than this gets its own section; the others share one sheet.
const SHEET_MAX = 6

function group(items) {
  const real = items.filter((i) => i.label === 'real')
  const byGen = new Map()
  for (const item of items) {
    if (item.label === 'real') continue
    if (!byGen.has(item.generator)) byGen.set(item.generator, [])
    byGen.get(item.generator).push(item)
  }
  const all = [...byGen].map(([gen, list]) => ({ gen, list }))
  return {
    real,
    made: items.length - real.length,
    generators: all.length,
    sheet: all.filter((g) => g.list.length <= SHEET_MAX),
    sets: all.filter((g) => g.list.length > SHEET_MAX),
  }
}

export function Library() {
  const { items, error, retry } = useGallery()
  const about = useAbout()
  const { selection, setSelection } = useSelection()
  const [target, setTarget] = useState(lastTarget)
  const [under, setUnder] = useState(null) // the image under the pointer, named in the margin

  const g = useMemo(() => (items ? group(items) : null), [items])
  const openId = selection?.kind === 'gallery' ? selection.item.id : null

  const open = useCallback(
    (item) => {
      setSelection(fromGallery(item))
      navigate(lastTarget)
    },
    [setSelection],
  )
  const chooseTarget = (id) => {
    lastTarget = id
    setTarget(id)
  }

  const train = about?.task?.train_generator
  const sizes = Object.fromEntries((about?.data?.generators ?? []).map((x) => [x.id, x.resolution_px]))
  const realNote = about?.data?.real_source && about?.data?.source ? `${about.data.real_source} from ${about.data.source}.` : null
  const sheetCount = g?.sheet.length ? g.sheet[0].list.length : 0
  const sheetEven = g?.sheet.every((x) => x.list.length === sheetCount)

  return (
    <div className="doc lib">
      <header className="doc__top">
        <div>
          <Headline lead="Known" accent="answers." size="l" />
          {g && (
            <p className="doc__lead">
              {fmtInt(items.length)} images whose answer we know: <b>{fmtInt(g.real.length)} real photos</b> and{' '}
              <b>
                {fmtInt(g.made)} made by {numberWord(g.generators)} generators
              </b>
              . Pick one and see what the models say.
            </p>
          )}
        </div>
        <div className="lib__target">
          <span className="label">Open the image in</span>
          <Segmented label="Open the image in" options={TARGETS} value={target} onChange={chooseTarget} />
        </div>
      </header>

      {error && <ErrorBanner error={error.kind ? error : { message: 'The sample library did not load.' }} onRetry={retry} />}
      {!items && !error && <p className="doc__msg">Loading the samples…</p>}
      {items?.length === 0 && <p className="doc__msg">The backend has no sample images.</p>}

      {g && items.length > 0 && (
        <div className="lib__body">
          <aside className="lib__side">
            <ul className="toc">
              {g.real.length > 0 && <Entry id="lib-real" name="Real photos" n={g.real.length} />}
              {g.sheet.length > 0 && <Entry id="lib-sheet" name="Test generators" n={g.sheet.reduce((s, x) => s + x.list.length, 0)} />}
              {g.sets.map((s) => (
                <Entry key={s.gen} id={`lib-${s.gen}`} name={generatorName(s.gen)} n={s.list.length} />
              ))}
            </ul>
            <p className="lib__under" aria-hidden="true">
              {under ? (
                <>
                  <span className="mono">{under.id}</span>
                  {under.label === 'real' ? 'Real photo' : `Made by ${generatorName(under.generator)}`}
                </>
              ) : (
                'Point at an image to read its name.'
              )}
            </p>
          </aside>

          <Sheets
            g={g}
            openId={openId}
            onOpen={open}
            onUnder={setUnder}
            train={train}
            sizes={sizes}
            realNote={realNote}
            sheetEven={sheetEven}
            sheetCount={sheetCount}
          />
        </div>
      )}
    </div>
  )
}

function Entry({ id, name, n }) {
  return (
    <li>
      <button type="button" onClick={() => scrollToId(id)}>
        <span className="toc__name">{name}</span>
        <span />
        <span className="toc__n">{n}</span>
      </button>
    </li>
  )
}

/* ------------------------------------------------------------------ the sheets of images */

// (memo: naming the image under the pointer must not draw all the thumbnails again)
const Sheets = memo(function Sheets({ g, openId, onOpen, onUnder, train, sizes, realNote, sheetEven, sheetCount }) {
  // one listener for all thumbnails: which image is the pointer (or the keyboard focus) on?
  const all = useMemo(() => [...g.real, ...g.sheet.flatMap((x) => x.list), ...g.sets.flatMap((x) => x.list)], [g])
  const point = (e) => {
    const id = e.target.closest?.('[data-id]')?.dataset.id
    if (id) onUnder(all.find((i) => i.id === id) ?? null)
  }
  const thumbs = (list) => (
    <ul className="lib__grid">
      {list.map((item) => (
        <Thumb key={item.id} item={item} open={openId === item.id} onOpen={onOpen} />
      ))}
    </ul>
  )

  return (
    <div className="lib__sheets" onPointerOver={point} onFocus={point} onPointerLeave={() => onUnder(null)}>
      {g.real.length > 0 && (
        <section id="lib-real" className="lib__sec">
          <Title name="Real photos" n={g.real.length} note={realNote} />
          {thumbs(g.real)}
        </section>
      )}

      {g.sheet.length > 0 && (
        <section id="lib-sheet" className="lib__sec">
          <Title
            name="The test generators"
            n={g.sheet.reduce((s, x) => s + x.list.length, 0)}
            note={
              <>
                {sheetEven
                  ? `${capital(numberWord(sheetCount))} images from each of ${numberWord(g.sheet.length)} generators.`
                  : `Images from ${numberWord(g.sheet.length)} generators.`}
                {train && g.sheet.some((x) => x.gen === train) && ` The models were trained on ${generatorName(train)} only.`}
              </>
            }
          />
          <ul className="lib__gens">
            {g.sheet.map((x) => (
              <li key={x.gen}>
                <p className="lib__gen">
                  <b>{generatorName(x.gen)}</b>
                  {sizes[x.gen] ? <span className="mono">{sizes[x.gen]} px</span> : null}
                  {x.gen === train && <span className="lib__train">training</span>}
                </p>
                {thumbs(x.list)}
              </li>
            ))}
          </ul>
        </section>
      )}

      {g.sets.map((s) => (
        <section key={s.gen} id={`lib-${s.gen}`} className="lib__sec">
          <Title
            name={generatorName(s.gen)}
            n={s.list.length}
            note={
              <>
                {s.list.every((i) => i.source === 'extra_test') && 'From our extra test set, outside GenImage. '}
                {train && s.gen !== train && 'No model was trained on images from this generator.'}
              </>
            }
          />
          {thumbs(s.list)}
        </section>
      ))}
    </div>
  )
})

const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1)

function Title({ name, n, note }) {
  return (
    <header className="lib__title">
      <h2>{name}</h2>
      <span className="lib__n mono">{n}</span>
      {note && <p>{note}</p>}
    </header>
  )
}

/** One image on its paper mat. Loads again by itself if it failed while the backend was down. */
function Thumb({ item, open, onOpen }) {
  const [failed, setFailed] = useState(false)
  const [reload, setReload] = useState(0)
  useOnReconnect(() => {
    if (failed) {
      setFailed(false)
      setReload((n) => n + 1)
    }
  })
  const src = item.thumb_url
  const url = reload ? `${src}${src.includes('?') ? '&' : '?'}reload=${reload}` : src
  const what = item.label === 'real' ? 'real photo' : `made by ${generatorName(item.generator)}`
  return (
    <li>
      <button
        type="button"
        className="lib__thumb"
        data-id={item.id}
        aria-label={`Open ${item.id}, ${what}`}
        aria-current={open ? 'true' : undefined}
        onClick={() => onOpen(item)}
      >
        <img key={url} src={url} alt="" loading="lazy" draggable={false} onError={() => setFailed(true)} />
      </button>
    </li>
  )
}
