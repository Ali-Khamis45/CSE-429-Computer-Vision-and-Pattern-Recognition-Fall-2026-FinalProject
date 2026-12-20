// Detect: one image, Model C, one verdict.
//   empty  -> headline, collage of two gallery photos, "Choose an image"
//   result -> verdict headline, Original and Occlusion map side by side, the three numbers
// A score within 1 logit of the threshold reads "Not sure" (lib/verdict.js). A small upload gets
// one line under the verdict that points to the size test on "How it works".
// The occlusion map starts by itself as soon as there is a verdict.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ApiError, MESSAGES } from '../api/client.js'
import { COLLAGE, Collage } from '../components/Collage.jsx'
import { useDropArea } from '../components/DropArea.jsx'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Headline } from '../components/Headline.jsx'
import { HeatmapLegend, HeatmapOverlay, HeatmapProgress } from '../components/Heatmap.jsx'
import { IconArrow, IconUpload } from '../components/icons.jsx'
import { Sticker } from '../components/Sticker.jsx'
import { ACCEPTED_EXTENSIONS, MAX_UPLOAD_MB } from '../config.js'
import { fmtInt, fmtLogit, splitShortName } from '../lib/format.js'
import { SIZE_TEST_ID, SMALL_SIDE_PX, explainDecision, explainTruth, shownVerdict } from '../lib/verdict.js'
import { useAbout, useHeatmapExpectedMs, useShortNames } from '../state/about.js'
import { useHealth, useOnReconnect } from '../state/health.jsx'
import { useHeatmap, usePrediction, useSelection } from '../state/selection.jsx'
import { useGalleryDeepLink, useImageInput } from '../state/useImageInput.js'
import './Detect.css'

const MODEL = 'C'

// "JPG PNG WEBP BMP", from the same list the file check uses.
const FORMATS = [...new Set(ACCEPTED_EXTENSIONS.map((e) => e.slice(1).toUpperCase().replace('JPEG', 'JPG')))]

export function Detect() {
  const { selection } = useSelection()
  const health = useHealth()
  const prediction = usePrediction(MODEL)
  const { takeFile, pick, inputError, clearInputError } = useImageInput()

  // Deep link: #/?img=<gallery id> opens that gallery image.
  useGalleryDeepLink(pick)

  const fresh = prediction.key === selection?.key
  const data = fresh && prediction.status === 'done' ? prediction.data : null
  const result = data?.results.find((r) => r.model === MODEL)
  let error = inputError ?? (fresh && prediction.status === 'error' ? prediction.error : null)
  if (data && !result) error = new ApiError('bad_response')
  const offline = health.phase === 'down' && !error

  // ---------- occlusion map: starts by itself after a prediction ----------
  const heatmap = useHeatmap(result ? data.image_id : null, MODEL)
  useEffect(() => {
    if (result && heatmap.status === 'idle') heatmap.run()
  }, [result, heatmap.status, heatmap.key]) // eslint-disable-line react-hooks/exhaustive-deps
  const hmError = heatmap.status === 'error' ? heatmap.error : null

  // When the backend answers again, redo what failed because it was unreachable.
  useOnReconnect(() => {
    if (prediction.status === 'error' && prediction.error?.kind === 'offline') prediction.retry()
    else if (hmError?.kind === 'offline') heatmap.run()
  })

  // ---------- taking a file: button, drop anywhere on the page, paste (in useImageInput) ----------
  const drop = useDropArea(takeFile)
  const browse = drop.browse

  const banner = (
    <>
      {offline && <ErrorBanner error={new ApiError('offline')} />}
      {error && (
        <ErrorBanner
          error={error}
          onRetry={!inputError && error.kind !== 'bad_request' ? prediction.retry : undefined}
          onDismiss={inputError ? clearInputError : undefined}
        />
      )}
    </>
  )

  return (
    <div className={`detect droparea ${drop.dragging ? 'is-dragging' : ''}`} {...drop.dropProps}>
      {selection ? (
        <Result
          selection={selection}
          data={data}
          result={result}
          failed={Boolean(error) && !inputError}
          banner={banner}
          heatmap={heatmap}
          hmError={hmError}
          onRetryMap={hmError?.kind === 'not_found' ? prediction.retry : heatmap.run}
          browse={browse}
        />
      ) : (
        <Empty banner={banner} browse={browse} pick={pick} />
      )}

      {drop.hint}
      {drop.input}
    </div>
  )
}

/* ------------------------------------------------------------------ empty */

function Empty({ banner, browse, pick }) {
  const [collage, setCollage] = useState(null)
  return (
    <>
      <header className="detect__head">
        <Headline lead="Real or" accent="imagined?" size="xl" />
        <p className="detect__sub">Check whether a photo was made with AI.</p>
      </header>

      <div className="detect__collage">
        <Collage onPick={pick} onReady={setCollage} />
      </div>

      {banner}

      <footer className="start">
        <button type="button" className="btn btn--big" onClick={browse}>
          <IconUpload />
          Choose an image
        </button>
        <div className="start__how">
          <p>
            Drop a file here or paste with <kbd>Ctrl</kbd> + <kbd>V</kbd>
          </p>
          <p className="start__formats">
            {FORMATS.map((f) => (
              <span key={f}>{f}</span>
            ))}
            <span className="start__slash" aria-hidden="true">/</span>
            <span>{MAX_UPLOAD_MB} MB max</span>
          </p>
        </div>
        {collage?.shown && (
          <p className="start__note">
            <b aria-hidden="true">*</b>
            One of these {collage.asPlanned ? COLLAGE.subject : 'photos'} is not real. Click a photo to check it.
          </p>
        )}
      </footer>
    </>
  )
}

/* ------------------------------------------------------------------ result */

function Result({ selection, data, result, failed, banner, heatmap, hmError, onRetryMap, browse }) {
  const names = useShortNames()
  const verdict = result ? shownVerdict(result) : null // 'fake' | 'real' | 'unsure'
  const why = result ? explainDecision(result) : null
  const truth = result ? explainTruth(selection, verdict) : null // null for uploads
  // The size test is about the size of the file itself, so the note is for uploads only.
  const small = Boolean(result) && selection.kind === 'file' && Math.min(data.width, data.height) < SMALL_SIDE_PX

  return (
    <>
      <header className="detect__head detect__head--result">
        <div className="detect__verdict">
          {!result ? (
            failed ? (
              <Headline lead="No" accent="verdict." tone="quiet" />
            ) : (
              <Headline lead="Checking the" accent="image…" tone="quiet" />
            )
          ) : verdict === 'unsure' ? (
            // no colour and no marker stroke: the model did not decide
            <Headline key={data.image_id} lead="Not" accent="sure." tone="quiet" muted />
          ) : (
            <Headline
              key={data.image_id}
              lead="Likely"
              accent={verdict === 'fake' ? 'AI-generated.' : 'real.'}
              tone={verdict === 'fake' ? 'warm' : 'teal'}
              underline
            />
          )}
          {small && (
            <p className="detect__small">
              Small image: our <a href={`#/about?at=${SIZE_TEST_ID}`}>size test</a> found the models react to image
              size, so treat this result with care.
            </p>
          )}
        </div>
        <button type="button" className="btn btn--line detect__new" onClick={browse}>
          <IconUpload />
          New image
        </button>
      </header>

      {banner}

      <Stage
        selection={selection}
        data={data}
        result={result}
        heatmap={heatmap}
        hmError={hmError}
        onRetryMap={onRetryMap}
      />

      <footer className="strip" aria-live="polite">
        <dl className="strip__stats">
          <div>
            <dt className="label">Model</dt>
            <dd>{splitShortName(names[MODEL], MODEL).name}</dd>
          </div>
          <div>
            <dt className="label">Raw logit</dt>
            <dd>{result ? fmtLogit(result.logit) : '…'}</dd>
          </div>
          <div>
            <dt className="label">
              Threshold{' '}
              <span className="strip__t95">
                t<sub>95</sub>
              </span>
            </dt>
            <dd>{result ? fmtLogit(result.t_95) : '…'}</dd>
          </div>
        </dl>
        <a className="btn strip__go" href="#/compare">
          Compare models
          <IconArrow />
        </a>
        <p className="strip__why">
          {why ? (
            <>
              <span className="strip__main">
                {why.where} {why.at05}
              </span>{' '}
              {truth && <span className={truth.right === false ? 'strip__wrong' : ''}>{truth.text}</span>}
            </>
          ) : failed ? (
            'The numbers appear once the model has answered.'
          ) : (
            'Model C is reading the image.'
          )}
        </p>
      </footer>
    </>
  )
}

/* Size of the image inside each frame, in screen pixels, so both frames fit the space that is left.
   The notes go either in the margin on the right (side) or in a row under the frames (below):
   whichever leaves the larger picture. */
function layout(box, natural, rem) {
  const pad = 0.4 * rem // frame padding, each side
  const gap = 1.6 * rem
  const top = 0.9 * rem // the tag hangs over the top edge
  const fit = (maxW, maxH) => {
    const scale = Math.max(0, Math.min(maxW / natural.w, maxH / natural.h, 5))
    return { w: Math.max(1, Math.floor(natural.w * scale)), h: Math.max(1, Math.floor(natural.h * scale)) }
  }
  const height = box.h - top - 2 * pad
  const side = fit((box.w - 15 * rem - 2 * gap) / 2 - 2 * pad, height)
  const below = fit((box.w - gap) / 2 - 2 * pad, height - 7.2 * rem)
  return side.w >= below.w ? { ...side, side: true } : { ...below, side: false }
}

function Stage({ selection, data, result, heatmap, hmError, onRetryMap }) {
  const ref = useRef(null)
  const [box, setBox] = useState(null)
  const [natural, setNatural] = useState(null)
  const [broken, setBroken] = useState(false)
  const [reload, setReload] = useState(0)
  const [opacity, setOpacity] = useState(0.85)
  const { recheck } = useHealth()
  const about = useAbout()
  const expectedMs = useHeatmapExpectedMs(MODEL)

  // A gallery image comes from the backend, so if it does not load the backend is the likely
  // cause (an upload is shown from memory and never needs it).
  const fromBackend = selection.kind === 'gallery'
  useOnReconnect(() => {
    if (broken && fromBackend) {
      setBroken(false)
      setNatural(null)
      setReload((n) => n + 1)
    }
  })

  useLayoutEffect(() => {
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setBox({ w: width, h: height })
    })
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    setNatural(null)
    setBroken(false)
  }, [selection.url])

  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16
  const lay = natural && box ? layout(box, natural, rem) : null
  const src = reload ? `${selection.url}${selection.url.includes('?') ? '&' : '?'}reload=${reload}` : selection.url
  const alt = fromBackend ? `Gallery image ${selection.item.id}` : `Uploaded image ${selection.name}`

  const positions = Number(about?.heatmap?.positions) || 225
  const passed = Array.isArray(about?.heatmap?.passes_deletion_test) && about.heatmap.passes_deletion_test.includes(MODEL)
  const mapDone = heatmap.status === 'done' && data

  return (
    <div className="plates" ref={ref}>
      <div
        className={`plates__inner ${lay?.side ? 'plates__inner--side' : 'plates__inner--below'}`}
        style={lay ? { '--iw': `${lay.w}px`, '--ih': `${lay.h}px` } : { visibility: 'hidden' }}
      >
        <figure className="frame">
          <figcaption className="tag">
            <span>01</span>Original
          </figcaption>
          <div className="frame__img">
            {broken ? (
              <p className="frame__broken" role="status">
                {fromBackend ? MESSAGES.offline : "This browser can't display the image. The models can still read it."}
              </p>
            ) : (
              <img
                key={src}
                src={src}
                alt={alt}
                draggable={false}
                onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
                onError={() => {
                  setBroken(true)
                  setNatural({ w: 4, h: 3 })
                  if (fromBackend) recheck()
                }}
              />
            )}
          </div>
        </figure>

        {result && !broken && (
          <figure className="frame frame--map">
            <figcaption className="tag">
              <span>02</span>Occlusion map
            </figcaption>
            <div className="frame__img">
              <img src={src} alt="" draggable={false} />
              {mapDone && lay && (
                <HeatmapOverlay
                  frame={lay}
                  imageWidth={data.width}
                  imageHeight={data.height}
                  heatmap={heatmap.data}
                  opacity={opacity}
                />
              )}
              {heatmap.status === 'loading' && (
                <HeatmapProgress startedAt={heatmap.startedAt} expectedMs={expectedMs} positions={positions} />
              )}
            </div>
            <Sticker className="frame__sticker" />
          </figure>
        )}

        {result && !broken && (
          <aside className="notes">
            {hmError && (
              <ErrorBanner
                error={hmError}
                onRetry={onRetryMap}
                retryLabel={hmError.kind === 'not_found' ? 'Check again' : 'Try again'}
              />
            )}
            {mapDone && <HeatmapLegend data={heatmap.data} opacity={opacity} onOpacity={setOpacity} />}
            <p className="notes__foot">
              <b aria-hidden="true">*</b>
              The map comes from occlusion: {positions} patches are covered one at a time and the score is read
              again.{passed && ' It is the method that passed our deletion test.'}
            </p>
            <dl className="notes__facts">
              <dt>Image</dt>
              <dd>
                {data.width} × {data.height} px
              </dd>
              <dt>Prediction</dt>
              <dd>{fmtInt(Math.round(data.time_ms))} ms</dd>
              {mapDone && Number.isFinite(heatmap.data.time_ms) && (
                <>
                  <dt>Map</dt>
                  <dd>{(heatmap.data.time_ms / 1000).toFixed(1)} s</dd>
                </>
              )}
            </dl>
          </aside>
        )}
      </div>
    </div>
  )
}

