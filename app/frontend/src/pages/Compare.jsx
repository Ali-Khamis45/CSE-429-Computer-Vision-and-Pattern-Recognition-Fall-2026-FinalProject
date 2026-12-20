// Compare: the same image, read by Models A, B and C.
// One row per model: letter, name, logit, where the logit sits against the threshold, verdict.
// The switch changes the threshold for all three rows: 0.5 (logit 0) or each model's own t95.
// A logit within 1 logit of the threshold in use reads "Not sure"; the short bar on the axis
// around the threshold tick is that band.
// Every sentence under the rows is built from the numbers of POST /api/predict (lib/verdict.js).
import { useState } from 'react'
import { ApiError, MESSAGES } from '../api/client.js'
import { useDropArea } from '../components/DropArea.jsx'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Headline } from '../components/Headline.jsx'
import { IconUpload } from '../components/icons.jsx'
import { Segmented } from '../components/Segmented.jsx'
import { Serif } from '../components/Serif.jsx'
import { Sticker, T95, WithT95 } from '../components/Sticker.jsx'
import { DEMO_MODELS } from '../config.js'
import { explain } from '../lib/explain.js'
import { MODEL_INFO, VERDICT_LABEL, fmtLogit, splitShortName } from '../lib/format.js'
import { UNSURE_BAND, UNSURE_BAND_TEXT, compareMain, compareOther, compareTruth, shownVerdict } from '../lib/verdict.js'
import { useShortNames } from '../state/about.js'
import { useGallery } from '../state/gallery.js'
import { useHealth, useOnReconnect } from '../state/health.jsx'
import { usePrediction, useSelection } from '../state/selection.jsx'
import { useGalleryDeepLink, useImageInput } from '../state/useImageInput.js'
import './Compare.css'

const MODELS = DEMO_MODELS.join(',')

const MODES = [
  { id: '05', label: 'Default 0.5' },
  { id: 't95', label: <>Calibrated <T95 /></> },
]

// Samples offered while no image is chosen: the three models split on some, agree on others.
const STARTERS = ['midjourney_fake_1', 'sdv14_fake_1', 'adm_fake_2', 'biggan_real_1', 'chatgpt_03', 'wukong_real_1']

// Ends of the small logit axis in each row. A logit outside is drawn at the edge as an arrow.
const AXIS_MIN = -16
const AXIS_MAX = 16
const place = (v) => ((Math.min(AXIS_MAX, Math.max(AXIS_MIN, v)) - AXIS_MIN) / (AXIS_MAX - AXIS_MIN)) * 100
// The "Not sure" band, 1 logit on each side of the threshold, as a share of the axis width.
const BAND_WIDTH = ((2 * UNSURE_BAND) / (AXIS_MAX - AXIS_MIN)) * 100

export function Compare() {
  const { selection } = useSelection()
  const health = useHealth()
  const names = useShortNames()
  const prediction = usePrediction(MODELS)
  const { takeFile, pick, inputError, clearInputError } = useImageInput()
  const drop = useDropArea(takeFile)
  const [mode, setMode] = useState('t95')
  useGalleryDeepLink(pick)

  const fresh = prediction.key === selection?.key
  const data = fresh && prediction.status === 'done' ? prediction.data : null
  const loading = fresh && prediction.status === 'loading'
  const error = inputError ?? (fresh && prediction.status === 'error' ? prediction.error : null)
  const offline = health.phase === 'down' && !error

  // When the backend answers again, ask the models again if the backend was the problem.
  useOnReconnect(() => {
    if (prediction.status === 'error' && prediction.error?.kind === 'offline') prediction.retry()
  })

  // One entry per model, in the order A, B, C. The verdict at each threshold is 'fake', 'real' or 'unsure'.
  const models = DEMO_MODELS.map((id) => {
    const r = data?.results.find((x) => x.model === id)
    return { id, name: splitShortName(names[id], id).name, result: r }
  })
  const answered = models.filter((m) => m.result)
  const rowsAt = (which) =>
    answered.map((m) => ({ name: m.name, verdict: shownVerdict(m.result, which) }))
  const other = mode === 't95' ? '05' : 't95'

  return (
    <div className={`compare droparea ${drop.dragging ? 'is-dragging' : ''}`} {...drop.dropProps}>
      <div className="compare__top">
        <div className="compare__lead">
          <Headline
            key={data?.image_id ?? 'none'}
            lead="Three models,"
            accent="one image."
            size="m"
            stack
            underline={Boolean(data)}
          />
          <div className="compare__switch">
            <span className="label" id="threshold-label">
              Decision threshold
            </span>
            <Segmented label="Decision threshold" options={MODES} value={mode} onChange={setMode} />
            {selection && (
              <button type="button" className="btn btn--line compare__new" onClick={drop.browse}>
                <IconUpload />
                New image
              </button>
            )}
          </div>
        </div>
        <Photo key={selection?.url ?? 'none'} selection={selection} browse={drop.browse} pick={pick} />
      </div>

      {offline && <ErrorBanner error={new ApiError('offline')} />}
      {error && (
        <ErrorBanner
          error={error}
          onRetry={!inputError && error.kind !== 'bad_request' ? prediction.retry : undefined}
          onDismiss={inputError ? clearInputError : undefined}
        />
      )}

      <ol className="mrows" aria-busy={loading}>
        {models.map((m) => (
          <Row key={m.id} model={m} mode={mode} answered={Boolean(data)} loading={loading} />
        ))}
      </ol>

      <Closing
        selection={selection}
        data={data}
        loading={loading}
        shown={rowsAt(mode)}
        others={rowsAt(other)}
        mode={mode}
        other={other}
      />

      {drop.hint}
      {drop.input}
    </div>
  )
}

/* ------------------------------------------------------------------ one model */

function Row({ model, mode, answered, loading }) {
  const r = model.result
  const verdict = r ? shownVerdict(r, mode) : null
  const threshold = r ? (mode === 't95' ? r.t_95 : 0) : null
  const outside = r && (r.logit < AXIS_MIN || r.logit > AXIS_MAX)

  return (
    <li className="mrow">
      <span className="mrow__letter" aria-hidden="true">
        {model.id}
      </span>
      <div className="mrow__who">
        <h2>
          <span className="visually-hidden">Model {model.id}: </span>
          {model.name}
        </h2>
        <p>{MODEL_INFO[model.id].short}</p>
      </div>

      {answered && !r ? (
        <p className="mrow__missing">No answer from Model {model.id}. Is it loaded? See the models line in the sidebar.</p>
      ) : (
        <>
          <p className="mrow__logit">
            <span className="label">Logit</span>
            <span>{r ? fmtLogit(r.logit) : loading ? '…' : <i className="mrow__blank" />}</span>
          </p>

          {/* the logit against the threshold: left of the tick is Real, right of it AI-generated */}
          <div className="axis" aria-hidden="true">
            <span className="axis__line" />
            {r && (
              <>
                <span className="axis__tick" style={{ transform: `translateX(${place(threshold)}%)` }}>
                  <u style={{ left: `${-BAND_WIDTH / 2}%`, width: `${BAND_WIDTH}%` }} />
                  <i />
                  <b>{mode === 't95' ? <><T95 /> {fmtLogit(threshold)}</> : '0.5'}</b>
                </span>
                <span
                  className={`axis__dot axis__dot--${verdict} ${outside ? (r.logit < 0 ? 'is-left' : 'is-right') : ''}`}
                  style={{ transform: `translateX(${place(r.logit)}%)` }}
                >
                  <i />
                </span>
              </>
            )}
          </div>

          <p className={`mrow__verdict mrow__verdict--${verdict ?? 'none'}`}>
            {verdict ? <Serif text={VERDICT_LABEL[verdict]} /> : loading ? 'reading…' : <i className="mrow__blank" />}
            {r && (
              <span className="visually-hidden">
                {' '}
                at {mode === 't95' ? `threshold t95, logit ${fmtLogit(threshold)}` : 'threshold 0.5'}
              </span>
            )}
          </p>
        </>
      )}
    </li>
  )
}

/* ------------------------------------------------------------------ the sentences */

function Closing({ selection, data, loading, shown, others, mode, other }) {
  if (!data) {
    return (
      <footer className="closing" aria-live="polite">
        <p className="closing__main">
          {loading ? 'Asking all three models…' : selection ? 'No verdicts yet.' : 'Choose an image and all three models read it.'}
        </p>
        {!selection && (
          <p className="closing__other">
            Drop a file anywhere on this page, paste with <kbd>Ctrl</kbd> + <kbd>V</kbd>, or pick a sample.
          </p>
        )}
      </footer>
    )
  }
  const main = compareMain(shown, mode)
  const contrast = compareOther(others, other, shown)
  const truth = compareTruth(selection, shown, mode)
  // The reasons in lib/explain.js are written for clear verdicts, so they are left out when a
  // model is not sure at either threshold.
  const anyUnsure = [...shown, ...others].some((r) => r.verdict === 'unsure')
  const shownUnsure = shown.some((r) => r.verdict === 'unsure')
  const why = anyUnsure ? { plain: true } : explain(data.results, selection.kind === 'gallery' ? selection.item : null)

  return (
    <footer className="closing" aria-live="polite">
      <p className="closing__main">
        {main.map((piece, i) =>
          piece.mark ? (
            <em key={i} className={piece.mark === 'quiet' ? 'is-quiet' : undefined}>
              <Serif text={piece.text} />
            </em>
          ) : (
            <Serif key={i} text={piece.text} />
          ),
        )}
      </p>
      {contrast && (
        <p className="closing__other">
          <WithT95 text={contrast} />
        </p>
      )}
      {(truth || !why.plain || shownUnsure) && (
        <p className="closing__note">
          {truth && (
            <>
              <b className={`closing__star closing__star--${selection.item.label}`} aria-hidden="true">
                *
              </b>
              <WithT95 text={truth} />{' '}
            </>
          )}
          {shownUnsure && <>“Not sure” means the score is within {UNSURE_BAND_TEXT} of the threshold. </>}
          {!why.plain && shown.length === 3 && <WithT95 text={why.text} />}
        </p>
      )}
    </footer>
  )
}

/* ------------------------------------------------------------------ the photo, top right */

function Photo({ selection, browse, pick }) {
  // (the page gives this component a new key for every image, so this starts empty each time)
  const [ratio, setRatio] = useState(null) // width / height, known once the image has loaded
  const [broken, setBroken] = useState(false)

  if (!selection) return <Starters browse={browse} pick={pick} />

  const fromBackend = selection.kind === 'gallery'
  const label = fromBackend ? selection.item.label : null
  return (
    <aside className="photo">
      <figure className="print" style={ratio ? { '--ar': ratio } : { visibility: 'hidden' }}>
        <span className="tape print__tape" />
        {broken ? (
          <p className="print__broken" role="status">
            {fromBackend ? MESSAGES.offline : "This browser can't display the image. The models can still read it."}
          </p>
        ) : (
          <img
            key={selection.url}
            src={selection.url}
            alt={fromBackend ? `Gallery image ${selection.item.id}` : `Uploaded image ${selection.name}`}
            draggable={false}
            onLoad={(e) => setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
            onError={() => {
              setBroken(true)
              setRatio(4 / 3)
            }}
          />
        )}
        {/* the sticker carries the asterisk of the footnote that says what the sample really is */}
        {(label === 'real' || label === 'fake') && (
          <Sticker tone={label === 'real' ? 'teal' : 'warm'} className="print__sticker" />
        )}
      </figure>
    </aside>
  )
}

/** No image yet: the button, and a few samples to start with. */
function Starters({ browse, pick }) {
  const { items } = useGallery()
  const samples = STARTERS.map((id) => items?.find((i) => i.id === id)).filter(Boolean)
  return (
    <aside className="photo photo--empty">
      <button type="button" className="btn btn--big" onClick={browse}>
        <IconUpload />
        Choose an image
      </button>
      {samples.length > 0 && (
        <div className="starters">
          <p className="label">Or start with a sample</p>
          <ul>
            {samples.map((item, i) => (
              <li key={item.id} style={{ '--tilt': `${[-2.2, 1.4, -0.8, 2.1, -1.6, 0.9][i % 6]}deg` }}>
                <button type="button" onClick={() => pick(item)} aria-label={`Compare the sample ${item.id}`}>
                  <img src={item.thumb_url} alt="" loading="lazy" draggable={false} />
                </button>
              </li>
            ))}
          </ul>
          <a className="starters__all" href="#/library">
            All samples
          </a>
        </div>
      )}
    </aside>
  )
}
