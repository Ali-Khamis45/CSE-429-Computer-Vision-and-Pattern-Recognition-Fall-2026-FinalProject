// "How it works": the project in seven steps. The sentences are written here; every number
// comes from GET /api/about, and the chart in step 5 from table T5 of GET /api/results.
// A sentence or a drawing whose numbers are missing is left out.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Headline } from '../components/Headline.jsx'
import { Serif } from '../components/Serif.jsx'
import { T95 } from '../components/Sticker.jsx'
import { fmtInt, fmtLogit, fmtPct, generatorName, numberWord, scrollToId } from '../lib/format.js'
import { SIZE_TEST_ID, SMALL_SIDE_PX, UNSURE_BAND_TEXT } from '../lib/verdict.js'
import { cachedAbout, loadAbout } from '../state/about.js'
import { useOnReconnect } from '../state/health.jsx'
import { useResults } from '../state/results.js'
import { hashQuery } from '../state/useImageInput.js'
import './About.css'

const has = (...vals) => vals.every((v) => v !== undefined && v !== null && v !== '' && !(typeof v === 'number' && !Number.isFinite(v)))

/** Renders children only if every value in `need` is present. */
function S({ need = [], children }) {
  return has(...need) ? <>{children} </> : null
}

const list = (items) => (items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`)
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1)

/** "A: ResNet-50, fine-tuned" -> ["A", "ResNet-50, fine-tuned"]; "D v2: CausalCLIP ..." -> ["D v2", ...] */
function splitLabel(name, id) {
  const m = /^([^:]{1,8}):\s*(.+)$/.exec(String(name ?? ''))
  return m ? [m[1], m[2]] : [id, name]
}

const STEPS = [
  'The task',
  'The data',
  'One JPEG step for every image',
  'Four models',
  'A threshold set from real photos only',
  'Occlusion, not Grad-CAM',
  'The limits',
]

export function About() {
  const [about, setAbout] = useState(cachedAbout)
  const [error, setError] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (cachedAbout()) return undefined
    let live = true
    setError(null)
    loadAbout().then(
      (d) => live && setAbout(d),
      (err) => live && setError(err),
    )
    return () => {
      live = false
    }
  }, [attempt])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  useOnReconnect(() => {
    if (error?.kind === 'offline') retry()
  })

  // A link such as #/about?at=size-test opens the page at that part. The chart of step 5 and the
  // fonts arrive a moment later and move everything below them, so for a short time the page
  // follows the part, unless the reader starts to scroll.
  const page = useRef(null)
  useEffect(() => {
    const target = about ? document.getElementById(hashQuery().at ?? '') : null
    if (!target) return undefined
    const follow = new ResizeObserver(() => target.scrollIntoView({ block: 'start' }))
    follow.observe(page.current)
    const stop = () => follow.disconnect()
    const timer = setTimeout(stop, 3000)
    const events = ['wheel', 'touchstart', 'keydown', 'pointerdown']
    events.forEach((name) => window.addEventListener(name, stop, { passive: true }))
    return () => {
      stop()
      clearTimeout(timer)
      events.forEach((name) => window.removeEventListener(name, stop))
    }
  }, [about])

  const nTest = about?.task?.n_test_generators
  return (
    <div className="doc about" ref={page}>
      <header className="doc__top">
        <div>
          {has(nTest) ? (
            <Headline lead="Train on one," accent={`test on ${numberWord(nTest)}.`} size="l" stack />
          ) : (
            <Headline lead="How it" accent="works." size="l" />
          )}
          <p className="doc__lead">
            A detector for AI-generated images. It learns from the images of one generator and is tested on generators
            it has never seen.
          </p>
        </div>
        {about && (
          <ol className="toc" aria-label="The seven steps">
            {STEPS.map((title, i) => (
              <li key={title}>
                <button type="button" onClick={() => scrollToId(`step-${i + 1}`)}>
                  <span className="toc__key">{String(i + 1).padStart(2, '0')}</span>
                  <span className="toc__name">{title}</span>
                  <span />
                </button>
              </li>
            ))}
          </ol>
        )}
      </header>

      {error && <ErrorBanner error={error.kind ? error : { message: 'The project facts could not be read.' }} onRetry={retry} />}
      {!about && !error && <p className="doc__msg">Loading…</p>}
      {about && <Story a={about} />}
    </div>
  )
}

function Step({ n, hero, heroLabel, wide = false, children }) {
  return (
    <section id={`step-${n}`} className="step">
      <div className="step__side">
        <span className="step__n">{String(n).padStart(2, '0')}</span>
        {hero != null && <span className={`step__big ${String(hero).length > 6 ? 'step__big--long' : ''}`}>{hero}</span>}
        {heroLabel && <span className="step__label">{heroLabel}</span>}
      </div>
      <div className={`step__body ${wide ? 'step__body--wide' : ''}`}>
        <h2>
          <Serif text={STEPS[n - 1]} />
        </h2>
        {children}
      </div>
    </section>
  )
}

function Story({ a }) {
  const task = a.task ?? {}
  const data = a.data ?? {}
  const jpeg = a.jpeg_protocol ?? {}
  const models = Array.isArray(a.models) ? a.models : []
  const th = a.threshold ?? {}
  const hm = a.heatmap ?? {}
  const lim = a.limits ?? {}
  const gens = Array.isArray(data.generators) ? data.generators : []
  const genName = (id) => gens.find((g) => g.id === id)?.name ?? generatorName(id)
  const trainName = has(task.train_generator) ? genName(task.train_generator) : null
  const trainTotal = has(data.train_real, data.train_fake) ? data.train_real + data.train_fake : null
  const drop = has(jpeg.mean_acc_orig, jpeg.mean_acc_jpeg) ? (jpeg.mean_acc_orig - jpeg.mean_acc_jpeg).toFixed(1) : null
  const thModel = models.find((m) => m.id === th.model)
  const thName = has(thModel?.short_name) ? `Model ${thModel.short_name}` : `Model ${th.model}`
  const demoCount = models.filter((m) => m.in_demo).length
  // The backend sends "ImageNet photos"; the sentence already says "real photos from …".
  const realSource = has(data.real_source) ? String(data.real_source).replace(/\s+photos?$/i, '') : null
  const passes = Array.isArray(hm.passes_deletion_test) ? hm.passes_deletion_test : []
  const hard = Array.isArray(lim.hard_generators) ? lim.hard_generators : []
  // the size test (finding F10) and the edited photos (finding F13)
  const size = lim.size_test ?? {}
  const toTrain = size.real_to_train_size ?? {}
  const toSmall = size.real_to_smallest ?? {}
  const shrunk = size.fakes ?? {}
  const edits = lim.edited_photos ?? {}

  return (
    <div className="story">
      {/* ---------------------------------------------------------------- 1 */}
      <Step n={1} hero={has(task.n_unseen_generators) ? task.n_unseen_generators : null} heroLabel="generators the models never saw">
        {has(task.question) && <p className="step__quote">“{task.question}”</p>}
        <p>
          <S need={[trainName, task.n_test_generators]}>
            The models learn from the images of one generator, {trainName}, and are tested on {numberWord(task.n_test_generators)}.
          </S>
          <S need={[task.n_unseen_generators]}>
            {capital(numberWord(task.n_unseen_generators))} of them were never seen in training. That is the hard part,
            because new generators appear all the time.
          </S>
        </p>
        {gens.length > 0 && (
          <figure className="exhibit">
            <ul className="gens">
              {gens.map((g) => (
                <li key={g.id} className={g.id === task.train_generator ? 'is-train' : ''}>
                  {g.name ?? generatorName(g.id)}
                  {has(g.resolution_px) && <sup>{g.resolution_px}</sup>}
                </li>
              ))}
            </ul>
            <figcaption>
              {trainName && <>In italics: the only generator used for training. </>}
              Small numbers: the image size in pixels.
            </figcaption>
          </figure>
        )}
      </Step>

      {/* ---------------------------------------------------------------- 2 */}
      <Step n={2} hero={trainTotal != null ? fmtInt(trainTotal) : null} heroLabel="training images">
        <p>
          <S need={[data.source, data.train_real, data.train_fake, trainName]}>
            From {data.source}: {fmtInt(data.train_real)} real photos{realSource ? ` from ${realSource}` : ''} and{' '}
            {fmtInt(data.train_fake)} images made by {trainName}.
          </S>
          <S need={[data.holdout_real, data.holdout_fake]}>
            Another {fmtInt(data.holdout_real)} of each are held out. They pick the best epoch and set the threshold.
          </S>
          <S need={[data.test_real_per_generator, data.test_fake_per_generator]}>
            Each test generator brings {fmtInt(data.test_real_per_generator)} real and {fmtInt(data.test_fake_per_generator)}{' '}
            generated images.
          </S>
        </p>
        {has(data.train_real, data.train_fake) && (
          <table className="ledger exhibit">
            <thead>
              <tr>
                <th scope="col">Set</th>
                <th scope="col">Real</th>
                <th scope="col">Generated</th>
                <th scope="col">Used for</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Train</th>
                <td>{fmtInt(data.train_real)}</td>
                <td>{fmtInt(data.train_fake)}</td>
                <td>learning{trainName ? `, ${trainName} only` : ''}</td>
              </tr>
              {has(data.holdout_real, data.holdout_fake) && (
                <tr>
                  <th scope="row">Holdout</th>
                  <td>{fmtInt(data.holdout_real)}</td>
                  <td>{fmtInt(data.holdout_fake)}</td>
                  <td>choosing the epoch and the threshold</td>
                </tr>
              )}
              {has(data.test_real_per_generator, data.test_fake_per_generator) && (
                <tr>
                  <th scope="row">Test</th>
                  <td>{fmtInt(data.test_real_per_generator)}</td>
                  <td>{fmtInt(data.test_fake_per_generator)}</td>
                  <td>
                    the reported numbers{has(task.n_test_generators) ? `, for each of ${task.n_test_generators} generators` : ''}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        )}
      </Step>

      {/* ---------------------------------------------------------------- 3 */}
      <Step n={3} hero={has(jpeg.quality) ? `Q${jpeg.quality}` : null} heroLabel="JPEG quality, for real and generated images alike">
        <p>
          <S need={[jpeg.real_format, jpeg.fake_format]}>
            In the raw dataset the real photos are {jpeg.real_format} files and the generated images are {jpeg.fake_format}{' '}
            files. A detector could learn the file format and never look at the picture.
          </S>
          <S need={[jpeg.quality]}>
            So every image, real or generated, is saved again as JPEG at quality {jpeg.quality} before a model sees it.
          </S>
        </p>
        {has(jpeg.model, drop, jpeg.mean_acc_orig, jpeg.mean_acc_jpeg) && (
          <figure className="exhibit beforeafter">
            <p>
              <span className="beforeafter__n">{fmtPct(jpeg.mean_acc_orig)}</span>
              <span className="beforeafter__l">files as they are</span>
            </p>
            <span className="beforeafter__arrow" aria-hidden="true" />
            <p>
              <span className="beforeafter__n">{fmtPct(jpeg.mean_acc_jpeg)}</span>
              <span className="beforeafter__l">after the JPEG step</span>
            </p>
            <figcaption>
              Mean accuracy of Model {jpeg.model}
              {has(task.n_test_generators) ? ` on the ${numberWord(task.n_test_generators)} generators` : ''}. The step costs{' '}
              {drop} points
              {has(jpeg.largest_drop?.generator, jpeg.largest_drop?.points)
                ? `, most of them on ${genName(jpeg.largest_drop.generator)} (−${jpeg.largest_drop.points})`
                : ''}
              : that part of the old score was the shortcut.
            </figcaption>
          </figure>
        )}
      </Step>

      {/* ---------------------------------------------------------------- 4 */}
      <Step n={4} hero={models.length || null} heroLabel={demoCount ? `models, ${numberWord(demoCount)} of them in this demo` : 'models'} wide>
        <p>
          From a CNN that learns everything from pixels to a frozen CLIP with a single linear layer on top. The numbers
          are accuracy on the unseen generators at both thresholds, and mean average precision.
        </p>
        {models.length > 0 && <Models models={models} />}
      </Step>

      {/* ---------------------------------------------------------------- 5 */}
      <Step
        n={5}
        hero={
          has(th.unseen_acc_at_05, th.unseen_acc_at_t95) ? (
            <>
              {th.unseen_acc_at_05}
              <i aria-hidden="true"> → </i>
              <span className="visually-hidden"> to </span>
              {th.unseen_acc_at_t95}
            </>
          ) : null
        }
        heroLabel={has(th.model) ? `% accuracy of Model ${th.model} on the unseen generators` : '% accuracy on the unseen generators'}
        wide
      >
        <p>
          <S need={[th.model]}>
            {thName} ranks images well, but its scores for unseen generators sit just above real photos and far below
            0.5. At the usual threshold it calls them real.
          </S>
          <S need={[th.real_holdout_images, th.percentile, th.t_95_logit]}>
            So the threshold is set from {fmtInt(th.real_holdout_images)} real holdout photos only: <T95 /> is the logit
            that {th.percentile}% of them stay below, {fmtLogit(th.t_95_logit)}. No generated test image is used to
            choose it.
          </S>
        </p>
        {has(th.t_95_logit, th.real_median_logit) && <LogitLine t95={th.t_95_logit} median={th.real_median_logit} />}
        <AccuracyChart model={th.model} gens={gens} train={task.train_generator} />
        <p>
          <S need={[th.fpr_on_real_test_mean_unseen7]}>
            On the real test photos of the unseen generators, <T95 /> calls {fmtPct(th.fpr_on_real_test_mean_unseen7)}{' '}
            AI-generated on average, close to the 5% it was set for.
          </S>
          <S need={[th.tpr_at_5fpr_unseen]}>At 5% false alarms it catches {fmtPct(th.tpr_at_5fpr_unseen)} of the unseen fakes.</S>
        </p>
        <p>
          A score right next to the threshold could fall on either side, so the demo shows “Not sure” when the score is
          within {UNSURE_BAND_TEXT} of it. That band is a display choice. We did not tune it on any data.
        </p>
      </Step>

      {/* ---------------------------------------------------------------- 6 */}
      <Step n={6} hero={has(hm.positions) ? hm.positions : null} heroLabel="forward passes for one heatmap">
        <div className="occl">
          <div>
            <p>
              <S need={[hm.patch_px, hm.positions, hm.grid]}>
                A gray {hm.patch_px}-pixel patch covers the image in {hm.positions} places, one at a time. Each cell of
                the {hm.grid} × {hm.grid} map shows how far the AI score fell when that part was hidden.
              </S>
              <S need={[hm.seconds_per_image]}>The price is time: about {hm.seconds_per_image} s per image.</S>
            </p>
            <p>
              <S need={[passes.length || null]}>
                Every kind of map went through a deletion test: delete what the map calls important and see if the
                score falls further than for a random map or a centre map.
              </S>
              <S need={[hm.rollout_passes === false || null, hm.rollout_rank_corr_b_vs_c]}>
                Attention rollout gives the same map for Models B and C (rank correlation{' '}
                {Number(hm.rollout_rank_corr_b_vs_c).toFixed(2)}). It shows where CLIP looks, not why the detector decides.
              </S>
            </p>
            <ul className="methods">
              {passes.length > 0 && (
                <li className="is-pass">
                  <b>Occlusion</b>
                  <span>passed, for Models {list(passes)}</span>
                </li>
              )}
              {hm.gradcam_passes === false && (
                <li>
                  <b>Grad-CAM</b>
                  <span>did not pass</span>
                </li>
              )}
              {hm.rollout_passes === false && (
                <li>
                  <b>Attention rollout</b>
                  <span>did not pass</span>
                </li>
              )}
            </ul>
          </div>
          {has(hm.positions) && Number.isInteger(Math.sqrt(hm.positions)) && <PatchGrid side={Math.sqrt(hm.positions)} n={hm.positions} />}
        </div>
      </Step>

      {/* ---------------------------------------------------------------- 7 */}
      <Step
        n={7}
        hero={hard[0] && has(hard[0].acc_t95) ? fmtPct(hard[0].acc_t95) : null}
        heroLabel={
          hard[0] ? (
            <>
              {genName(hard[0].id)} at <T95 />, close to chance (50%)
            </>
          ) : null
        }
        wide
      >
        <ul className="limits">
          {hard.length > 0 && (
            <li>
              <b>Some generators stay hard.</b>{' '}
              {list(hard.map((h) => `${genName(h.id)}${has(h.acc_t95) ? ` (${fmtPct(h.acc_t95)})` : ''}`))} stay near chance
              even with the new threshold.
            </li>
          )}
          {has(lim.real_photos_source) && (
            <li>
              <b>One source of real photos.</b> All of them come from {lim.real_photos_source}. The threshold works because
              real photos score in the same place everywhere; photos from phones or other sources may move it.
            </li>
          )}
          {has(lim.seeds, lim.noise_points) && (
            <li>
              <b>{lim.seeds === 1 ? 'One training run each.' : `${capital(numberWord(lim.seeds))} training runs each.`}</b> A
              difference of about {lim.noise_points} points on one generator is noise.
            </li>
          )}
          {has(hm.flips_at_30pct?.C) && (
            <li>
              <b>A heatmap explains part of a decision.</b> Deleting the top 30% of cells flips{' '}
              {fmtPct(hm.flips_at_30pct.C)} of the fakes that Model C detects.
            </li>
          )}
          {lim.robustness_tested === false && (
            <li>
              <b>Not tested.</b> Blur, resizing or heavier JPEG compression at test time.
            </li>
          )}
          {has(toTrain.px, toTrain.fpr_own, toTrain.fpr_resized) && (
            <li id={SIZE_TEST_ID}>
              <b>Image size changes the score.</b> In our size test, real photos resized to {toTrain.px} px, the size of
              the training fakes, were called AI-generated {fmtPct(toTrain.fpr_resized)} of the time, against{' '}
              {fmtPct(toTrain.fpr_own)} at their own size.{' '}
              <S need={[toSmall.px, toSmall.fpr_own, toSmall.fpr_resized]}>
                Shrunk to {toSmall.px} px: {fmtPct(toSmall.fpr_resized)}, against {fmtPct(toSmall.fpr_own)}.
              </S>
              <S need={[shrunk.px, shrunk.tpr_own, shrunk.tpr_resized]}>
                Fakes resized to {shrunk.px} px were caught {fmtPct(shrunk.tpr_resized)} of the time, down from{' '}
                {fmtPct(shrunk.tpr_own)}.
              </S>
              So Detect adds a note to uploads with a shorter side under {SMALL_SIDE_PX} px.
            </li>
          )}
          {has(edits.photos, edits.false_alarms, edits.edited_false_alarms, edits.tagged_false_alarms) && (
            <li>
              <b>Edited and black-and-white photos set off false alarms.</b> Model {edits.model ?? th.model} called{' '}
              {edits.false_alarms} of {fmtInt(edits.photos)} everyday {edits.photos_source} photos AI-generated.{' '}
              {edits.edited_false_alarms} of those {edits.tagged_false_alarms} are black-and-white or visibly edited or
              filtered
              {has(edits.tagged_other, edits.edited_other) &&
                `, against ${edits.edited_other} of the ${edits.tagged_other} other photos we tagged`}
              . Studio and professionally retouched photos looked like a third group at first, but none was in the
              tagged sample, so that part is not confirmed.
            </li>
          )}
        </ul>
        <p className="story__next">
          <a className="btn" href="#/">
            Try an image
          </a>
          <a className="btn btn--line" href="#/results">
            See every table
          </a>
        </p>
      </Step>
    </div>
  )
}

/* ------------------------------------------------------------------ step 4: the models */

function Models({ models }) {
  const best = (key) => Math.max(...models.map((m) => (Number.isFinite(m[key]) ? m[key] : -Infinity)))
  const top = { unseen_acc_05: best('unseen_acc_05'), unseen_acc_t95: best('unseen_acc_t95'), mean_ap: best('mean_ap') }
  const num = (m, key) => <td className={`is-num ${m[key] === top[key] ? 'is-best' : ''}`}>{fmtPct(m[key])}</td>
  return (
    <figure className="exhibit">
      <table className="models">
        <thead>
          <tr>
            <th scope="col" colSpan={2}>
              Model
            </th>
            <th scope="col">Learns from</th>
            <th scope="col" className="is-num">
              At 0.5
            </th>
            <th scope="col" className="is-num">
              At <T95 />
            </th>
            <th scope="col" className="is-num">
              Mean AP
            </th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => {
            const [head, rest] = splitLabel(m.name, m.id)
            return (
              <tr key={m.id} className={m.in_demo ? '' : 'is-out'}>
                <td className="models__letter" aria-hidden="true">
                  {m.id}
                </td>
                <th scope="row">
                  <span className="visually-hidden">{head}: </span>
                  {capital(String(rest))}
                  {!m.in_demo && <small>not in the demo</small>}
                </th>
                <td>{m.input}</td>
                {num(m, 'unseen_acc_05')}
                {num(m, 'unseen_acc_t95')}
                {num(m, 'mean_ap')}
              </tr>
            )
          })}
        </tbody>
      </table>
      <figcaption>Underlined: the best value in each column.</figcaption>
    </figure>
  )
}

/* ------------------------------------------------------------------ step 5: the logit line */

// Where the real photos sit, where t95 is, where 0.5 is. The thick part between the two
// thresholds is what the new threshold changes.
function LogitLine({ t95, median }) {
  const lo = Math.floor(Math.min(t95, median)) - 2
  const hi = 2
  const at = (v) => `${((v - lo) / (hi - lo)) * 100}%`
  return (
    <figure className="exhibit">
      <div
        className="lline"
        role="img"
        aria-label={`A logit line. The median real photo is at ${fmtLogit(median)}, the threshold t95 at ${fmtLogit(t95)}, the usual threshold 0.5 at logit 0.`}
      >
        <span className="lline__base" />
        <span className="lline__band" style={{ left: at(t95), right: `calc(100% - ${at(0)})` }} />
        <span className="lline__mark lline__mark--median" style={{ left: at(median) }}>
          <b>median real photo {fmtLogit(median)}</b>
        </span>
        <span className="lline__mark lline__mark--tick" style={{ left: at(t95) }}>
          <b>
            <T95 /> {fmtLogit(t95)}
          </b>
        </span>
        <span className="lline__mark lline__mark--tick" style={{ left: at(0) }}>
          <b>0.5 (logit 0)</b>
        </span>
      </div>
      <figcaption>
        The logit of an image, from “real” on the left to “AI-generated” on the right. The thick part is the gap between
        the two thresholds: an image that lands there is called real at 0.5 and AI-generated at <T95 />.
      </figcaption>
    </figure>
  )
}

/* ------------------------------------------------------------------ step 5: accuracy per generator */

// Accuracy of one model on each generator at 0.5 and at t95, read from table T5.
function accuracyRows(table, model, ids) {
  const cols = table?.columns ?? []
  if (String(cols[0]).toLowerCase() !== 'part') return null
  const rows = (table.rows ?? []).map((r) => (Array.isArray(r) ? r : cols.map((c) => r?.[c])))
  const pick = (re) => rows.find((r) => re.test(String(r[0])) && String(r[1]).startsWith(`${model}:`))
  const at05 = pick(/^accuracy at .*0\.5/i)
  const at95 = pick(/^accuracy at t_95/i)
  if (!at05 || !at95) return null
  const out = []
  for (const id of ids) {
    const c = cols.findIndex((name) => String(name).toLowerCase() === id)
    if (c < 0 || !Number.isFinite(at05[c]) || !Number.isFinite(at95[c])) continue
    out.push({ id, a: at05[c], b: at95[c] })
  }
  return out.length ? out : null
}

function AccuracyChart({ model, gens, train }) {
  const { data } = useResults()
  const rows = data && model ? accuracyRows(data.tables?.T5, model, gens.map((g) => g.id)) : null
  if (!rows) return null
  rows.sort((x, y) => y.b - y.a - (x.b - x.a)) // largest gain first

  const lo = Math.floor((Math.min(...rows.flatMap((r) => [r.a, r.b])) - 2) / 10) * 10
  const at = (v) => ((v - lo) / (100 - lo)) * 100
  const ticks = []
  for (let v = Math.ceil((lo + 1) / 10) * 10; v <= 100; v += 10) ticks.push(v)
  const name = (id) => gens.find((g) => g.id === id)?.name ?? generatorName(id)
  const gain = (r) => {
    const d = r.b - r.a
    return `${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(1)}`
  }

  return (
    <figure className="exhibit chart">
      <p className="chart__title">
        Accuracy of Model {model} on each generator, in %
        <span className="chart__legend">
          <i className="chart__dot chart__dot--a" /> at 0.5
          <i className="chart__dot chart__dot--b" /> at <T95 />
        </span>
      </p>
      <div className="chart__plot">
        <div className="chart__scale" aria-hidden="true">
          <span />
          <span className="chart__ticks">
            {ticks.map((v) => (
              <b key={v} style={{ left: `${at(v)}%` }}>
                {v}
              </b>
            ))}
          </span>
          <span />
        </div>
        <ul>
          {rows.map((r) => (
            <li key={r.id} title={`${name(r.id)}: ${r.a.toFixed(1)}% at 0.5, ${r.b.toFixed(1)}% at t95`}>
              <span className="chart__name">
                {name(r.id)}
                {r.id === train && <small>training</small>}
              </span>
              <span className="chart__track">
                {ticks.map((v) => (
                  <i key={v} className="chart__grid" style={{ left: `${at(v)}%` }} />
                ))}
                <i
                  className="chart__bar"
                  style={{ left: `${at(Math.min(r.a, r.b))}%`, width: `${Math.abs(at(r.b) - at(r.a))}%` }}
                />
                <i className="chart__dot chart__dot--a" style={{ left: `${at(r.a)}%` }} />
                <i className="chart__dot chart__dot--b" style={{ left: `${at(r.b)}%` }} />
              </span>
              <span className="chart__val">
                {r.a.toFixed(1)} <i aria-hidden="true">→</i>
                <span className="visually-hidden"> to </span> {r.b.toFixed(1)}
                <b>{gain(r)}</b>
              </span>
            </li>
          ))}
        </ul>
      </div>
      <figcaption>
        50% is a coin flip. Sorted by the gain. From table T5 on the Results page.
      </figcaption>
    </figure>
  )
}

/* ------------------------------------------------------------------ step 6: the patch positions */

// One dot per position of the patch (15 x 15 = 225), and the patch itself on one of them.
function PatchGrid({ side, n }) {
  const dots = []
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) dots.push(<circle key={`${x}-${y}`} cx={x + 1} cy={y + 1} r="0.13" />)
  const px = Math.round(side * 0.62)
  const py = Math.round(side * 0.36)
  return (
    <figure className="patch">
      <svg viewBox={`0 0 ${side + 1} ${side + 1}`} role="img" aria-label={`${side} by ${side} positions of the gray patch`}>
        <rect className="patch__frame" x="0.15" y="0.15" width={side + 0.7} height={side + 0.7} />
        <g className="patch__dots">{dots}</g>
        <rect className="patch__patch" x={px} y={py} width="2" height="2" />
      </svg>
      <figcaption>
        {side} × {side} = {n} positions. The gray square is the patch, on one of them.
      </figcaption>
    </figure>
  )
}
