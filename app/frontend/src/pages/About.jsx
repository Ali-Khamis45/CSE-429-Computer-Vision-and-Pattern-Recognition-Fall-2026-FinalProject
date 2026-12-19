// "How it works": seven short sections. The sentences are written here; every number comes
// from GET /api/about (shape in README.md). A sentence whose numbers are missing is left out.
import { useCallback, useEffect, useState } from 'react'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Gauge } from '../components/Gauge.jsx'
import { fmtInt, fmtLogit, fmtPct, generatorName } from '../lib/format.js'
import { cachedAbout, loadAbout } from '../state/about.js'
import { useOnReconnect } from '../state/health.jsx'
import './About.css'

const has = (...vals) => vals.every((v) => v !== undefined && v !== null && v !== '' && !(typeof v === 'number' && !Number.isFinite(v)))

/** Renders children only if every value in `need` is present. */
function S({ need = [], children }) {
  return has(...need) ? <>{children} </> : null
}

const list = (items) =>
  items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`

/** "A: ResNet-50, fine-tuned" -> ["A", "ResNet-50, fine-tuned"]; "D v2: CausalCLIP ..." -> ["D v2", ...] */
function splitLabel(name, id) {
  const m = /^([^:]{1,8}):\s*(.+)$/.exec(String(name ?? ''))
  return m ? [m[1], m[2]] : [id, name]
}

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

  return (
    <div className="page about">
      <header className="about__head">
        <p className="micro">How it works</p>
        <h1 className="page-title">The project in seven steps</h1>
        <p className="page-lead">
          A detector that tells real photos from AI-generated images, trained on one generator and tested on images
          from generators it has never seen.
        </p>
      </header>

      {error && <ErrorBanner error={error.kind ? error : { message: 'The project facts could not be read.' }} onRetry={retry} />}
      {!about && !error && <p className="about__loading">Loading…</p>}
      {about && <Story a={about} />}
    </div>
  )
}

function Step({ n, title, hero, heroLabel, children }) {
  return (
    <section className="step">
      <div className="step__hero">
        <span className="step__n mono">{String(n).padStart(2, '0')}</span>
        {hero != null && (
          <span className="step__big" style={{ '--chars': Math.max(3, String(hero).length) }}>
            {hero}
          </span>
        )}
        {heroLabel && <span className="step__big-label">{heroLabel}</span>}
      </div>
      <div className="step__body">
        <h2>{title}</h2>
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

  return (
    <div className="story">
      <Step n={1} title="The task" hero={has(task.n_unseen_generators) ? task.n_unseen_generators : null} heroLabel="generators the model never saw">
        {has(task.question) && <p className="step__quote">“{task.question}”</p>}
        <p>
          <S need={[trainName, task.n_test_generators]}>
            We train on images from one generator, {trainName}, and test on {task.n_test_generators} generators.
          </S>
          <S need={[task.n_unseen_generators]}>
            {task.n_unseen_generators} of them were never seen in training: that is the hard part, because new
            generators appear all the time.
          </S>
        </p>
      </Step>

      <Step n={2} title="The data" hero={trainTotal != null ? fmtInt(trainTotal) : null} heroLabel="training images">
        <p>
          <S need={[data.source, data.train_real, data.train_fake, trainName]}>
            From {data.source}: {fmtInt(data.train_real)} real photos{realSource ? ` from ${realSource}` : ''} and{' '}
            {fmtInt(data.train_fake)} images made by {trainName}.
          </S>
          <S need={[data.holdout_real, data.holdout_fake]}>
            Another {fmtInt(data.holdout_real)} + {fmtInt(data.holdout_fake)} are held out to pick the best epoch and
            to set the threshold.
          </S>
          <S need={[data.test_real_per_generator, data.test_fake_per_generator]}>
            Each test generator brings {fmtInt(data.test_real_per_generator)} real and {fmtInt(data.test_fake_per_generator)} fake
            images.
          </S>
        </p>
        {gens.length > 0 && (
          <ul className="gens">
            {gens.map((g) => (
              <li key={g.id} className={g.id === task.train_generator ? 'is-train' : ''}>
                <span>{g.name ?? generatorName(g.id)}</span>
                {has(g.resolution_px) && <span className="mono">{g.resolution_px} px</span>}
                {g.id === task.train_generator && <span className="gens__tag">training</span>}
              </li>
            ))}
          </ul>
        )}
      </Step>

      <Step n={3} title="The JPEG protocol" hero={has(jpeg.quality) ? `Q${jpeg.quality}` : null} heroLabel="one JPEG step for every image">
        <p>
          <S need={[jpeg.real_format, jpeg.fake_format]}>
            In the raw dataset the real photos are {jpeg.real_format} files and the generated images are {jpeg.fake_format}{' '}
            files, so a detector could learn the file format instead of the image.
          </S>
          <S need={[jpeg.quality]}>
            So every image, real and fake, is re-encoded to JPEG quality {jpeg.quality} before any model sees it.
          </S>
          <S need={[jpeg.model, drop, jpeg.mean_acc_orig, jpeg.mean_acc_jpeg]}>
            That costs Model {jpeg.model} {drop} points of mean accuracy ({fmtPct(jpeg.mean_acc_orig)} →{' '}
            {fmtPct(jpeg.mean_acc_jpeg)})
            {has(jpeg.largest_drop?.generator, jpeg.largest_drop?.points)
              ? `, most of it on ${genName(jpeg.largest_drop.generator)} (−${jpeg.largest_drop.points} points)`
              : ''}
            : part of the old score was the shortcut.
          </S>
        </p>
      </Step>

      <Step
        n={4}
        title="Four models"
        hero={models.length || null}
        heroLabel={demoCount ? `models, ${demoCount} in this demo` : 'models'}
      >
        <p>
          From a CNN that learns everything from pixels to a frozen CLIP with only a linear layer on top.
          {demoCount > 0 && ' The demo runs the ones marked “demo”.'}
        </p>
        {models.length > 0 && (
          <table className="models">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Learns from</th>
                <th scope="col" className="is-num">Unseen acc. at 0.5</th>
                <th scope="col" className="is-num">at t_95</th>
                <th scope="col" className="is-num">Mean AP</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const [head, rest] = splitLabel(m.name, m.id)
                return (
                <tr key={m.id} className={m.in_demo ? 'is-demo' : ''}>
                  <th scope="row">
                    <b>{head}</b> {rest}
                    {m.in_demo && <span className="models__tag">demo</span>}
                  </th>
                  <td>{m.input}</td>
                  <td className="is-num">{fmtPct(m.unseen_acc_05)}</td>
                  <td className="is-num">{fmtPct(m.unseen_acc_t95)}</td>
                  <td className="is-num">{fmtPct(m.mean_ap)}</td>
                </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </Step>

      <Step
        n={5}
        title="A threshold set from real photos only"
        hero={has(th.unseen_acc_at_05, th.unseen_acc_at_t95) ? `${th.unseen_acc_at_05}→${th.unseen_acc_at_t95}` : null}
        heroLabel={has(th.model) ? `% accuracy of Model ${th.model} on unseen generators` : '% accuracy on unseen generators'}
      >
        <p>
          <S need={[th.model]}>
            {thName} ranks images well, but its scores for unseen
            generators sit just above real photos and far below 0.5, so at the usual threshold it calls them real.
          </S>
          <S need={[th.real_holdout_images, th.percentile, th.t_95_logit]}>
            We set a new threshold from {fmtInt(th.real_holdout_images)} real holdout photos only: t_95 = logit{' '}
            {fmtLogit(th.t_95_logit)}, the value {th.percentile}% of them stay below. No fake test image is used to
            choose it.
          </S>
          <S need={[th.fpr_on_real_test_mean_unseen7]}>
            On the real test photos of the {has(task.n_unseen_generators) ? task.n_unseen_generators : ''} unseen
            generators it calls {fmtPct(th.fpr_on_real_test_mean_unseen7)} fake on average, close to the 5% it was set for.
          </S>
          <S need={[th.tpr_at_5fpr_unseen]}>
            At 5% false alarms it catches {fmtPct(th.tpr_at_5fpr_unseen)} of the unseen fakes.
          </S>
        </p>
        {has(th.t_95_logit, th.real_median_logit) && (
          <div className="step__gauge">
            <span className="micro">Marker: the median real photo</span>
            <Gauge size="md" logit={th.real_median_logit} t95={th.t_95_logit} verdict="real" label="Median logit of real photos" />
          </div>
        )}
      </Step>

      <Step n={6} title="Why occlusion, not Grad-CAM" hero={has(hm.positions) ? hm.positions : null} heroLabel="forward passes per heatmap">
        <p>
          <S need={[hm.patch_px, hm.positions, hm.grid]}>
            A gray {hm.patch_px}-pixel patch slides over {hm.positions} positions; each cell of the {hm.grid} × {hm.grid}{' '}
            map shows how much the fake score drops when that part is hidden.
          </S>
          <S need={[passes.length || null]}>
            We checked every map with a deletion test, and only occlusion beat a random map and a center map (Models{' '}
            {list(passes)}).
          </S>
          <S need={[hm.gradcam_passes === false || null]}>Grad-CAM, the usual default, did not.</S>
          <S need={[hm.rollout_passes === false || null, hm.rollout_rank_corr_b_vs_c]}>
            Attention rollout did not either, and it gives the same map for Models B and C (rank correlation{' '}
            {Number(hm.rollout_rank_corr_b_vs_c).toFixed(2)}): it shows where CLIP looks, not why the detector decides.
          </S>
          <S need={[hm.seconds_per_image]}>The price is time: about {hm.seconds_per_image} s per image.</S>
        </p>
      </Step>

      <Step
        n={7}
        title="The limits"
        hero={hard[0] && has(hard[0].acc_t95) ? fmtPct(hard[0].acc_t95) : null}
        heroLabel={hard[0] ? `${genName(hard[0].id)} at t_95, close to chance (50%)` : null}
      >
        <ul className="limits">
          {hard.length > 0 && (
            <li>
              {list(hard.map((h) => `${genName(h.id)}${has(h.acc_t95) ? ` (${fmtPct(h.acc_t95)})` : ''}`))} stay near
              chance even with the new threshold.
            </li>
          )}
          {has(lim.real_photos_source) && (
            <li>
              All real photos come from {lim.real_photos_source}. The threshold works because the real band is in the
              same place everywhere; photos from phones or other sources may move it.
            </li>
          )}
          {has(lim.seeds, lim.noise_points) && (
            <li>
              Each model was trained {lim.seeds === 1 ? 'once, with one seed' : `${lim.seeds} times`}; a difference of
              about {lim.noise_points} points on one generator is noise.
            </li>
          )}
          {has(hm.flips_at_30pct?.C) && (
            <li>
              Heatmaps explain only part of a decision: deleting the top 30% of cells flips {fmtPct(hm.flips_at_30pct.C)} of
              Model C's detected fakes.
            </li>
          )}
          {lim.robustness_tested === false && (
            <li>Robustness to JPEG, blur and resizing at test time was not tested.</li>
          )}
        </ul>
      </Step>
    </div>
  )
}
