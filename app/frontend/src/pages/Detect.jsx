import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../api/client.js'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Gallery } from '../components/Gallery.jsx'
import { Gauge, GaugeLegend } from '../components/Gauge.jsx'
import { HeatmapControls, HeatmapOverlay } from '../components/Heatmap.jsx'
import { ImageStage } from '../components/ImageStage.jsx'
import { VERDICT_LABEL, fmtInt, generatorName } from '../lib/format.js'
import { useHeatmapExpectedMs, useShortNames } from '../state/about.js'
import { useHealth, useOnReconnect } from '../state/health.jsx'
import { useHeatmap, usePrediction, useSelection } from '../state/selection.jsx'
import { hashQuery, useGalleryDeepLink, useImageInput } from '../state/useImageInput.js'
import './Detect.css'

const MODEL = 'C'

function deepLink() {
  const q = hashQuery()
  return { img: q.img, heatmap: q.hm === '1' }
}

export function Detect() {
  const { selection } = useSelection()
  const health = useHealth()
  const prediction = usePrediction(MODEL)
  const { takeFile, pick, inputError, clearInputError } = useImageInput()

  // Deep link: #/?img=<gallery id> opens that gallery image, &hm=1 also shows its heatmap.
  const link = useRef(deepLink())
  useGalleryDeepLink(pick)

  const fresh = prediction.key === selection?.key
  const data = fresh && prediction.status === 'done' ? prediction.data : null
  const result = data?.results.find((r) => r.model === MODEL)
  const loading = fresh && prediction.status === 'loading'
  let error = inputError ?? (fresh && prediction.status === 'error' ? prediction.error : null)
  if (data && !result) error = new ApiError('bad_response')
  const offline = health.phase === 'down' && !error

  // ---------- heatmap ----------
  const heatmap = useHeatmap(result ? data.image_id : null, MODEL)
  const heatmapMs = useHeatmapExpectedMs(MODEL)
  const [visible, setVisible] = useState(true)
  const [opacity, setOpacity] = useState(0.7)
  const [smooth, setSmooth] = useState(true)
  const showHeatmap = useCallback(() => {
    setVisible(true)
    heatmap.run()
  }, [heatmap])

  useEffect(() => {
    if (link.current.heatmap && result && heatmap.status === 'idle' && selection?.item?.id === link.current.img) {
      link.current.heatmap = false
      showHeatmap()
    }
  }, [result, heatmap.status, selection, showHeatmap])

  const overlay =
    heatmap.status === 'done' && visible && data
      ? (frame) => (
          <HeatmapOverlay
            frame={frame}
            imageWidth={data.width}
            imageHeight={data.height}
            heatmap={heatmap.data}
            opacity={opacity}
            smooth={smooth}
          />
        )
      : undefined

  const hmError = heatmap.status === 'error' ? heatmap.error : null

  // When the backend answers again, redo what failed because it was unreachable.
  useOnReconnect(() => {
    if (prediction.status === 'error' && prediction.error?.kind === 'offline') prediction.retry()
    else if (hmError?.kind === 'offline') heatmap.run()
  })

  return (
    <div className="detect">
      <div className="detect__main">
        <div className="detect__stage">
          <div className="detect__stage-box">
            <ImageStage
              selection={selection}
              onFile={takeFile}
              busy={loading || heatmap.status === 'loading'}
              overlay={overlay}
            />
          </div>

          {result && (
            <div className="detect__heatmap">
              {hmError && (
                <ErrorBanner
                  error={hmError}
                  onRetry={hmError.kind === 'not_found' ? prediction.retry : heatmap.run}
                  retryLabel={hmError.kind === 'not_found' ? 'Measure again' : 'Try again'}
                />
              )}
              <HeatmapControls
                state={heatmap}
                expectedMs={heatmapMs}
                visible={visible}
                onShow={showHeatmap}
                onToggle={() => setVisible((v) => !v)}
                opacity={opacity}
                onOpacity={setOpacity}
                smooth={smooth}
                onSmooth={setSmooth}
              />
            </div>
          )}
        </div>

        <aside className="detect__panel" aria-live="polite">
          {offline && <ErrorBanner error={new ApiError('offline')} />}
          {error && (
            <ErrorBanner
              error={error}
              onRetry={!inputError && error.kind !== 'bad_request' ? prediction.retry : undefined}
              onDismiss={inputError ? clearInputError : undefined}
            />
          )}

          <Readout result={result} data={data} selection={selection} loading={loading} />
        </aside>
      </div>

      <div className="detect__gallery">
        <Gallery selectedId={selection?.kind === 'gallery' ? selection.item.id : null} onPick={pick} />
      </div>
    </div>
  )
}

function Readout({ result, data, selection, loading }) {
  const verdict = result?.verdict_at_t95
  const differs = result && result.verdict_at_05 !== verdict
  const truth = selection?.kind === 'gallery' ? selection.item : null
  const names = useShortNames()

  return (
    <div className={`readout ${verdict ? `readout--${verdict}` : 'readout--empty'}`}>
      <p className="micro readout__kicker">
        Model {names[MODEL]} · threshold <span className="mono">t_95</span>
      </p>

      <div className="readout__verdict-box">
        {result ? (
          <p className="verdict" key={data.image_id}>
            {VERDICT_LABEL[verdict]}
          </p>
        ) : (
          <p className="verdict verdict--placeholder">{loading ? 'Measuring…' : selection ? '' : 'Real or AI?'}</p>
        )}
      </div>

      <p className="readout__alt">
        {differs ? (
          <>
            At the usual threshold 0.5 it would say <b>{VERDICT_LABEL[result.verdict_at_05]}</b>.
          </>
        ) : result ? (
          <>Both thresholds agree.</>
        ) : (
          <>The verdict of Model C appears here.</>
        )}
      </p>

      <div className="readout__gauge">
        <div className="readout__gauge-head">
          <span className="micro">Logit (raw model output)</span>
        </div>
        <Gauge logit={result?.logit} t95={result?.t_95} verdict={verdict} />
        <GaugeLegend />
      </div>

      {result && (
        <dl className="readout__facts">
          {truth && (
            <div>
              <dt className="micro">Ground truth</dt>
              <dd>
                {truth.label === 'real' ? 'Real photo' : `AI-generated · ${generatorName(truth.generator)}`}
                <span className={`readout__check ${truth.label === verdict ? 'is-right' : 'is-wrong'}`}>
                  {truth.label === verdict ? '✓ model is right' : '✗ model is wrong'}
                </span>
              </dd>
            </div>
          )}
          <div>
            <dt className="micro">Image</dt>
            <dd className="mono">
              {data.width} × {data.height} px
            </dd>
          </div>
          <div>
            <dt className="micro">Time</dt>
            <dd className="mono">{fmtInt(data.time_ms)} ms</dd>
          </div>
        </dl>
      )}
    </div>
  )
}
