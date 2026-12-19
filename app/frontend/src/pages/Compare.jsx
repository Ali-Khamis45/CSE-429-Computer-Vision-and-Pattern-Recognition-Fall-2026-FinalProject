import { ApiError } from '../api/client.js'
import { ErrorBanner } from '../components/ErrorBanner.jsx'
import { Gallery } from '../components/Gallery.jsx'
import { Gauge, GaugeLegend } from '../components/Gauge.jsx'
import { ImageStage } from '../components/ImageStage.jsx'
import { DEMO_MODELS } from '../config.js'
import { explain } from '../lib/explain.js'
import { MODEL_INFO, VERDICT_LABEL, generatorName } from '../lib/format.js'
import { useShortNames } from '../state/about.js'
import { useHealth, useOnReconnect } from '../state/health.jsx'
import { usePrediction, useSelection } from '../state/selection.jsx'
import { useGalleryDeepLink, useImageInput } from '../state/useImageInput.js'
import './Compare.css'

const MODELS = DEMO_MODELS.join(',')

export function Compare() {
  const { selection } = useSelection()
  const health = useHealth()
  const names = useShortNames()
  const prediction = usePrediction(MODELS)
  const { takeFile, pick, inputError, clearInputError } = useImageInput()
  useGalleryDeepLink(pick)

  const fresh = prediction.key === selection?.key
  const data = fresh && prediction.status === 'done' ? prediction.data : null
  const loading = fresh && prediction.status === 'loading'
  const error = inputError ?? (fresh && prediction.status === 'error' ? prediction.error : null)
  const offline = health.phase === 'down' && !error
  const truth = selection?.kind === 'gallery' ? selection.item : null
  const line = data ? explain(data.results, truth) : null

  // When the backend answers again, ask the models again if the backend was the problem.
  useOnReconnect(() => {
    if (prediction.status === 'error' && prediction.error?.kind === 'offline') prediction.retry()
  })

  return (
    <div className="compare">
      <header className="compare__head">
        <div>
          <p className="micro">Compare</p>
          <h1 className="page-title">Same image, three models</h1>
        </div>
        <GaugeLegend />
      </header>

      {offline && <ErrorBanner error={new ApiError('offline')} />}
      {error && (
        <ErrorBanner
          error={error}
          onRetry={!inputError && error.kind !== 'bad_request' ? prediction.retry : undefined}
          onDismiss={inputError ? clearInputError : undefined}
        />
      )}

      <div className="compare__body">
        <div className="compare__image">
          <div className="compare__stage">
            <ImageStage selection={selection} onFile={takeFile} busy={loading} />
          </div>
          {truth && (
            <p className="compare__truth">
              <span className="micro">Ground truth</span>
              <span>{truth.label === 'real' ? 'Real photo' : `AI-generated · ${generatorName(truth.generator)}`}</span>
            </p>
          )}
        </div>

        <div className="compare__cards">
          {DEMO_MODELS.map((m) => (
            <ModelCard
              key={m}
              model={m}
              name={names[m]}
              result={data?.results.find((r) => r.model === m)}
              answered={Boolean(data)}
              loading={loading}
              truth={truth}
            />
          ))}
        </div>
      </div>

      <div className={`compare__line ${line ? `compare__line--${line.tone}` : ''}`} aria-live="polite">
        <span className="micro">{line?.tone === 'agree' ? 'They agree' : line ? 'Why they disagree' : 'Explanation'}</span>
        <p>{line ? line.text : loading ? 'Asking all three models…' : 'Pick or drop an image to compare the three models.'}</p>
      </div>

      <div className="compare__gallery">
        <Gallery selectedId={truth?.id ?? null} onPick={pick} />
      </div>
    </div>
  )
}

function VerdictRow({ label, verdict, truth }) {
  return (
    <div className="mcard__row">
      <span className="mcard__thr mono">{label}</span>
      <span className={`mcard__verdict mcard__verdict--${verdict ?? 'none'}`}>{verdict ? VERDICT_LABEL[verdict] : '—'}</span>
      {verdict && truth && (
        <span className="mcard__mark">{truth.label === verdict ? '✓ right' : '✗ wrong'}</span>
      )}
    </div>
  )
}

function ModelCard({ model, name, result, answered, loading, truth }) {
  const info = MODEL_INFO[model]
  const split = result && result.verdict_at_05 !== result.verdict_at_t95
  return (
    <article className={`mcard ${split ? 'mcard--split' : ''}`} aria-busy={loading}>
      <header className="mcard__head">
        <h2 className="mcard__name">{name}</h2>
        <p className="mcard__desc">{info.short}</p>
      </header>

      {answered && !result ? (
        <p className="mcard__missing">No answer from Model {model}. Is it loaded? See the badge in the corner.</p>
      ) : (
        <>
          <div className="mcard__verdicts">
            <VerdictRow label="at 0.5" verdict={result?.verdict_at_05} truth={truth} />
            <VerdictRow label="at t_95" verdict={result?.verdict_at_t95} truth={truth} />
          </div>
          <Gauge
            size="md"
            logit={result?.logit}
            t95={result?.t_95}
            verdict={result?.verdict_at_t95}
            label={name}
          />
        </>
      )}
      {loading && <div className="mcard__loading" aria-hidden="true" />}
    </article>
  )
}
