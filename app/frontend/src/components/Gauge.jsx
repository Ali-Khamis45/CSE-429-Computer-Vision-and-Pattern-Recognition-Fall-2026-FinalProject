// A logit on a linear axis, with t_95 and 0.5 (logit 0) marked.
// Zones: left of both thresholds = real at both; between them = the two thresholds disagree;
// right of both = fake at both. No percentages: the logit is the model's raw output.
import { GAUGE_MAX, GAUGE_MIN } from '../config.js'
import { fmtLogit } from '../lib/format.js'
import './Gauge.css'

const clamp = (v) => Math.min(GAUGE_MAX, Math.max(GAUGE_MIN, v))
const pct = (v) => ((clamp(v) - GAUGE_MIN) / (GAUGE_MAX - GAUGE_MIN)) * 100
const MINOR = [-10, -5, 5, 10]
const CLOSE = 16 // % of the axis: closer than this, the two labels point away from each other

export function Gauge({ logit, t95, verdict, size = 'lg', label }) {
  const hasT = Number.isFinite(t95)
  const lo = hasT ? Math.min(t95, 0) : 0
  const hi = hasT ? Math.max(t95, 0) : 0
  const close = hasT && Math.abs(pct(t95) - pct(0)) < CLOSE
  const tAnchor = !close ? 'mid' : t95 < 0 ? 'end' : 'start'
  const zAnchor = !close ? 'mid' : t95 < 0 ? 'start' : 'end'
  const bandTitle = hasT && t95 < 0 ? 'Fake at t_95, real at 0.5' : 'Fake at 0.5, real at t_95'

  const hasValue = Number.isFinite(logit)
  const below = hasValue && logit < GAUGE_MIN
  const above = hasValue && logit > GAUGE_MAX
  const aria = hasValue
    ? `Logit ${fmtLogit(logit)}. Threshold t_95 at ${fmtLogit(t95)}, threshold 0.5 at logit 0.`
    : `Logit scale from ${GAUGE_MIN} to ${GAUGE_MAX}. Threshold t_95 at ${fmtLogit(t95)}, threshold 0.5 at logit 0.`

  return (
    <div className={`gauge gauge--${size}`} role="img" aria-label={label ? `${label}. ${aria}` : aria}>
      <div className="gauge__value-row">
        {hasValue && (
          <div
            className={`gauge__pill ${below ? 'is-left' : above ? 'is-right' : ''}`}
            style={{ left: `${pct(logit)}%` }}
          >
            {below && '◂ '}
            {fmtLogit(logit)}
            {above && ' ▸'}
          </div>
        )}
      </div>

      <div className="gauge__track">
        <div className="gauge__zone gauge__zone--real" style={{ left: 0, width: `${pct(lo)}%` }} />
        {hasT && (
          <div
            className="gauge__zone gauge__zone--band"
            style={{ left: `${pct(lo)}%`, width: `${pct(hi) - pct(lo)}%` }}
            title={bandTitle}
          />
        )}
        <div className="gauge__zone gauge__zone--fake" style={{ left: `${pct(hi)}%`, right: 0 }} />
        {MINOR.map((v) => (
          <span key={v} className="gauge__minor" style={{ left: `${pct(v)}%` }} />
        ))}
        {hasT && <span className="gauge__tick" style={{ left: `${pct(t95)}%` }} />}
        <span className="gauge__tick" style={{ left: `${pct(0)}%` }} />
        {hasValue && (
          <span className={`gauge__marker gauge__marker--${verdict ?? 'none'}`} style={{ left: `${pct(logit)}%` }} />
        )}
      </div>

      <div className="gauge__labels">
        <span className="gauge__end gauge__end--min">{fmtLogit(GAUGE_MIN, 0)}</span>
        {hasT && (
          <span className={`gauge__tlabel is-${tAnchor}`} style={{ left: `${pct(t95)}%` }}>
            <b>t_95</b>
            <span>{fmtLogit(t95)}</span>
          </span>
        )}
        <span className={`gauge__tlabel is-${zAnchor}`} style={{ left: `${pct(0)}%` }}>
          <b>0.5</b>
          <span>logit 0</span>
        </span>
        <span className="gauge__end gauge__end--max">{fmtLogit(GAUGE_MAX, 0)}</span>
      </div>
    </div>
  )
}

export function GaugeLegend() {
  return (
    <ul className="gauge-legend">
      <li><span className="gauge-legend__sw gauge-legend__sw--real" />Real at both thresholds</li>
      <li><span className="gauge-legend__sw gauge-legend__sw--band" />Thresholds disagree</li>
      <li><span className="gauge-legend__sw gauge-legend__sw--fake" />AI-generated at both</li>
    </ul>
  )
}
