import { MESSAGES } from '../api/client.js'
import './ErrorBanner.css'

// One plain message per error kind, with an optional retry.
export function ErrorBanner({ error, onRetry, onDismiss, retryLabel = 'Try again' }) {
  if (!error) return null
  const message = error.kind ? error.message || MESSAGES[error.kind] : MESSAGES.server
  return (
    <div className="error-banner" role="alert">
      <span className="error-banner__icon" aria-hidden="true">!</span>
      <p className="error-banner__text">{message}</p>
      {onRetry && (
        <button type="button" className="btn btn--ghost error-banner__btn" onClick={onRetry}>
          {retryLabel}
        </button>
      )}
      {onDismiss && (
        <button type="button" className="error-banner__close" onClick={onDismiss} aria-label="Dismiss">
          ×
        </button>
      )}
    </div>
  )
}
