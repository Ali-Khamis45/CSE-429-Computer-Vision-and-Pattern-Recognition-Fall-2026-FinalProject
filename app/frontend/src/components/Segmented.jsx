// A two- or three-way switch: one pill, the chosen option filled. Works like radio buttons
// (arrow keys move the choice).
import './Segmented.css'

/** options: [{ id, label }]. label may be text or JSX. */
export function Segmented({ label, options, value, onChange }) {
  const index = Math.max(0, options.findIndex((o) => o.id === value))
  const step = (by) => onChange(options[(index + by + options.length) % options.length].id)
  return (
    <div
      className="seg"
      role="radiogroup"
      aria-label={label}
      style={{ '--n': options.length, '--i': index }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') step(1)
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') step(-1)
        else return
        e.preventDefault()
      }}
    >
      <span className="seg__thumb" aria-hidden="true" />
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          role="radio"
          aria-checked={o.id === value}
          tabIndex={o.id === value ? 0 : -1}
          className="seg__opt"
          onClick={() => onChange(o.id)}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}
