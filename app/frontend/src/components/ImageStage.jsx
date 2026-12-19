// Shows the current image as large as it fits, and takes a new one by drop or click.
// The image frame is measured, so an overlay can be drawn in exact image coordinates:
// overlay(frame) gets {w, h} in screen pixels of the displayed image.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { MESSAGES } from '../api/client.js'
import { ACCEPT_ATTR, fileFromTransfer } from '../lib/files.js'
import { MAX_UPLOAD_MB } from '../config.js'
import { useHealth, useOnReconnect } from '../state/health.jsx'
import './ImageStage.css'

function fit(natural, box) {
  const scale = Math.min(box.w / natural.w, box.h / natural.h)
  return { w: Math.floor(natural.w * scale), h: Math.floor(natural.h * scale) }
}

export function ImageStage({ selection, onFile, overlay, busy }) {
  const stageRef = useRef(null)
  const inputRef = useRef(null)
  const [box, setBox] = useState(null)
  const [natural, setNatural] = useState(null)
  const [broken, setBroken] = useState(false)
  const [reload, setReload] = useState(0)
  const [dragging, setDragging] = useState(false)
  const { recheck } = useHealth()
  // A gallery image comes from the backend, so if it does not load the backend is the likely
  // cause (an upload is shown from memory and never needs it).
  const fromBackend = selection?.kind === 'gallery'

  // Load the gallery image again once the backend answers again.
  useOnReconnect(() => {
    if (broken && fromBackend) {
      setBroken(false)
      setNatural(null)
      setReload((n) => n + 1)
    }
  })

  useLayoutEffect(() => {
    const el = stageRef.current
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setBox({ w: width, h: height })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    setNatural(null)
    setBroken(false)
  }, [selection?.url])

  const browse = () => inputRef.current?.click()
  const frame = natural && box ? fit(natural, box) : null

  const onDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const file = fileFromTransfer(e.dataTransfer)
    if (file) onFile(file)
  }

  return (
    <div
      ref={stageRef}
      className={`stage ${dragging ? 'is-dragging' : ''} ${selection ? 'has-image' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false)
      }}
      onDrop={onDrop}
    >
      {selection ? (
        <div className="stage__frame" style={frame ? { width: frame.w, height: frame.h } : { visibility: 'hidden' }}>
          {broken ? (
            <div className="stage__broken" role="status">
              {fromBackend ? MESSAGES.offline : "This browser can't display the image. The models can still read it."}
            </div>
          ) : (
            <img
              key={`${selection.url}#${reload}`}
              src={reload ? `${selection.url}${selection.url.includes('?') ? '&' : '?'}reload=${reload}` : selection.url}
              alt={selection.kind === 'gallery' ? `Gallery image ${selection.item.id}` : `Uploaded image ${selection.name}`}
              onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
              onError={() => {
                setBroken(true)
                setNatural({ w: 4, h: 3 })
                if (fromBackend) recheck()
              }}
              draggable={false}
            />
          )}
          {frame && !broken && overlay?.(frame)}
          {busy && <div className="stage__scan" aria-hidden="true" />}
        </div>
      ) : (
        <button type="button" className="stage__empty" onClick={browse}>
          <span className="stage__icon" aria-hidden="true">
            <svg viewBox="0 0 48 48" width="48" height="48" fill="none" stroke="currentColor" strokeWidth="2.5">
              <path d="M24 32V10M14 20l10-10 10 10M8 30v8h32v-8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <span className="stage__title">Drop an image here</span>
          <span className="stage__hint">
            or <u>click to browse</u>, paste with <kbd>Ctrl</kbd>+<kbd>V</kbd>, or pick one from the gallery
          </span>
          <span className="stage__formats micro">JPEG · PNG · WebP · BMP · up to {MAX_UPLOAD_MB} MB</span>
        </button>
      )}

      {selection && (
        <button type="button" className="btn btn--ghost stage__replace" onClick={browse}>
          New image
        </button>
      )}
      {dragging && <div className="stage__drop-hint">Drop to measure</div>}

      <input
        ref={inputRef}
        type="file"
        accept={`${ACCEPT_ATTR},.heic,.heif`}
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0]
          e.target.value = ''
          if (file) onFile(file)
        }}
      />
    </div>
  )
}
