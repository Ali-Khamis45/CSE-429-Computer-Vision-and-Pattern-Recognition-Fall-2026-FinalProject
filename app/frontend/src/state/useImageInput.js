// Taking a new image: file checks, gallery picks, paste anywhere on the page, and no
// accidental "open the dropped file" outside the drop zone. Used by Detect and Compare.
import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/client.js'
import { fileFromTransfer, validateFile } from '../lib/files.js'
import { fromFile, fromGallery, useSelection } from './selection.jsx'

export function useImageInput() {
  const { setSelection } = useSelection()
  const [inputError, setInputError] = useState(null)

  const takeFile = useCallback(
    (file) => {
      const err = validateFile(file)
      if (err) {
        setInputError(err)
        return
      }
      setInputError(null)
      setSelection(fromFile(file))
    },
    [setSelection],
  )

  const pick = useCallback(
    (item) => {
      setInputError(null)
      setSelection(fromGallery(item))
    },
    [setSelection],
  )

  useEffect(() => {
    const onPaste = (e) => {
      if (e.target.closest?.('input, textarea, [contenteditable="true"]')) return
      const file = fileFromTransfer(e.clipboardData)
      if (file) {
        e.preventDefault()
        takeFile(file)
      }
    }
    const block = (e) => e.preventDefault()
    window.addEventListener('paste', onPaste)
    window.addEventListener('dragover', block)
    window.addEventListener('drop', block)
    return () => {
      window.removeEventListener('paste', onPaste)
      window.removeEventListener('dragover', block)
      window.removeEventListener('drop', block)
    }
  }, [takeFile])

  const clearInputError = useCallback(() => setInputError(null), [])
  return { takeFile, pick, inputError, clearInputError }
}

/** Query part of the hash: "#/compare?img=adm-01&hm=1" -> {img: "adm-01", hm: "1"} */
export function hashQuery() {
  return Object.fromEntries(new URLSearchParams(window.location.hash.split('?')[1] ?? ''))
}

/** Deep link ?img=<gallery id>: on first visit, open that gallery image unless one is already open. */
export function useGalleryDeepLink(pick) {
  const { selection } = useSelection()
  useEffect(() => {
    const id = hashQuery().img
    if (!id || selection?.item?.id === id) return undefined
    const ctrl = new AbortController()
    api
      .gallery({ signal: ctrl.signal })
      .then((items) => {
        const item = Array.isArray(items) && items.find((i) => i.id === id)
        if (item) pick(item)
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
}
