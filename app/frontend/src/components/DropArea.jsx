// Taking a file on a whole page: the "Choose an image" dialog and dropping a file anywhere.
// (Paste with Ctrl + V is handled in state/useImageInput.js.) Used by Detect and Compare.
import { useRef, useState } from 'react'
import { ACCEPT_ATTR, fileFromTransfer } from '../lib/files.js'

/**
 * takeFile(file) is called with the chosen or dropped file.
 * Returns: browse() opens the file dialog; dropProps go on the page element (give it the class
 * "droparea"); dragging is true while a file is held over it; `input` and `hint` are rendered
 * inside the page element.
 */
export function useDropArea(takeFile) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const dropProps = {
    onDragOver: (e) => {
      e.preventDefault()
      setDragging(true)
    },
    onDragLeave: (e) => {
      if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false)
    },
    onDrop: (e) => {
      e.preventDefault()
      setDragging(false)
      const file = fileFromTransfer(e.dataTransfer)
      if (file) takeFile(file)
    },
  }

  // .heic is accepted by the dialog on purpose, so the HEIC message can be shown.
  const input = (
    <input
      ref={inputRef}
      type="file"
      accept={`${ACCEPT_ATTR},.heic,.heif`}
      hidden
      onChange={(e) => {
        const file = e.target.files?.[0]
        e.target.value = ''
        if (file) takeFile(file)
      }}
    />
  )
  const hint = dragging ? <p className="droparea__hint">Drop it to check it</p> : null

  return { browse: () => inputRef.current?.click(), dragging, dropProps, input, hint }
}
