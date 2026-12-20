// The few line icons of the app. All drawn the same way: 24 x 24 box, 1.5 stroke, round ends.
function Icon({ children, ...rest }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="24"
      height="24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {children}
    </svg>
  )
}

// Camera aperture: a circle and six blades. Each blade runs from a corner of the inner hexagon
// to the rim.
const BLADES = Array.from({ length: 6 }, (_, k) => {
  const a = ((-60 + 60 * k) * Math.PI) / 180
  const b = a + (96.4 * Math.PI) / 180
  const p = (r, t) => [12 + r * Math.cos(t), 12 + r * Math.sin(t)].map((v) => v.toFixed(2))
  const [x1, y1] = p(4.25, a)
  const [x2, y2] = p(9.25, b)
  return { x1, y1, x2, y2 }
})

export const IconDetect = (p) => (
  <Icon {...p}>
    <circle cx="12" cy="12" r="9.25" />
    {BLADES.map((b, i) => (
      <line key={i} {...b} />
    ))}
  </Icon>
)

export const IconCompare = (p) => (
  <Icon {...p}>
    <rect x="3.75" y="4.5" width="6.75" height="15" rx="1" />
    <rect x="13.5" y="4.5" width="6.75" height="15" rx="1" />
  </Icon>
)

export const IconResults = (p) => (
  <Icon {...p}>
    <path d="M5.5 19.5v-5M12 19.5v-13M18.5 19.5v-9" />
  </Icon>
)

export const IconBook = (p) => (
  <Icon {...p}>
    <path d="M12 6.75C10 5.4 7.4 4.9 3.75 4.9v12.9c3.65 0 6.25.5 8.25 1.85 2-1.35 4.6-1.85 8.25-1.85V4.9c-3.65 0-6.25.5-8.25 1.85zM12 6.75v12.9" />
  </Icon>
)

export const IconGrid = (p) => (
  <Icon {...p}>
    <rect x="4" y="4" width="6.5" height="6.5" rx="1" />
    <rect x="13.5" y="4" width="6.5" height="6.5" rx="1" />
    <rect x="4" y="13.5" width="6.5" height="6.5" rx="1" />
    <rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1" />
  </Icon>
)

export const IconUpload = (p) => (
  <Icon {...p}>
    <path d="M12 15.5v-11M7.5 9 12 4.5 16.5 9M4.5 14.5v4a1 1 0 0 0 1 1h13a1 1 0 0 0 1-1v-4" />
  </Icon>
)

export const IconArrow = (p) => (
  <Icon {...p}>
    <path d="M7 17 17 7M8.75 7H17v8.25" />
  </Icon>
)
