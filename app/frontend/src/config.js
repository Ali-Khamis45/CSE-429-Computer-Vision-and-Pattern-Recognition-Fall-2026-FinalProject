/* global __USE_MOCK__ */
// True only in the dev server with VITE_USE_MOCK=true (set in vite.config.js).
export const USE_MOCK = __USE_MOCK__

export const MAX_UPLOAD_MB = 20
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp']
export const ACCEPTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']

export const HEALTH_POLL_MS = 10_000
// Poll faster while the backend is down, so the page recovers soon after a restart.
export const HEALTH_POLL_DOWN_MS = 3_000
export const HEALTH_TIMEOUT_MS = 4_000
// Expected heatmap time when /api/about has no heatmap.seconds_per_image (measured on the server).
export const HEATMAP_FALLBACK_MS = 2_400

// Logit axis of every gauge. Values outside are drawn at the edge with their exact value.
export const GAUGE_MIN = -15
export const GAUGE_MAX = 15

export const DEMO_MODELS = ['A', 'B', 'C']
