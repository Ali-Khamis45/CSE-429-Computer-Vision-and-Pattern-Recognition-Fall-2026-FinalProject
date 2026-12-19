import { fileURLToPath } from 'node:url'
import path from 'node:path'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import { mockApi } from './mock/mockApi.js'

const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, '..', '..')

// When the backend is not running, the proxy would answer with an empty 500.
// Answer 502 instead, so the app can tell "backend down" from "backend error".
function backendDownAs502(proxy) {
  proxy.on('error', (_err, _req, res) => {
    if (res && 'writeHead' in res && !res.headersSent && !res.writableEnded) {
      res.writeHead(502, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ detail: 'Backend unreachable' }))
    }
  })
}

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, here, '')
  // The mock exists only in the dev server. A build always talks to the real backend.
  const useMock = command === 'serve' && env.VITE_USE_MOCK === 'true'
  const backend = env.BACKEND_URL || 'http://localhost:8000'
  const proxy = { '/api': { target: backend, changeOrigin: true, configure: backendDownAs502 } }

  return {
    root: here,
    plugins: [
      react(),
      useMock && mockApi({ repoRoot, scenario: env.MOCK_SCENARIO || 'ok' }),
    ].filter(Boolean),
    define: { __USE_MOCK__: JSON.stringify(useMock) },
    server: { port: 5173, strictPort: true, proxy: useMock ? undefined : proxy },
    preview: { port: 4173, strictPort: true, proxy },
    build: { outDir: path.join(here, 'dist'), emptyOutDir: true },
  }
})
