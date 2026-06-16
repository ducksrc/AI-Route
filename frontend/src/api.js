import { generateMockResult, ANALYTICS_DATA, MODELS_DATA } from './mockData.js'

// ─────────────────────────────────────────────────────────────────────────────
// Toggle: true  → runs entirely offline with realistic mock data
//         false → calls the real FastAPI backend on localhost:8000
// ─────────────────────────────────────────────────────────────────────────────
export const USE_MOCK = false

const API_BASE = '/api/v1'

// Fixed palette assigned to each model slice in the distribution chart.
const MODEL_COLORS = [
  '#10b981', '#34d399', '#f59e0b', '#fbbf24',
  '#ef4444', '#f87171', '#fca5a5', '#6366f1', '#a855f7',
]

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms))
}

/**
 * Full generate pipeline.
 * onStep(status, data) is called at each stage so the UI can animate.
 *
 * Status sequence:
 *   analyzing → routing → generating → evaluating → complete
 */
export async function generateResponse(prompt, onStep) {
  if (USE_MOCK) {
    const result = generateMockResult(prompt)

    onStep('analyzing', null)
    await sleep(1400)

    onStep('routing', { features: result.features })
    await sleep(850)

    onStep('generating', { features: result.features, decision: result.decision })
    await sleep(Math.min(result.response.latency_ms * 0.55, 1800))

    onStep('evaluating', {
      features: result.features,
      decision: result.decision,
      response: result.response,
    })
    await sleep(650)

    onStep('complete', result)
    return result
  }

  // ── Real backend (Server-Sent Events) ──────────────────────────────────────
  const res = await fetch(`${API_BASE}/generate/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt }),
  })
  if (!res.ok || !res.body) throw new Error(`Backend error ${res.status}`)

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalResult = null

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    // SSE frames are separated by a blank line.
    const frames = buffer.split('\n\n')
    buffer = frames.pop() // keep the (possibly partial) last frame

    for (const frame of frames) {
      const line = frame.split('\n').find(l => l.startsWith('data:'))
      if (!line) continue
      const payload = JSON.parse(line.slice(5).trim())

      if (payload.event === 'error') {
        throw new Error(payload.data?.message || 'Generation failed')
      }
      if (payload.event === 'complete') {
        finalResult = payload.data
      }
      onStep(payload.event, payload.data)
    }
  }

  if (!finalResult) throw new Error('Stream ended before completion')
  return finalResult
}

export async function getAnalytics() {
  if (USE_MOCK) {
    await sleep(350)
    return ANALYTICS_DATA
  }
  const res = await fetch(`${API_BASE}/analytics`)
  if (!res.ok) throw new Error(`Backend error ${res.status}`)
  const data = await res.json()

  // Assign chart colours client-side (the backend doesn't track presentation).
  if (Array.isArray(data.model_distribution)) {
    data.model_distribution = data.model_distribution.map((m, i) => ({
      ...m,
      color: m.color || MODEL_COLORS[i % MODEL_COLORS.length],
    }))
  }
  return data
}

export function getModels() {
  return Promise.resolve(MODELS_DATA)
}
