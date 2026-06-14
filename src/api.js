import { generateMockResult, ANALYTICS_DATA, MODELS_DATA } from './mockData.js'

// ─────────────────────────────────────────────────────────────────────────────
// Toggle: true  → runs entirely offline with realistic mock data
//         false → calls the real FastAPI backend on localhost:8000
// ─────────────────────────────────────────────────────────────────────────────
export const USE_MOCK = true

const API_BASE = '/api/v1'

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

  // ── Real backend ──────────────────────────────────────────────────────────
  const res = await fetch(`${API_BASE}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt }),
  })
  if (!res.ok) throw new Error(`Backend error ${res.status}`)
  const data = await res.json()
  onStep('complete', data)
  return data
}

export async function getAnalytics() {
  if (USE_MOCK) {
    await sleep(350)
    return ANALYTICS_DATA
  }
  const res = await fetch(`${API_BASE}/analytics`)
  if (!res.ok) throw new Error(`Backend error ${res.status}`)
  return res.json()
}

export function getModels() {
  return Promise.resolve(MODELS_DATA)
}
