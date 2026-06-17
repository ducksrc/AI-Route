import { generateMockResult, ANALYTICS_DATA, MODELS_DATA } from './mockData.js'

// ─────────────────────────────────────────────────────────────────────────────
// Toggle: true  → runs entirely offline with realistic mock data
//         false → calls the real FastAPI backend on localhost:8000
// ─────────────────────────────────────────────────────────────────────────────
export const USE_MOCK = false

const API_BASE = '/api/v1'

// ── Conversation session ──────────────────────────────────────────────────────
// A stable per-browser id so the backend can thread multi-turn context. Persists
// across reloads; call resetSession() to start a fresh conversation.
const SESSION_KEY = 'airoute_session_id'

function newId() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) return crypto.randomUUID()
  return 'sess-' + Math.random().toString(36).slice(2) + Date.now().toString(36)
}

export function getSessionId() {
  let id = null
  try { id = localStorage.getItem(SESSION_KEY) } catch { /* storage unavailable */ }
  if (!id) {
    id = newId()
    try { localStorage.setItem(SESSION_KEY, id) } catch { /* ignore */ }
  }
  return id
}

export function resetSession() {
  const id = newId()
  try { localStorage.setItem(SESSION_KEY, id) } catch { /* ignore */ }
  return id
}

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
    body: JSON.stringify({ prompt, session_id: getSessionId() }),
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
      // Show the friendly provider label (e.g. "github" → "GitHub Models").
      if (payload.data?.decision?.provider) {
        payload.data.decision.provider =
          PROVIDER_LABELS[payload.data.decision.provider] || payload.data.decision.provider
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

// Maps backend provider codes → display labels used by the Models page.
const PROVIDER_LABELS = {
  github: 'GitHub Models',
  openai: 'GitHub Models',
  anthropic: 'Anthropic',
  gemini: 'Google',
  ollama: 'Ollama (Local)',
  mistral: 'Ollama (Local)',
}

// Friendly display names for known model ids (falls back to the raw id).
const MODEL_DISPLAY_NAMES = {
  'gpt-4o': 'GPT-4o',
  'gpt-4o-mini': 'GPT-4o mini',
  'Mistral-Nemo': 'Mistral Nemo',
  'meta-llama-3-3-70b': 'Llama 3.3 70B',
  'claude-sonnet-4-6': 'Claude Sonnet 4.6',
  'claude-opus-4-1': 'Claude Opus 4.1',
  'llama3': 'Llama 3',
  'mistral': 'Mistral 7B',
}

function formatContextWindow(tokens) {
  if (!tokens) return '—'
  if (tokens >= 1_000_000) return `${Math.round(tokens / 1_000_000)}M`
  if (tokens >= 1_000) return `${Math.round(tokens / 1_000)}K`
  return `${tokens}`
}

export async function getModels() {
  if (USE_MOCK) {
    await sleep(200)
    return MODELS_DATA
  }
  const res = await fetch(`${API_BASE}/models`)
  if (!res.ok) throw new Error(`Backend error ${res.status}`)
  const data = await res.json()

  return (data.models || []).map(m => ({
    name: m.name,
    display: MODEL_DISPLAY_NAMES[m.name] || m.name,
    provider: PROVIDER_LABELS[m.provider] || m.provider,
    tier: m.tier,
    cost_per_1k: m.cost_per_1k_tokens,
    avg_latency_ms: m.avg_latency_ms,
    success_rate: m.success_rate,
    max_context: formatContextWindow(m.max_context_tokens),
    task_types: m.task_types || [],
  }))
}
