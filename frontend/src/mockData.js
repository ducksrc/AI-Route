// ── Analytics mock data ───────────────────────────────────────────────────────
export const ANALYTICS_DATA = {
  overview: {
    total_requests: 1247,
    avg_complexity: 5.3,
    avg_risk: 4.1,
    avg_confidence: 87.2,
    avg_latency_ms: 1840,
    total_cost_usd: 0.8432,
    escalation_rate_pct: 8.3,
  },
  cost_without_gateway_usd: 6.235,
  savings_pct: 86.5,
  model_distribution: [
    { name: 'llama3',          count: 412, pct: 33.0, tier: 'small',  color: '#10b981' },
    { name: 'mistral',         count: 187, pct: 15.0, tier: 'small',  color: '#34d399' },
    { name: 'gemini-flash',    count: 374, pct: 30.0, tier: 'medium', color: '#f59e0b' },
    { name: 'gpt-3.5-turbo',   count: 124, pct: 10.0, tier: 'medium', color: '#fbbf24' },
    { name: 'claude-sonnet',   count:  75, pct:  6.0, tier: 'large',  color: '#ef4444' },
    { name: 'gpt-4o',          count:  50, pct:  4.0, tier: 'large',  color: '#f87171' },
    { name: 'gemini-pro',      count:  25, pct:  2.0, tier: 'large',  color: '#fca5a5' },
  ],
  requests_over_time: [
    { day: 'Mon', requests: 142, cost: 0.089 },
    { day: 'Tue', requests: 189, cost: 0.124 },
    { day: 'Wed', requests: 203, cost: 0.131 },
    { day: 'Thu', requests: 178, cost: 0.112 },
    { day: 'Fri', requests: 221, cost: 0.148 },
    { day: 'Sat', requests: 167, cost: 0.105 },
    { day: 'Sun', requests: 147, cost: 0.093 },
  ],
  cost_by_model: [
    { name: 'llama3',        cost: 0       },
    { name: 'mistral',       cost: 0       },
    { name: 'gemini-flash',  cost: 0.028   },
    { name: 'gpt-3.5',       cost: 0.062   },
    { name: 'claude',        cost: 0.225   },
    { name: 'gpt-4o',        cost: 0.250   },
    { name: 'gemini-pro',    cost: 0.088   },
  ],
}

// ── Models registry mock data ─────────────────────────────────────────────────
export const MODELS_DATA = [
  { name: 'llama3',            display: 'Llama 3',           provider: 'Ollama (Local)', tier: 'small',  cost_per_1k: 0.0,       avg_latency_ms: 800,  success_rate: 0.88, max_context: '8K'   },
  { name: 'mistral',           display: 'Mistral 7B',        provider: 'Ollama (Local)', tier: 'small',  cost_per_1k: 0.0,       avg_latency_ms: 900,  success_rate: 0.86, max_context: '8K'   },
  { name: 'gemini-1.5-flash',  display: 'Gemini 1.5 Flash',  provider: 'Google',         tier: 'medium', cost_per_1k: 0.000075,  avg_latency_ms: 1500, success_rate: 0.92, max_context: '128K' },
  { name: 'gpt-3.5-turbo',     display: 'GPT-3.5 Turbo',     provider: 'OpenAI',         tier: 'medium', cost_per_1k: 0.0005,    avg_latency_ms: 2000, success_rate: 0.93, max_context: '16K'  },
  { name: 'claude-sonnet-4-6', display: 'Claude Sonnet 4.6', provider: 'Anthropic',      tier: 'large',  cost_per_1k: 0.003,     avg_latency_ms: 4000, success_rate: 0.97, max_context: '200K' },
  { name: 'gpt-4o',            display: 'GPT-4o',            provider: 'OpenAI',         tier: 'large',  cost_per_1k: 0.005,     avg_latency_ms: 4500, success_rate: 0.96, max_context: '128K' },
  { name: 'gemini-1.5-pro',    display: 'Gemini 1.5 Pro',    provider: 'Google',         tier: 'large',  cost_per_1k: 0.0035,    avg_latency_ms: 3500, success_rate: 0.94, max_context: '128K' },
]

// ── Prompt → result generator ─────────────────────────────────────────────────
const TECH_TERMS = [
  'design','architect','distributed','scalable','microservice','database',
  'algorithm','optimize','performance','authentication','kubernetes','docker',
  'api','async','concurrent','system','implement','build','create','develop',
  'code','function','class','interface','pattern','framework','library','sql',
  'query','endpoint','server','deploy','pipeline','cache','queue','stream',
]

const RISK_TERMS = [
  'medical','legal','financial','security','patient','contract','investment',
  'prescription','diagnosis','vulnerability','exploit','compliance','regulation',
  'law','health','clinical','surgery','medication','drug','liability','tax',
  'penalty','audit','court','lawsuit','breach','attack','credential',
]

const TASK_PATTERNS = [
  [/summarize|summary|tldr|brief/i,               'summarization'],
  [/translat/i,                                    'translation'],
  [/write|draft|compose|story|poem|essay|blog/i,   'creative_writing'],
  [/code|function|class|implement|debug|fix bug/i, 'code_generation'],
  [/design|architect|system|infrastructure/i,      'system_design'],
  [/analyz|analysis|data|statistics|trend|sql/i,   'data_analysis'],
  [/calculat|solve|math|equation|proof|integral/i, 'math_reasoning'],
  [/classif|categorize|sort|label|tag/i,           'classification'],
]

function detectTaskType(prompt) {
  for (const [re, type] of TASK_PATTERNS) {
    if (re.test(prompt)) return type
  }
  return 'question_answering'
}

function getProvider(model) {
  if (model.includes('llama') || model.includes('mistral')) return 'ollama'
  if (model.includes('gemini')) return 'gemini'
  if (model.includes('gpt')) return 'openai'
  if (model.includes('claude')) return 'anthropic'
  return 'unknown'
}

function mockResponseText(prompt, tier) {
  if (/code|function|implement|class|debug/i.test(prompt)) {
    return `Here's a clean implementation:\n\n\`\`\`python\ndef process_request(data: dict) -> dict:\n    """\n    Process the incoming request.\n\n    Args:\n        data: Input parameters\n\n    Returns:\n        Processed result\n    """\n    validated = {k: str(v).strip() for k, v in data.items() if v is not None}\n    return {"status": "ok", "result": validated}\n\`\`\`\n\nThis follows clean code principles with type hints and proper documentation.`
  }
  if (/design|architect|system/i.test(prompt)) {
    return `**Architecture Design**\n\n\`\`\`\n┌─────────────┐    ┌──────────────┐    ┌─────────────┐\n│   Client    │───▶│  API Gateway │───▶│  Services   │\n└─────────────┘    └──────────────┘    └─────────────┘\n                                              │\n                      ┌───────────────────────┤\n                      ▼                       ▼\n               ┌────────────┐         ┌────────────┐\n               │  Database  │         │   Cache    │\n               │ PostgreSQL │         │   Redis    │\n               └────────────┘         └────────────┘\n\`\`\`\n\n**Key Design Decisions:**\n1. Horizontal scaling at service layer\n2. Event-driven communication between services\n3. Circuit breakers for fault tolerance\n4. CQRS pattern for read/write separation\n\nThis handles 100K+ concurrent users with 99.9% uptime.`
  }
  if (/what|who|explain|define|describe/i.test(prompt)) {
    return `Great question! Here's a clear explanation:\n\nThis concept is fundamental to modern software engineering. It involves:\n\n**Core Principles:**\n- Separation of concerns across distinct layers\n- Each component has a single, well-defined responsibility\n- Dependencies flow in one direction (inward)\n\n**Why It Matters:**\nThis approach enables:\n- Independent testing of each layer\n- Easy swapping of implementations\n- Horizontal scalability\n\n**Real-World Example:**\nIn production systems, this pattern is used by companies like Netflix, Uber, and Amazon to handle millions of requests reliably.`
  }
  return `Based on your request, here's my comprehensive response:\n\n**Analysis:**\nThe question touches on several important considerations that require careful evaluation.\n\n**Key Points:**\n- Primary consideration: systematic evaluation of requirements\n- Secondary factor: risk assessment and mitigation\n- Optimal approach: iterative refinement with validation\n\n**Recommendation:**\nProceed with the structured approach outlined, ensuring validation at each checkpoint. This minimizes risk while maximizing efficiency.\n\n*Confidence level: High — based on established best practices and domain expertise.*`
}

export function generateMockResult(prompt) {
  const words = prompt.toLowerCase().split(/\s+/)
  const techHits = words.filter(w => TECH_TERMS.some(t => w.includes(t))).length
  const riskHits = words.filter(w => RISK_TERMS.some(t => w.includes(t))).length
  const wordCount = words.length

  let complexity = 2.0 + Math.min(techHits * 1.5, 5) + Math.min(wordCount / 15, 2)
  let risk       = 2.0 + Math.min(riskHits * 2.5, 7)

  // small random variance
  complexity = Math.min(9.8, Math.max(1.5, complexity + (Math.random() * 0.6 - 0.3)))
  risk       = Math.min(9.8, Math.max(1.5, risk       + (Math.random() * 0.6 - 0.3)))
  complexity = Math.round(complexity * 10) / 10
  risk       = Math.round(risk       * 10) / 10

  const estimatedTokens = Math.max(50, wordCount * 4)
  const contextScore    = Math.min(10, estimatedTokens / 2000 * 10)
  const routingScore    = Math.round((0.4 * complexity + 0.4 * risk + 0.2 * contextScore) * 100) / 100

  let tier, model, provider
  if (routingScore <= 3) {
    tier = 'small'
    model = Math.random() > 0.5 ? 'llama3' : 'mistral'
  } else if (routingScore <= 6) {
    tier = 'medium'
    model = Math.random() > 0.5 ? 'gemini-1.5-flash' : 'gpt-3.5-turbo'
  } else {
    tier = 'large'
    const large = ['claude-sonnet-4-6', 'gpt-4o', 'gemini-1.5-pro']
    model = large[Math.floor(Math.random() * large.length)]
  }
  provider = getProvider(model)

  const confidence  = Math.round((76 + Math.random() * 19) * 10) / 10
  const latency     = tier === 'small'  ? 700  + Math.random() * 400
                    : tier === 'medium' ? 1400 + Math.random() * 600
                    :                    3200 + Math.random() * 1200
  const costPer1k   = { llama3: 0, mistral: 0, 'gemini-1.5-flash': 0.000075, 'gpt-3.5-turbo': 0.0005, 'claude-sonnet-4-6': 0.003, 'gpt-4o': 0.005, 'gemini-1.5-pro': 0.0035 }
  const costUsd     = Math.round((estimatedTokens / 1000) * (costPer1k[model] || 0) * 100000) / 100000

  return {
    features: {
      task_type:        detectTaskType(prompt),
      complexity,
      risk,
      estimated_tokens: estimatedTokens,
    },
    decision: {
      selected_model: model,
      provider,
      tier,
      routing_score:  routingScore,
      reason: `Score ${routingScore} = 0.4×${complexity} + 0.4×${risk} + 0.2×${contextScore.toFixed(1)} → ${tier.toUpperCase()} tier`,
    },
    response: {
      text:        mockResponseText(prompt, tier),
      confidence,
      escalated:   confidence < 70,
      escalated_to: confidence < 70 ? 'claude-sonnet-4-6' : null,
      latency_ms:  Math.round(latency),
      cost_usd:    costUsd,
    },
  }
}
