import { MessageSquare, Search, Zap, Bot, ShieldCheck, CheckCircle2 } from 'lucide-react'

// Status order — index maps to step
const STATUS_ORDER = ['idle', 'analyzing', 'routing', 'generating', 'evaluating', 'complete']

const STEPS = [
  { id: 'prompt',     icon: MessageSquare, label: 'Prompt',     sub: 'user input'        },
  { id: 'analyzing',  icon: Search,        label: 'Analyzer',   sub: 'complexity + risk' },
  { id: 'routing',    icon: Zap,           label: 'Router',     sub: 'weighted formula'  },
  { id: 'generating', icon: Bot,           label: 'LLM Model',  sub: 'inference'         },
  { id: 'evaluating', icon: ShieldCheck,   label: 'Confidence', sub: 'escalation check'  },
  { id: 'response',   icon: CheckCircle2,  label: 'Response',   sub: 'ready'             },
]

const ICON_COLOR = [
  'text-blue-400', 'text-purple-400', 'text-yellow-400',
  'text-cyan-400', 'text-orange-400', 'text-green-400',
]

function getStepStatus(stepIndex, currentStatus) {
  if (currentStatus === 'idle') return 'idle'
  const ci = STATUS_ORDER.indexOf(currentStatus) // 1-5

  if (stepIndex === 0) return 'complete'          // prompt node always complete once started
  if (currentStatus === 'complete') return 'complete' // all done
  if (stepIndex < ci)  return 'complete'
  if (stepIndex === ci) return 'active'
  return 'idle'
}

// ── Data overlay for each step ────────────────────────────────────────────────
function StepMeta({ stepIndex, status, data }) {
  if (status !== 'complete' || !data) return null

  if (stepIndex === 1 && data.features) {
    return (
      <div className="mt-2 space-y-0.5">
        <Row label="complexity" value={data.features.complexity} color="text-purple-400" />
        <Row label="risk"       value={data.features.risk}       color="text-purple-400" />
        <Row label="tokens"     value={data.features.estimated_tokens} color="text-slate-400" />
      </div>
    )
  }

  if (stepIndex === 2 && data.decision) {
    const tierColor = { small: 'text-green-400', medium: 'text-yellow-400', large: 'text-red-400' }
    return (
      <div className="mt-2 space-y-0.5">
        {/* <Row label="score" value={data.decision.routing_score} color="text-yellow-400" /> */}
        <Row label="tier"  value={data.decision.tier.toUpperCase()} color={tierColor[data.decision.tier]} />
      </div>
    )
  }

  if (stepIndex === 3 && data.decision) {
    return (
      <div className="mt-2 space-y-0.5">
        <div className="text-xs text-cyan-400 mono truncate">{data.decision.selected_model}</div>
        <div className="text-xs text-slate-500">{data.decision.provider}</div>
      </div>
    )
  }

  if (stepIndex === 4 && data.response) {
    const confColor = data.response.confidence >= 70 ? 'text-green-400' : 'text-red-400'
    return (
      <div className="mt-2 space-y-0.5">
        {/* <Row label="confidence" value={`${data.response.confidence.toFixed(1)}%`} color={confColor} /> */}
        <Row label="escalated"  value={data.response.escalated ? 'yes ⚠' : 'no ✓'}
          color={data.response.escalated ? 'text-red-400' : 'text-green-400'} />
      </div>
    )
  }

  return null
}

function Row({ label, value, color }) {
  return (
    <div className="flex justify-between text-xs gap-2">
      <span className="text-slate-600">{label}</span>
      <span className={`mono font-medium ${color}`}>{value}</span>
    </div>
  )
}

// ── Connector between step nodes ──────────────────────────────────────────────
function Connector({ fromIndex, currentStatus }) {
  const ci = STATUS_ORDER.indexOf(currentStatus)
  const cls =
    currentStatus === 'idle' || fromIndex >= ci - 1 && currentStatus !== 'complete'
      ? fromIndex < ci - 1 ? 'connector-complete'
        : fromIndex === ci - 1 ? 'connector-active'
        : 'connector-idle'
      : fromIndex < ci - 1 ? 'connector-complete'
        : fromIndex === ci - 1 ? 'connector-active'
        : 'connector-idle'

  // simpler logic
  let state = 'idle'
  if (currentStatus !== 'idle') {
    if (currentStatus === 'complete') state = 'complete'
    else if (fromIndex < ci - 1) state = 'complete'
    else if (fromIndex === ci - 1) state = 'active'
  }

  return (
    <div className="flex items-center self-center flex-shrink-0 mx-0.5">
      <div className={`h-0.5 w-5 rounded connector-${state}`}></div>
      <div
        className="w-0 h-0"
        style={{
          borderTop:    '4px solid transparent',
          borderBottom: '4px solid transparent',
          borderLeft:   `5px solid ${state === 'complete' ? 'rgba(16,185,129,0.6)' : state === 'active' ? '#3b82f6' : '#1a2d4a'}`,
        }}
      ></div>
    </div>
  )
}

// ── Main component ────────────────────────────────────────────────────────────
export default function RoutingVisualizer({ status, data }) {
  if (status === 'idle') return null

  return (
    <div className="card p-4 mt-4 fade-in">
      <div className="text-xs text-slate-500 font-medium uppercase tracking-widest mb-4">
        Routing Pipeline
      </div>

      <div className="flex items-start overflow-x-auto pb-1 gap-0">
        {STEPS.map((step, i) => {
          const Icon       = step.icon
          const stepStatus = getStepStatus(i, status)
          const isActive   = stepStatus === 'active'
          const isDone     = stepStatus === 'complete'
          const isIdle     = stepStatus === 'idle'

          return (
            <div key={step.id} className="flex items-start">
              {/* Step card */}
              <div
                className={`flex-shrink-0 w-28 p-2.5 rounded-xl border transition-all duration-500 ${
                  isActive ? 'step-active bg-blue-500/5'
                  : isDone  ? 'step-complete bg-green-500/5'
                  : 'step-idle'
                }`}
                style={{ background: isActive ? 'rgba(59,130,246,0.07)' : isDone ? 'rgba(16,185,129,0.05)' : '#0c1425' }}
              >
                {/* Icon row */}
                <div className="flex items-center gap-1.5">
                  {isActive ? (
                    <div className="flex gap-0.5 flex-shrink-0">
                      <span className="dot w-1 h-1 rounded-full bg-blue-400"></span>
                      <span className="dot w-1 h-1 rounded-full bg-blue-400"></span>
                      <span className="dot w-1 h-1 rounded-full bg-blue-400"></span>
                    </div>
                  ) : isDone ? (
                    <CheckCircle2 size={13} className="text-green-400 flex-shrink-0" />
                  ) : (
                    <Icon size={13} className={`${ICON_COLOR[i]} flex-shrink-0`} />
                  )}
                  <span className="text-xs font-medium text-slate-200 truncate">{step.label}</span>
                </div>

                {/* Sub-label */}
                {!isIdle && (
                  <div className="text-xs text-slate-600 mt-0.5 ml-4">{step.sub}</div>
                )}

                {/* Data overlay */}
                <StepMeta stepIndex={i} status={stepStatus} data={data} />
              </div>

              {/* Connector */}
              {i < STEPS.length - 1 && (
                <Connector fromIndex={i} currentStatus={status} />
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
