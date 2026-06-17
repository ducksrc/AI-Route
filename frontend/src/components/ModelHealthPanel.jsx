import { useEffect, useState } from 'react'
import { CheckCircle2, DollarSign, Clock, TrendingUp, Cpu, Wifi } from 'lucide-react'
import { getModels } from '../api'

const TIER_CFG = {
  small:  { badge: 'tier-small',  label: 'SMALL',  desc: 'Score 0 – 3', note: 'Free · Local'    },
  medium: { badge: 'tier-medium', label: 'MEDIUM', desc: 'Score 3 – 6', note: 'Cheap Cloud'     },
  large:  { badge: 'tier-large',  label: 'LARGE',  desc: 'Score 6 – 10',note: 'Premium Quality' },
}

const PROVIDER_COLOR = {
  'Ollama (Local)': 'text-green-400',
  'Google':         'text-blue-400',
  'OpenAI':         'text-emerald-400',
  'Anthropic':      'text-purple-400',
}

function Bar({ pct, color }) {
  return (
    <div className="progress-bar mt-1">
      <div className="progress-fill" style={{ width: `${pct}%`, background: color }} />
    </div>
  )
}

function ModelCard({ model }) {
  const tier     = TIER_CFG[model.tier]
  const pColor   = PROVIDER_COLOR[model.provider] || 'text-slate-400'
  const succPct  = Math.round(model.success_rate * 100)
  const latPct   = Math.min(100, (model.avg_latency_ms / 5000) * 100)
  const isFree   = model.cost_per_1k === 0

  return (
    <div
      className="card p-4 transition-all duration-200 hover:border-gw-500 group"
      style={{ cursor: 'default' }}
    >
      {/* Header */}
      <div className="flex items-start justify-between mb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse flex-shrink-0"></span>
            <span className="font-semibold text-slate-200 text-sm">{model.display}</span>
          </div>
          <div className={`text-xs mt-0.5 ${pColor}`}>{model.provider}</div>
        </div>
        <span className={`text-xs px-2 py-0.5 rounded-lg font-bold flex-shrink-0 ${tier.badge}`}>
          {tier.label}
        </span>
      </div>

      {/* Stats */}
      <div className="space-y-2.5">

        {/* Cost */}
        <div className="flex justify-between text-xs">
          <span className="text-slate-600 flex items-center gap-1"><DollarSign size={10} />Cost / 1K tokens</span>
          <span className={isFree ? 'text-green-400 font-bold' : 'text-slate-300'}>
            {isFree ? 'FREE' : `$${model.cost_per_1k.toFixed(6)}`}
          </span>
        </div>

        {/* Latency */}
        <div>
          <div className="flex justify-between text-xs">
            <span className="text-slate-600 flex items-center gap-1"><Clock size={10} />Avg Latency</span>
            <span className="text-slate-300">{model.avg_latency_ms} ms</span>
          </div>
          <Bar pct={latPct} color="rgba(59,130,246,0.6)" />
        </div>

        {/* Success rate */}
        <div>
          <div className="flex justify-between text-xs">
            <span className="text-slate-600 flex items-center gap-1"><TrendingUp size={10} />Success Rate</span>
            <span className={`mono font-semibold ${succPct >= 90 ? 'text-green-400' : 'text-yellow-400'}`}>
              {succPct}%
            </span>
          </div>
          <Bar pct={succPct} color={succPct >= 90 ? '#10b981' : '#f59e0b'} />
        </div>

        {/* Context window */}
        <div className="flex justify-between text-xs pt-1.5" style={{ borderTop: '1px solid #1a2d4a' }}>
          <span className="text-slate-600 flex items-center gap-1"><Cpu size={10} />Context Window</span>
          <span className="text-slate-400">{model.max_context}</span>
        </div>
      </div>

      {/* Task types */}
      {model.task_types?.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1">
          {model.task_types.map(t => (
            <span
              key={t}
              className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800/60 text-slate-400 border border-slate-700"
            >
              {t.replace(/_/g, ' ')}
            </span>
          ))}
        </div>
      )}

      {/* Footer */}
      <div className="mt-3 flex items-center gap-1.5 text-xs text-green-400">
        <CheckCircle2 size={11} />
        Online · Ready
      </div>
    </div>
  )
}

export default function ModelHealthPanel() {
  const [models, setModels] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    getModels()
      .then(d => { setModels(d); setLoading(false) })
      .catch(() => { setModels([]); setLoading(false) })
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-slate-500 text-sm">Loading models…</div>
      </div>
    )
  }

  const byTier = tier => models.filter(m => m.tier === tier)

  return (
    <div className="p-6 grid-bg min-h-full">
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-white">
          Model <span className="neon-cyan">Registry</span>
        </h1>
        <p className="text-slate-500 text-sm mt-1">{models.length} models across 3 tiers — all online</p>
      </div>

      {/* Tier summary */}
      <div className="grid grid-cols-3 gap-4 mb-6">
        {[
          { tier: 'small',  models: byTier('small'),  style: { background: 'rgba(16,185,129,0.06)', border: '1px solid rgba(16,185,129,0.25)' }, color: 'text-green-400'  },
          { tier: 'medium', models: byTier('medium'), style: { background: 'rgba(245,158,11,0.06)',  border: '1px solid rgba(245,158,11,0.25)'  }, color: 'text-yellow-400' },
          { tier: 'large',  models: byTier('large'),  style: { background: 'rgba(239,68,68,0.06)',   border: '1px solid rgba(239,68,68,0.25)'   }, color: 'text-red-400'    },
        ].map(({ tier, models: ms, style, color }) => {
          const cfg = TIER_CFG[tier]
          return (
            <div key={tier} className="rounded-xl p-3" style={style}>
              <div className={`text-xs font-bold uppercase tracking-wider ${color}`}>{cfg.label}</div>
              <div className={`text-3xl font-black ${color} mt-1`}>{ms.length}</div>
              <div className="text-xs text-slate-600 mt-0.5">{cfg.desc}</div>
              <div className="text-xs text-slate-500 mt-0.5">{cfg.note}</div>
            </div>
          )
        })}
      </div>

      {/* Routing score bar */}
      <div className="card p-4 mb-6">
        <div className="text-xs text-slate-500 font-medium uppercase tracking-widest mb-3">Routing Score → Tier</div>
        <div className="flex rounded-xl overflow-hidden text-center text-xs">
          <div className="flex-1 py-2.5" style={{ background: 'rgba(16,185,129,0.12)', border: '1px solid rgba(16,185,129,0.25)', borderRight: 'none' }}>
            <div className="font-bold text-green-400">SMALL</div>
            <div className="text-slate-500 mt-0.5">0 – 3</div>
          </div>
          <div className="flex-1 py-2.5" style={{ background: 'rgba(245,158,11,0.12)', border: '1px solid rgba(245,158,11,0.25)', borderRight: 'none' }}>
            <div className="font-bold text-yellow-400">MEDIUM</div>
            <div className="text-slate-500 mt-0.5">3 – 6</div>
          </div>
          <div className="flex-1 py-2.5" style={{ background: 'rgba(239,68,68,0.12)', border: '1px solid rgba(239,68,68,0.25)' }}>
            <div className="font-bold text-red-400">LARGE</div>
            <div className="text-slate-500 mt-0.5">6 – 10</div>
          </div>
        </div>
        <div className="text-xs text-slate-600 text-center mt-2">
          Score = 0.4 × Complexity + 0.4 × Risk + 0.2 × Context
        </div>
      </div>

      {/* Model cards by tier */}
      {[
        { tier: 'small',  emoji: '🟢', label: 'Small Tier — Free Local Models (Ollama)'  },
        { tier: 'medium', emoji: '🟡', label: 'Medium Tier — Cheap Cloud Models'         },
        { tier: 'large',  emoji: '🔴', label: 'Large Tier — Premium Models'              },
      ].map(({ tier, emoji, label }) => (
        <div key={tier} className="mb-7">
          <div className="text-xs font-medium text-slate-500 uppercase tracking-widest mb-3">
            {emoji} {label}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {byTier(tier).map(m => <ModelCard key={m.name} model={m} />)}
          </div>
        </div>
      ))}
    </div>
  )
}
