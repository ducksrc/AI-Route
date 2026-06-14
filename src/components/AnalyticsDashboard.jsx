import { useEffect, useState } from 'react'
import {
  PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, Tooltip,
  AreaChart, Area, ResponsiveContainer, Legend,
} from 'recharts'
import { TrendingDown, Activity, Clock, AlertTriangle, DollarSign } from 'lucide-react'
import { getAnalytics } from '../api'

// ── Shared tooltip ────────────────────────────────────────────────────────────
const ChartTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-xl p-3 text-xs" style={{ background: '#0c1425', border: '1px solid #1a2d4a' }}>
      {label && <div className="text-slate-300 font-medium mb-1">{label}</div>}
      {payload.map((p, i) => (
        <div key={i} style={{ color: p.color || '#94a3b8' }} className="flex gap-2">
          <span className="text-slate-500">{p.name}:</span>
          <span>{typeof p.value === 'number' && p.value > 0 && p.value < 1 ? `$${p.value.toFixed(4)}` : p.value}</span>
        </div>
      ))}
    </div>
  )
}

// ── Stat card ─────────────────────────────────────────────────────────────────
function StatCard({ icon: Icon, label, value, sub, accent, iconColor = 'text-blue-400', glowCls = 'glow-blue' }) {
  return (
    <div className="card p-4 hover:border-gw-500 transition-colors">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-xs text-slate-500 mb-1">{label}</div>
          <div className={`text-2xl font-bold mono ${iconColor}`}>{value}</div>
          {sub && <div className="text-xs text-slate-600 mt-1">{sub}</div>}
          {accent && <div className="text-xs text-green-400 font-medium mt-1">{accent}</div>}
        </div>
        <div className={`p-2 rounded-xl flex-shrink-0 ${iconColor} ${glowCls}`}
          style={{ background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.07)' }}>
          <Icon size={17} />
        </div>
      </div>
    </div>
  )
}

export default function AnalyticsDashboard() {
  const [data, setData]       = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    getAnalytics().then(d => { setData(d); setLoading(false) })
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-slate-500 text-sm">Loading analytics…</div>
      </div>
    )
  }

  const { overview, model_distribution, requests_over_time, cost_by_model,
          cost_without_gateway_usd, savings_pct } = data
  const saved = (cost_without_gateway_usd - overview.total_cost_usd).toFixed(2)

  return (
    <div className="p-6 grid-bg min-h-full space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-white">
          Analytics <span className="neon-cyan">Dashboard</span>
        </h1>
        <p className="text-slate-500 text-sm mt-1">Last 30 days · Real-time cost optimisation</p>
      </div>

      {/* Savings hero banner */}
      <div className="card p-5 fade-in" style={{ borderColor: 'rgba(16,185,129,0.35)', background: 'rgba(16,185,129,0.04)' }}>
        <div className="flex items-center justify-between flex-wrap gap-4">
          <div>
            <div className="text-xs text-slate-500 uppercase tracking-widest mb-1">
              Total Savings vs GPT-4o Baseline
            </div>
            <div className="text-4xl font-black text-green-400 neon-green">${saved}</div>
            <div className="text-sm text-slate-500 mt-1">
              {savings_pct}% reduction · ${cost_without_gateway_usd.toFixed(2)} → ${overview.total_cost_usd.toFixed(4)}
            </div>
          </div>
          <div className="text-right select-none">
            <div className="text-7xl font-black leading-none" style={{ color: 'rgba(16,185,129,0.15)' }}>
              {savings_pct}%
            </div>
            <div className="text-xs text-green-500 -mt-2 font-bold tracking-wider">SAVED</div>
          </div>
        </div>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          icon={Activity} label="Total Requests"
          value={overview.total_requests.toLocaleString()} sub="Last 30 days"
          iconColor="text-blue-400" glowCls="glow-blue"
        />
        <StatCard
          icon={DollarSign} label="Total Cost"
          value={`$${overview.total_cost_usd.toFixed(4)}`} sub="All models"
          accent={`Saved $${saved} vs baseline`}
          iconColor="text-yellow-400" glowCls="glow-yellow"
        />
        <StatCard
          icon={Clock} label="Avg Latency"
          value={`${overview.avg_latency_ms}ms`} sub="Across all models"
          iconColor="text-cyan-400" glowCls="glow-cyan"
        />
        <StatCard
          icon={AlertTriangle} label="Escalation Rate"
          value={`${overview.escalation_rate_pct}%`} sub="Upgraded to better model"
          iconColor="text-red-400" glowCls="glow-red"
        />
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

        {/* Model distribution pie */}
        <div className="card p-5">
          <div className="text-sm font-semibold text-slate-300 mb-4">Model Usage Distribution</div>
          <ResponsiveContainer width="100%" height={200}>
            <PieChart>
              <Pie
                data={model_distribution}
                cx="50%" cy="50%"
                innerRadius={55} outerRadius={85}
                paddingAngle={3} dataKey="pct" nameKey="name"
              >
                {model_distribution.map((m, i) => (
                  <Cell key={i} fill={m.color} opacity={0.88} />
                ))}
              </Pie>
              <Tooltip content={({ active, payload }) => {
                if (!active || !payload?.length) return null
                const d = payload[0].payload
                return (
                  <div className="rounded-xl p-3 text-xs" style={{ background: '#0c1425', border: '1px solid #1a2d4a' }}>
                    <div className="text-slate-200 font-semibold">{d.name}</div>
                    <div className="text-slate-400">{d.pct}% · {d.count} requests</div>
                    <div className="text-slate-600 capitalize">{d.tier} tier</div>
                  </div>
                )
              }} />
            </PieChart>
          </ResponsiveContainer>
          <div className="flex flex-wrap gap-x-3 gap-y-1.5 mt-2 justify-center">
            {model_distribution.map((m, i) => (
              <div key={i} className="flex items-center gap-1.5 text-xs">
                <div className="w-2 h-2 rounded-full" style={{ background: m.color }}></div>
                <span className="text-slate-400">{m.name}</span>
                <span className="text-slate-600">{m.pct}%</span>
              </div>
            ))}
          </div>
        </div>

        {/* Cost by model bar */}
        <div className="card p-5">
          <div className="text-sm font-semibold text-slate-300 mb-4">Cost by Model (USD)</div>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={cost_by_model} margin={{ left: -20, right: 10, bottom: 10 }}>
              <XAxis dataKey="name" tick={{ fill: '#475569', fontSize: 10 }} tickLine={false} angle={-25} textAnchor="end" height={40} />
              <YAxis tick={{ fill: '#475569', fontSize: 10 }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Bar dataKey="cost" fill="#3b82f6" radius={[4,4,0,0]} name="cost ($)" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Requests over time */}
      <div className="card p-5">
        <div className="text-sm font-semibold text-slate-300 mb-4">Requests Over Time (7 days)</div>
        <ResponsiveContainer width="100%" height={160}>
          <AreaChart data={requests_over_time} margin={{ left: -20, right: 10 }}>
            <defs>
              <linearGradient id="reqGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%"  stopColor="#3b82f6" stopOpacity={0.35} />
                <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}    />
              </linearGradient>
            </defs>
            <XAxis dataKey="day"   tick={{ fill: '#475569', fontSize: 11 }} tickLine={false} />
            <YAxis                 tick={{ fill: '#475569', fontSize: 11 }} tickLine={false} axisLine={false} />
            <Tooltip content={<ChartTooltip />} />
            <Area type="monotone" dataKey="requests" stroke="#3b82f6" fill="url(#reqGrad)" name="requests" strokeWidth={2} dot={{ r: 3, fill: '#3b82f6' }} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Score averages */}
      <div className="grid grid-cols-3 gap-4">
        {[
          { label: 'Avg Complexity', value: overview.avg_complexity, color: 'neon-purple', note: 'cognitive demand' },
          { label: 'Avg Risk',       value: overview.avg_risk,       color: 'text-yellow-400', note: 'wrong-answer impact' },
          { label: 'Avg Confidence', value: `${overview.avg_confidence}%`, color: 'neon-green', note: 'response quality' },
        ].map(({ label, value, color, note }) => (
          <div key={label} className="card p-4 text-center">
            <div className="text-xs text-slate-600 mb-1">{label}</div>
            <div className={`text-3xl font-black mono ${color}`}>{value}</div>
            <div className="text-xs text-slate-700 mt-1">{note}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
