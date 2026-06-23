import { Zap, Activity, BarChart3, Cpu, ChevronRight } from 'lucide-react'

const NAV_ITEMS = [
  { id: 'playground', icon: Activity, label: 'Playground',  desc: 'Live demo & routing' },
  // { id: 'analytics',  icon: BarChart3, label: 'Analytics',   desc: 'Cost & performance'  },
  { id: 'models',     icon: Cpu,       label: 'Models',       desc: '7-model registry'    },
]

export default function Navbar({ page, setPage }) {
  return (
    <nav className="w-56 flex-shrink-0 flex flex-col" style={{ background: '#080d1a', borderRight: '1px solid #1a2d4a' }}>
      {/* Logo */}
      <div className="p-5" style={{ borderBottom: '1px solid #1a2d4a' }}>
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center glow-blue flex-shrink-0">
            <Zap size={15} className="text-white" />
          </div>
          <div>
            <div className="text-sm font-bold text-white leading-tight">Adaptive AI</div>
            <div className="text-xs text-slate-500">Gateway v1.0</div>
          </div>
        </div>

        {/* Status indicator */}
        <div className="mt-3 flex items-center gap-2 px-2 py-1.5 rounded-lg" style={{ background: 'rgba(16,185,129,0.08)', border: '1px solid rgba(16,185,129,0.2)' }}>
          <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse flex-shrink-0"></span>
          <span className="text-xs text-green-400">All Systems Online</span>
        </div>
      </div>

      {/* Nav items */}
      <div className="flex-1 p-3 space-y-1">
        {NAV_ITEMS.map(({ id, icon: Icon, label, desc }) => {
          const active = page === id
          return (
            <button
              key={id}
              onClick={() => setPage(id)}
              className={`w-full flex items-center gap-3 px-3 py-3 rounded-xl text-left transition-all duration-200 group ${
                active
                  ? 'text-blue-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              style={active
                ? { background: 'rgba(59,130,246,0.12)', border: '1px solid rgba(59,130,246,0.35)' }
                : { border: '1px solid transparent' }
              }
            >
              <Icon
                size={17}
                className={active ? 'text-blue-400 flex-shrink-0' : 'text-slate-600 group-hover:text-slate-400 flex-shrink-0'}
              />
              <div className="flex-1 min-w-0">
                <div className="text-sm font-medium leading-tight">{label}</div>
                <div className="text-xs text-slate-600 group-hover:text-slate-500 mt-0.5">{desc}</div>
              </div>
              {active && <ChevronRight size={13} className="text-blue-500 flex-shrink-0" />}
            </button>
          )
        })}
      </div>

      {/* Footer */}
      <div className="p-4" style={{ borderTop: '1px solid #1a2d4a' }}>
        <div className="flex items-center gap-2 mb-2">
          <div className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse"></div>
          <span className="text-xs text-slate-500">Connected</span>
        </div>
        <div className="text-xs text-slate-700">Hackathon Build 2026</div>
        <div className="text-xs text-slate-700 mt-0.5">Enterprise LLM Router</div>
      </div>
    </nav>
  )
}
