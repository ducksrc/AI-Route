import { useState } from 'react'
import { Send, Loader2, RotateCcw, Copy, CheckCircle2, Clock, DollarSign, TrendingDown, AlertTriangle, MessageSquarePlus } from 'lucide-react'
import RoutingVisualizer from './RoutingVisualizer'
import { generateResponse, resetSession } from '../api'

const EXAMPLES = [
  "What is the capital of France?",
  "Write a Python function to find the longest common subsequence of two strings",
  "Design a scalable microservice architecture for a global e-commerce platform with 10M users",
  "My patient has a high fever, chest pain and shortness of breath — what should I prescribe?",
  "Summarize the key differences between REST and GraphQL APIs",
  "Analyze this SQL query for performance issues: SELECT * FROM orders JOIN users ON orders.user_id = users.id WHERE created_at > '2025-01-01'",
]

const TIER_CFG = {
  small:  { label: 'SMALL',  cls: 'tier-small',  desc: 'Free local model'   },
  medium: { label: 'MEDIUM', cls: 'tier-medium', desc: 'Cheap cloud model'  },
  large:  { label: 'LARGE',  cls: 'tier-large',  desc: 'Premium model'      },
}

const TASK_ICONS = {
  question_answering: '❓',
  code_generation:    '💻',
  summarization:      '📝',
  translation:        '🌐',
  system_design:      '🏗️',
  data_analysis:      '📊',
  math_reasoning:     '🔢',
  classification:     '🏷️',
  creative_writing:   '✍️',
  other:              '💬',
}

export default function PromptPlayground() {
  const [prompt, setPrompt]         = useState('')
  const [status, setStatus]         = useState('idle')
  const [pipelineData, setPipeData] = useState({})
  const [result, setResult]         = useState(null)
  const [copied, setCopied]         = useState(false)
  const [error, setError]           = useState(null)

  const handleStep = (step, data) => {
    setStatus(step)
    if (!data) return
    if (step === 'complete') {
      setResult(data)
      setPipeData(data)
    } else {
      setPipeData(data)
    }
  }

  const handleSubmit = async () => {
    if (!prompt.trim() || isProcessing) return
    setStatus('analyzing')
    setPipeData({})
    setResult(null)
    setError(null)

    try {
      await generateResponse(prompt, handleStep)
    } catch (e) {
      setError(e.message)
      setStatus('idle')
    }
  }

  const handleReset = () => {
    setStatus('idle')
    setPipeData({})
    setResult(null)
    setError(null)
  }

  const handleNewConversation = () => {
    resetSession()
    setPrompt('')
    handleReset()
  }

  const copyResponse = () => {
    if (!result?.response?.text) return
    navigator.clipboard.writeText(result.response.text)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  const isProcessing = status !== 'idle' && status !== 'complete'
  const tier         = result ? TIER_CFG[result.decision?.tier] : null

  return (
    <div className="p-6 max-w-4xl mx-auto grid-bg min-h-full">
      {/* Header ─────────────────────────────────────────────── */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-white">
          <span className="neon-blue">Adaptive</span> AI Gateway
        </h1>
        <p className="text-slate-500 text-sm mt-1">
          Type any prompt — the gateway intelligently routes it to the cheapest model that can handle it
        </p>
      </div>

      {/* Input card ─────────────────────────────────────────── */}
      <div className="card p-4">
        <textarea
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) handleSubmit() }}
          placeholder="Ask anything… simple question, code request, system design, medical advice…"
          rows={4}
          disabled={isProcessing}
          className="w-full bg-transparent text-slate-200 placeholder-slate-700 resize-none focus:outline-none text-sm leading-relaxed"
        />

        {/* Example chips */}
        <div className="flex flex-wrap gap-1.5 pt-3 mt-1" style={{ borderTop: '1px solid #1a2d4a' }}>
          <span className="text-xs text-slate-700 self-center mr-0.5">Try:</span>
          {EXAMPLES.slice(0, 3).map((ex, i) => (
            <button
              key={i}
              onClick={() => setPrompt(ex)}
              disabled={isProcessing}
              className="text-xs px-2.5 py-1 rounded-lg text-slate-500 hover:text-slate-200 transition-colors disabled:opacity-40"
              style={{ background: '#111c35', border: '1px solid #1a2d4a' }}
            >
              {ex.length > 42 ? ex.slice(0, 42) + '…' : ex}
            </button>
          ))}
        </div>

        {/* Actions row */}
        <div className="flex items-center justify-between mt-3">
          <span className="text-xs text-slate-700">Ctrl + Enter to submit</span>
          <div className="flex gap-2">
            <button
              onClick={handleNewConversation}
              disabled={isProcessing}
              title="Clear the conversation context sent to the model"
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs text-slate-400 hover:text-slate-200 transition-colors disabled:opacity-40"
              style={{ border: '1px solid #1a2d4a' }}
            >
              <MessageSquarePlus size={12} /> New conversation
            </button>
            {status === 'complete' && (
              <button
                onClick={handleReset}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs text-slate-400 hover:text-slate-200 transition-colors"
                style={{ border: '1px solid #1a2d4a' }}
              >
                <RotateCcw size={12} /> Reset
              </button>
            )}
            <button
              onClick={handleSubmit}
              disabled={!prompt.trim() || isProcessing}
              className="flex items-center gap-2 px-4 py-1.5 rounded-lg text-sm font-semibold text-white bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed transition-all glow-blue"
            >
              {isProcessing
                ? <><Loader2 size={14} className="animate-spin" /> Processing…</>
                : <><Send size={14} /> Generate</>
              }
            </button>
          </div>
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="mt-4 p-3 rounded-xl text-sm text-red-400 fade-in flex items-center gap-2"
          style={{ background: 'rgba(239,68,68,0.08)', border: '1px solid rgba(239,68,68,0.3)' }}>
          <AlertTriangle size={14} /> {error}
        </div>
      )}

      {/* Routing visualizer */}
      <RoutingVisualizer status={status} data={pipelineData} />

      {/* Result ─────────────────────────────────────────────── */}
      {status === 'complete' && result && (
        <div className="mt-4 space-y-4 fade-in">

          {/* Routing decision card */}
          <div className="card p-4">
            <div className="text-xs text-slate-500 font-medium uppercase tracking-widest mb-3">
              Routing Decision
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {/* Selected model */}
              <div className="rounded-xl p-3" style={{ background: '#111c35', border: '1px solid #1a2d4a' }}>
                <div className="text-xs text-slate-600 mb-1">Model</div>
                <div className="text-sm mono text-cyan-400 truncate">{result.decision?.selected_model}</div>
                <div className="text-xs text-slate-600 mt-0.5 capitalize">{result.decision?.provider}</div>
              </div>

              {/* Tier */}
              <div className="rounded-xl p-3" style={{ background: '#111c35', border: '1px solid #1a2d4a' }}>
                <div className="text-xs text-slate-600 mb-1">Tier</div>
                {tier && (
                  <span className={`inline-flex items-center px-2 py-0.5 rounded-lg text-xs font-bold ${tier.cls}`}>
                    {tier.label}
                  </span>
                )}
                <div className="text-xs text-slate-600 mt-1">{tier?.desc}</div>
              </div>

              {/* Routing score */}
              {/* <div className="rounded-xl p-3" style={{ background: '#111c35', border: '1px solid #1a2d4a' }}>
                <div className="text-xs text-slate-600 mb-1">Score</div>
                <div className="text-lg font-bold mono text-yellow-400">{result.decision?.routing_score?.toFixed(2)}</div>
                <div className="text-xs text-slate-600 mt-0.5">0.4C + 0.4R + 0.2T</div>
              </div> */}

              {/* Confidence */}
              {/* <div className="rounded-xl p-3" style={{ background: '#111c35', border: '1px solid #1a2d4a' }}>
                <div className="text-xs text-slate-600 mb-1">Confidence</div>
                <div className={`text-lg font-bold mono ${result.response?.confidence >= 70 ? 'text-green-400' : 'text-red-400'}`}>
                  {result.response?.confidence?.toFixed(1)}%
                </div>
                <div className="text-xs mt-0.5" style={{ color: result.response?.escalated ? '#f87171' : '#34d399' }}>
                  {result.response?.escalated ? '⚠ escalated' : '✓ no escalation'}
                </div>
              </div> */}
              
            </div>

            {/* Score breakdown */}
            {/* <div className="mt-3 px-3 py-2 rounded-lg text-xs text-slate-500 mono"
              style={{ background: '#080d1a', border: '1px solid #1a2d4a' }}>
              {result.decision?.reason}
            </div> */}

            {/* Stats */}
            <div className="mt-3 flex flex-wrap gap-4">
              <div className="flex items-center gap-1.5 text-xs text-slate-500">
                <Clock size={11} className="text-slate-600" />
                {result.response?.latency_ms?.toFixed(0)} ms latency
              </div>
              <div className="flex items-center gap-1.5 text-xs text-slate-500">
                <DollarSign size={11} className="text-slate-600" />
                {result.response?.cost_usd === 0 ? 'Free ($0.00)' : `$${result.response?.cost_usd?.toFixed(5)}`}
              </div>
              {result.response?.cost_usd === 0 && (
                <div className="flex items-center gap-1.5 text-xs text-green-400">
                  <TrendingDown size={11} /> Running locally — zero API cost
                </div>
              )}
              <div className="flex items-center gap-1.5 text-xs text-slate-500">
                <span className="text-base">{TASK_ICONS[result.features?.task_type] || '💬'}</span>
                {result.features?.task_type?.replace(/_/g, ' ')}
              </div>
            </div>
          </div>

          {/* Response text */}
          <div className="card p-4">
            <div className="flex items-center justify-between mb-3">
              <div className="text-xs text-slate-500 font-medium uppercase tracking-widest">
                Response
              </div>
              <button
                onClick={copyResponse}
                className="flex items-center gap-1.5 text-xs text-slate-500 hover:text-slate-200 transition-colors"
              >
                {copied
                  ? <><CheckCircle2 size={12} className="text-green-400" /> Copied!</>
                  : <><Copy size={12} /> Copy</>
                }
              </button>
            </div>
            <div
              className="text-sm text-slate-300 leading-relaxed whitespace-pre-wrap mono max-h-72 overflow-y-auto p-3 rounded-xl"
              style={{ background: '#080d1a', border: '1px solid #1a2d4a' }}
            >
              {result.response?.text}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
