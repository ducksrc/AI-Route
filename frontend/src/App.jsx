import { useState } from 'react'
import Navbar from './components/Navbar'
import PromptPlayground from './components/PromptPlayground'
import AnalyticsDashboard from './components/AnalyticsDashboard'
import ModelHealthPanel from './components/ModelHealthPanel'

export default function App() {
  const [page, setPage] = useState('playground')

  return (
    <div className="flex h-screen bg-gw-950 text-slate-200 overflow-hidden" style={{ fontFamily: "'Inter', sans-serif" }}>
      <Navbar page={page} setPage={setPage} />
      <main className="flex-1 overflow-y-auto">
        {page === 'playground' && <PromptPlayground />}
        {/* {page === 'analytics' && <AnalyticsDashboard />} */}
        {page === 'models' && <ModelHealthPanel />}
      </main>
    </div>
  )
}
