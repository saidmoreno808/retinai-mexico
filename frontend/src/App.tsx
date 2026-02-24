import { useState, useEffect } from 'react'
import { Sidebar } from './components/Sidebar'
import { TabDashboard } from './components/TabDashboard'
import { TabTamizaje } from './components/TabTamizaje'
import { TabAuditoria } from './components/TabAuditoria'
import { TabPipeline } from './components/TabPipeline'
import { useNetworkStatus } from './hooks/useNetworkStatus'
import { useOfflineQueue } from './hooks/useOfflineQueue'
import { api, type StatsResponse, type ScreenResponse } from './services/api'
import { Wifi, WifiOff, Upload } from 'lucide-react'
import clsx from 'clsx'

export type TabName = 'dashboard' | 'tamizaje' | 'auditoria' | 'pipeline'

export default function App() {
  const [tab, setTab] = useState<TabName>('dashboard')
  const [stats, setStats] = useState<StatsResponse | null>(null)
  const [lastScreen, setLastScreen] = useState<ScreenResponse | null>(null)
  const online = useNetworkStatus()
  const offlineQ = useOfflineQueue()

  useEffect(() => {
    api.stats().then(setStats).catch(() => {})
    const id = setInterval(() => api.stats().then(setStats).catch(() => {}), 30_000)
    return () => clearInterval(id)
  }, [])

  // Sync offline queue when back online
  useEffect(() => {
    if (online && offlineQ.count > 0) {
      api.sync({ results: offlineQ.queue, device_id: 'browser' })
        .then(() => offlineQ.clear())
        .catch(() => {})
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [online])

  return (
    <div className="flex h-screen overflow-hidden bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900">
      {/* Sidebar */}
      <Sidebar tab={tab} setTab={setTab} stats={stats} lastScreen={lastScreen} />

      {/* Main content */}
      <main className="flex-1 flex flex-col overflow-hidden">
        {/* Top bar */}
        <div className="flex items-center justify-between px-6 py-3 glass border-b border-white/5">
          <div>
            <h1 className="text-lg font-semibold text-white">
              {tab === 'dashboard' && 'Panel Principal'}
              {tab === 'tamizaje' && 'Tamizaje Retiniano'}
              {tab === 'auditoria' && 'Auditoria NOM-004'}
              {tab === 'pipeline' && 'Pipeline Clinico'}
            </h1>
            <p className="text-xs text-slate-400">RetinAI Mexico v2 · ICDR 0-4 · NOM-004-SSA3-2012</p>
          </div>
          <div className="flex items-center gap-3">
            {offlineQ.count > 0 && (
              <button
                onClick={() => {
                  if (online) {
                    api.sync({ results: offlineQ.queue, device_id: 'browser' })
                      .then(() => offlineQ.clear())
                      .catch(() => {})
                  }
                }}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-amber-500/20 border border-amber-500/30 text-amber-300 text-xs hover:bg-amber-500/30 transition-colors"
              >
                <Upload size={12} />
                {offlineQ.count} en cola
              </button>
            )}
            <div className={clsx(
              'flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs',
              online
                ? 'bg-emerald-500/20 border border-emerald-500/30 text-emerald-300'
                : 'bg-red-500/20 border border-red-500/30 text-red-300'
            )}>
              {online ? <Wifi size={12} /> : <WifiOff size={12} />}
              {online ? 'En linea' : 'Sin conexion'}
            </div>
          </div>
        </div>

        {/* Tab content */}
        <div className="flex-1 overflow-y-auto p-6 scrollbar-thin">
          {tab === 'dashboard' && <TabDashboard stats={stats} setTab={setTab} />}
          {tab === 'tamizaje' && <TabTamizaje onResult={setLastScreen} offlineQueue={offlineQ} online={online} />}
          {tab === 'auditoria' && <TabAuditoria />}
          {tab === 'pipeline' && <TabPipeline lastScreen={lastScreen} />}
        </div>
      </main>
    </div>
  )
}
