import type { TabName } from '../App'
import type { StatsResponse, ScreenResponse } from '../services/api'
import { LayoutDashboard, Eye, ClipboardList, GitBranch, Activity } from 'lucide-react'
import clsx from 'clsx'

interface Props {
  tab: TabName
  setTab: (t: TabName) => void
  stats: StatsResponse | null
  lastScreen: ScreenResponse | null
}

const TABS: { id: TabName; label: string; icon: React.ElementType }[] = [
  { id: 'dashboard', label: 'Panel Principal', icon: LayoutDashboard },
  { id: 'tamizaje', label: 'Tamizaje Retina', icon: Eye },
  { id: 'auditoria', label: 'Auditoria NOM-004', icon: ClipboardList },
  { id: 'pipeline', label: 'Pipeline Clinico', icon: GitBranch },
]

const TRIAGE_COLORS: Record<string, string> = {
  verde: 'text-emerald-400',
  amarillo: 'text-amber-400',
  rojo: 'text-red-400',
}

export function Sidebar({ tab, setTab, stats, lastScreen }: Props) {
  return (
    <aside className="w-64 flex flex-col glass border-r border-white/5">
      {/* Logo */}
      <div className="px-5 py-5 border-b border-white/5">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-sky-400 to-violet-500 flex items-center justify-center shadow-lg shadow-sky-500/25">
            <Activity size={18} className="text-white" />
          </div>
          <div>
            <p className="text-sm font-bold text-white">RetinAI</p>
            <p className="text-[10px] text-slate-400">Mexico v2</p>
          </div>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 px-3 py-4 space-y-1">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setTab(id)}
            className={clsx(
              'w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm transition-all duration-200 text-left',
              tab === id
                ? 'bg-gradient-to-r from-sky-500/20 to-violet-500/20 border border-sky-500/30 text-white font-medium'
                : 'text-slate-400 hover:text-white hover:bg-white/5'
            )}
          >
            <Icon size={16} className={tab === id ? 'text-sky-400' : ''} />
            {label}
          </button>
        ))}
      </nav>

      {/* Stats mini */}
      {stats && (
        <div className="px-4 pb-4 space-y-2">
          <p className="text-[10px] font-medium text-slate-500 uppercase tracking-wider px-1">Este mes</p>
          <div className="glass rounded-xl p-3 space-y-2">
            <Stat label="Tamizajes" value={stats.tamizajes_mes} />
            <Stat label="NOM-004" value={`${stats.nom004_pct}%`} />
            <Stat label="Referencias" value={stats.referencias_activas} accent="text-amber-400" />
          </div>
        </div>
      )}

      {/* Last screen result */}
      {lastScreen && (
        <div className="px-4 pb-5">
          <p className="text-[10px] font-medium text-slate-500 uppercase tracking-wider px-1 mb-2">Ultimo analisis</p>
          <div className="glass rounded-xl p-3">
            <p className={clsx('text-sm font-semibold', TRIAGE_COLORS[lastScreen.triage] ?? 'text-white')}>
              {lastScreen.grade_label}
            </p>
            <p className="text-xs text-slate-400 mt-0.5">{(lastScreen.confidence * 100).toFixed(1)}% confianza</p>
            <p className="text-[10px] text-slate-500 mt-1">{lastScreen.cie10}</p>
          </div>
        </div>
      )}
    </aside>
  )
}

function Stat({ label, value, accent = 'text-white' }: { label: string; value: string | number; accent?: string }) {
  return (
    <div className="flex justify-between items-center">
      <span className="text-xs text-slate-400">{label}</span>
      <span className={clsx('text-xs font-semibold', accent)}>{value}</span>
    </div>
  )
}
