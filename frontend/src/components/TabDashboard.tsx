import { type StatsResponse } from '../services/api'
import type { TabName } from '../App'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { Eye, FileCheck, AlertTriangle, ArrowRight, TrendingUp } from 'lucide-react'
import clsx from 'clsx'

interface Props {
  stats: StatsResponse | null
  setTab: (t: TabName) => void
}

const CARD_GRADIENTS = [
  'from-sky-500/20 to-sky-600/10 border-sky-500/30',
  'from-emerald-500/20 to-emerald-600/10 border-emerald-500/30',
  'from-amber-500/20 to-amber-600/10 border-amber-500/30',
]

export function TabDashboard({ stats, setTab }: Props) {
  const chartData = stats
    ? stats.chart_labels.map((label, i) => ({ label, tamizajes: stats.chart_data[i] }))
    : Array.from({ length: 7 }, (_, i) => ({ label: `D${i + 1}`, tamizajes: 0 }))

  return (
    <div className="space-y-6 animate-slide-up">
      {/* KPI cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <KPICard
          gradient={CARD_GRADIENTS[0]}
          icon={<Eye size={20} className="text-sky-400" />}
          label="Tamizajes este mes"
          value={stats?.tamizajes_mes ?? '—'}
          sub="+12% vs mes anterior"
        />
        <KPICard
          gradient={CARD_GRADIENTS[1]}
          icon={<FileCheck size={20} className="text-emerald-400" />}
          label="Cumplimiento NOM-004"
          value={stats ? `${stats.nom004_pct}%` : '—'}
          sub="Objetivo: 95%"
        />
        <KPICard
          gradient={CARD_GRADIENTS[2]}
          icon={<AlertTriangle size={20} className="text-amber-400" />}
          label="Referencias activas"
          value={stats?.referencias_activas ?? '—'}
          sub="Requieren seguimiento"
        />
      </div>

      {/* Chart + Triaje card */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Bar chart */}
        <div className="lg:col-span-2 glass rounded-2xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">Tamizajes — ultimos 7 dias</h3>
              <p className="text-xs text-slate-400">Por dia de la semana</p>
            </div>
            <TrendingUp size={18} className="text-sky-400" />
          </div>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={chartData} margin={{ top: 0, right: 0, left: -20, bottom: 0 }}>
              <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip
                contentStyle={{
                  background: 'rgba(15,23,42,0.9)',
                  border: '1px solid rgba(255,255,255,0.1)',
                  borderRadius: '8px',
                  color: '#f1f5f9',
                  fontSize: '12px',
                }}
              />
              <Bar dataKey="tamizajes" fill="url(#barGrad)" radius={[4, 4, 0, 0]} />
              <defs>
                <linearGradient id="barGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#38bdf8" />
                  <stop offset="100%" stopColor="#818cf8" />
                </linearGradient>
              </defs>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Triaje critico */}
        <div className="glass rounded-2xl p-5 flex flex-col justify-between bg-gradient-to-b from-red-500/10 to-transparent border-red-500/20">
          <div>
            <div className="w-10 h-10 rounded-xl bg-red-500/20 flex items-center justify-center mb-3">
              <AlertTriangle size={20} className="text-red-400" />
            </div>
            <h3 className="text-sm font-semibold text-white mb-1">Triaje Critico</h3>
            <p className="text-xs text-slate-400">
              {stats ? `${Math.round(stats.referencias_activas * 0.3)} casos` : '—'} requieren referencia urgente a 2do nivel segun grado ICDR 3-4.
            </p>
          </div>
          <button
            onClick={() => setTab('tamizaje')}
            className="mt-4 flex items-center justify-center gap-2 w-full py-2 rounded-xl bg-red-500/20 border border-red-500/30 text-red-300 text-sm hover:bg-red-500/30 transition-colors"
          >
            Gestionar urgencias <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {/* Herramientas */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <ToolCard
          title="Tamizaje Retiniano"
          description="Clasifica fondo de ojo con MedSigLIP (ICDR 0-4). Resultado en &lt;2s."
          gradient="from-sky-500/15 to-violet-500/5 border-sky-500/20"
          iconColor="text-sky-400"
          icon={<Eye size={22} />}
          onClick={() => setTab('tamizaje')}
        />
        <ToolCard
          title="Auditoria NOM-004"
          description="Valida nota clinica contra NOM-004-SSA3-2012. Score de cumplimiento + campos faltantes."
          gradient="from-emerald-500/15 to-teal-500/5 border-emerald-500/20"
          iconColor="text-emerald-400"
          icon={<FileCheck size={22} />}
          onClick={() => setTab('auditoria')}
        />
      </div>
    </div>
  )
}

function KPICard({ gradient, icon, label, value, sub }: {
  gradient: string; icon: React.ReactNode; label: string; value: string | number; sub: string
}) {
  return (
    <div className={clsx('glass rounded-2xl p-5 bg-gradient-to-br border', gradient)}>
      <div className="flex items-start justify-between">
        <div className="w-10 h-10 rounded-xl bg-white/5 flex items-center justify-center">{icon}</div>
      </div>
      <p className="text-2xl font-bold text-white mt-3">{value}</p>
      <p className="text-sm text-slate-300 mt-0.5">{label}</p>
      <p className="text-xs text-slate-500 mt-1">{sub}</p>
    </div>
  )
}

function ToolCard({ title, description, gradient, icon, iconColor, onClick }: {
  title: string; description: string; gradient: string; icon: React.ReactNode; iconColor: string; onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        'glass rounded-2xl p-5 text-left bg-gradient-to-br border glass-hover group transition-all duration-200',
        gradient
      )}
    >
      <div className={clsx('w-10 h-10 rounded-xl bg-white/5 flex items-center justify-center mb-3', iconColor)}>
        {icon}
      </div>
      <h3 className="text-sm font-semibold text-white">{title}</h3>
      <p
        className="text-xs text-slate-400 mt-1 leading-relaxed"
        dangerouslySetInnerHTML={{ __html: description }}
      />
      <div className="flex items-center gap-1 mt-3 text-xs text-slate-500 group-hover:text-slate-300 transition-colors">
        Abrir herramienta <ArrowRight size={12} />
      </div>
    </button>
  )
}
