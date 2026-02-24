import { useState } from 'react'
import type { ScreenResponse } from '../services/api'
import { CheckCircle, Clock, Loader2, User, Eye, FileText, Scale, ClipboardList, Wrench, GitBranch, Users } from 'lucide-react'
import clsx from 'clsx'

interface Props {
  lastScreen: ScreenResponse | null
}

const NODES: { id: string; label: string; icon: React.ElementType; desc: string; ms: number }[] = [
  { id: 'validate_patient', label: 'Validar Paciente', icon: User, desc: 'CURP, campos NOM-004, rangos de signos vitales', ms: 120 },
  { id: 'analyze_images', label: 'Analizar Imagenes', icon: Eye, desc: 'MedSigLIP → DREnsemble → ICDR 0-4', ms: 850 },
  { id: 'structure_note', label: 'Estructurar Nota', icon: FileText, desc: 'MedGemma 4B: nota NOM-004 con CIE-10', ms: 1400 },
  { id: 'triage', label: 'Triaje Clinico', icon: Scale, desc: 'Verde / Amarillo / Rojo segun grado y contexto', ms: 200 },
  { id: 'audit_note', label: 'Auditar Nota', icon: ClipboardList, desc: 'NOM004Validator + GPC CENETEC', ms: 650 },
  { id: 'fix_note', label: 'Corregir Nota', icon: Wrench, desc: 'MedGemma 4B: correccion automatica si score < 0.8', ms: 900 },
  { id: 'validate_referral', label: 'Validar Referencia', icon: GitBranch, desc: 'FHIR R4: Patient + ServiceRequest', ms: 180 },
  { id: 'human_review', label: 'Revision Medico', icon: Users, desc: 'Escala si 3 revisiones fallidas', ms: 0 },
]

type NodeStatus = 'pending' | 'running' | 'done' | 'skipped'

export function TabPipeline({ lastScreen }: Props) {
  const [running, setRunning] = useState(false)
  const [nodeStatuses, setNodeStatuses] = useState<Record<string, NodeStatus>>({})
  const [elapsed, setElapsed] = useState<Record<string, number>>({})

  const runDemo = async () => {
    setRunning(true)
    setNodeStatuses({})
    setElapsed({})

    // Simulate pipeline execution
    const skipHumanReview = true // demo always succeeds
    for (const node of NODES) {
      if (node.ms === 0 && skipHumanReview) {
        setNodeStatuses(s => ({ ...s, [node.id]: 'skipped' }))
        continue
      }
      setNodeStatuses(s => ({ ...s, [node.id]: 'running' }))
      // Skip fix_note if audit passes in demo
      if (node.id === 'fix_note') {
        await new Promise(r => setTimeout(r, 200))
        setNodeStatuses(s => ({ ...s, [node.id]: 'skipped' }))
        continue
      }
      await new Promise(r => setTimeout(r, node.ms + Math.random() * 100))
      setElapsed(e => ({ ...e, [node.id]: node.ms }))
      setNodeStatuses(s => ({ ...s, [node.id]: 'done' }))
    }
    setRunning(false)
  }

  const totalDone = Object.values(nodeStatuses).filter(s => s === 'done').length
  const totalMs = NODES.reduce((a, n) => a + (n.ms > 0 ? n.ms : 0), 0)

  return (
    <div className="space-y-6 animate-slide-up">
      {/* Header */}
      <div className="glass rounded-2xl p-5 flex items-start justify-between">
        <div>
          <h3 className="text-sm font-semibold text-white">Arquitectura Agentica LangGraph</h3>
          <p className="text-xs text-slate-400 mt-1">
            10 nodos · SQLite checkpointing · Offline-first · FHIR R4 output
          </p>
          {lastScreen && (
            <p className="text-xs text-sky-400 mt-2">
              Ultimo analisis: Grado {lastScreen.grade} — {lastScreen.grade_label}
            </p>
          )}
        </div>
        <button
          onClick={runDemo}
          disabled={running}
          className={clsx(
            'flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium transition-all duration-200',
            !running
              ? 'bg-gradient-to-r from-sky-500 to-violet-500 text-white hover:from-sky-400 hover:to-violet-400'
              : 'bg-white/5 text-slate-500 cursor-not-allowed'
          )}
        >
          {running ? <><Loader2 size={14} className="animate-spin" />Ejecutando...</> : <><GitBranch size={14} />Demo Pipeline</>}
        </button>
      </div>

      {/* Progress bar */}
      {(running || totalDone > 0) && (
        <div className="glass rounded-2xl p-4">
          <div className="flex justify-between text-xs text-slate-400 mb-2">
            <span>{totalDone}/{NODES.filter(n => n.ms > 0).length} nodos completados</span>
            <span>~{(totalMs / 1000).toFixed(1)}s total</span>
          </div>
          <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-sky-500 to-violet-500 transition-all duration-500 rounded-full"
              style={{ width: `${(totalDone / NODES.filter(n => n.ms > 0).length) * 100}%` }}
            />
          </div>
        </div>
      )}

      {/* Nodes timeline */}
      <div className="space-y-3">
        {NODES.map((node, i) => {
          const status = nodeStatuses[node.id] ?? 'pending'
          const ms = elapsed[node.id]
          const Icon = node.icon
          return (
            <div key={node.id} className="flex gap-4">
              {/* Connector */}
              <div className="flex flex-col items-center">
                <div className={clsx(
                  'w-9 h-9 rounded-xl flex items-center justify-center flex-shrink-0 transition-all duration-300',
                  status === 'done' ? 'bg-emerald-500/25 border border-emerald-500/40' :
                  status === 'running' ? 'bg-sky-500/25 border border-sky-500/40' :
                  status === 'skipped' ? 'bg-slate-700/50 border border-slate-600/30' :
                  'bg-white/5 border border-white/10'
                )}>
                  {status === 'running' ? (
                    <Loader2 size={16} className="text-sky-400 animate-spin" />
                  ) : status === 'done' ? (
                    <CheckCircle size={16} className="text-emerald-400" />
                  ) : status === 'skipped' ? (
                    <Icon size={16} className="text-slate-500" />
                  ) : (
                    <Icon size={16} className="text-slate-500" />
                  )}
                </div>
                {i < NODES.length - 1 && (
                  <div className={clsx(
                    'w-0.5 h-6 mt-1',
                    status === 'done' ? 'bg-emerald-500/30' : 'bg-white/5'
                  )} />
                )}
              </div>

              {/* Content */}
              <div className={clsx(
                'flex-1 glass rounded-xl p-3 mb-1 transition-all duration-300',
                status === 'running' ? 'border-sky-500/30 bg-sky-500/5' :
                status === 'done' ? 'border-emerald-500/20' :
                status === 'skipped' ? 'opacity-40' :
                ''
              )}>
                <div className="flex items-center justify-between">
                  <p className={clsx(
                    'text-sm font-medium',
                    status === 'done' ? 'text-white' :
                    status === 'running' ? 'text-sky-300' :
                    'text-slate-400'
                  )}>{node.label}</p>
                  <div className="flex items-center gap-2">
                    {status === 'skipped' && (
                      <span className="text-xs text-slate-500 px-2 py-0.5 rounded-full bg-slate-700/50">omitido</span>
                    )}
                    {ms && <span className="text-xs text-slate-500">{ms}ms</span>}
                    {node.ms > 0 && status === 'pending' && (
                      <span className="text-xs text-slate-600 flex items-center gap-1"><Clock size={10} /> ~{node.ms}ms</span>
                    )}
                  </div>
                </div>
                <p className="text-xs text-slate-500 mt-0.5">{node.desc}</p>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
