import { useState, useRef, useCallback } from 'react'
import { api, type ScreenResponse } from '../services/api'
import type { useOfflineQueue } from '../hooks/useOfflineQueue'
import { Upload, Eye, CheckCircle, AlertTriangle, XCircle, Loader2, Image as ImageIcon } from 'lucide-react'
import clsx from 'clsx'

interface Props {
  onResult: (r: ScreenResponse) => void
  offlineQueue: ReturnType<typeof useOfflineQueue>
  online: boolean
}

const GRADE_COLORS = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
const TRIAGE_CONFIG: Record<string, { bg: string; border: string; text: string; icon: React.ElementType }> = {
  verde: { bg: 'bg-emerald-500/20', border: 'border-emerald-500/30', text: 'text-emerald-300', icon: CheckCircle },
  amarillo: { bg: 'bg-amber-500/20', border: 'border-amber-500/30', text: 'text-amber-300', icon: AlertTriangle },
  rojo: { bg: 'bg-red-500/20', border: 'border-red-500/30', text: 'text-red-300', icon: XCircle },
}

export function TabTamizaje({ onResult, offlineQueue, online }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<ScreenResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleFile = useCallback((f: File) => {
    setFile(f)
    setResult(null)
    setError(null)
    const url = URL.createObjectURL(f)
    setPreview(url)
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f && f.type.startsWith('image/')) handleFile(f)
  }, [handleFile])

  const handleAnalyze = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.screen(file)
      setResult(res)
      onResult(res)
      if (!online) offlineQueue.enqueue(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Error de conexion')
    } finally {
      setLoading(false)
    }
  }

  const triageCfg = result ? (TRIAGE_CONFIG[result.triage] ?? TRIAGE_CONFIG.verde) : null

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 animate-slide-up">
      {/* Upload panel */}
      <div className="space-y-4">
        <div
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={clsx(
            'glass rounded-2xl border-2 border-dashed transition-all duration-200 cursor-pointer flex flex-col items-center justify-center min-h-[280px] relative overflow-hidden',
            dragOver ? 'border-sky-400 bg-sky-500/10' : 'border-white/15 hover:border-white/30 hover:bg-white/5',
          )}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f) }}
          />
          {preview ? (
            <img
              src={preview}
              alt="Fondo de ojo"
              className="w-full h-full object-contain max-h-[300px] p-4"
            />
          ) : (
            <div className="flex flex-col items-center gap-3 text-slate-400 p-8">
              <div className="w-16 h-16 rounded-2xl bg-white/5 flex items-center justify-center">
                <ImageIcon size={32} className="text-slate-500" />
              </div>
              <p className="text-sm font-medium">Arrastra una imagen aqui</p>
              <p className="text-xs text-center">o haz clic para seleccionar<br />PNG, JPG, TIFF · Max 20MB</p>
              <div className="flex items-center gap-2 mt-2 px-4 py-2 rounded-xl bg-sky-500/15 border border-sky-500/25 text-sky-400 text-xs">
                <Upload size={14} />
                Seleccionar imagen de fondo de ojo
              </div>
            </div>
          )}
        </div>

        {/* Analyze button */}
        <button
          onClick={handleAnalyze}
          disabled={!file || loading}
          className={clsx(
            'w-full py-3 rounded-xl text-sm font-semibold flex items-center justify-center gap-2 transition-all duration-200',
            file && !loading
              ? 'bg-gradient-to-r from-sky-500 to-violet-500 text-white hover:from-sky-400 hover:to-violet-400 shadow-lg shadow-sky-500/25'
              : 'bg-white/5 text-slate-500 cursor-not-allowed'
          )}
        >
          {loading ? (
            <><Loader2 size={16} className="animate-spin" /> Analizando...</>
          ) : (
            <><Eye size={16} /> Analizar imagen</>
          )}
        </button>

        {error && (
          <div className="flex items-center gap-2 px-4 py-3 rounded-xl bg-red-500/15 border border-red-500/25 text-red-300 text-sm">
            <XCircle size={16} />
            {error}
          </div>
        )}

        {!online && (
          <div className="flex items-center gap-2 px-4 py-3 rounded-xl bg-amber-500/15 border border-amber-500/25 text-amber-300 text-xs">
            <AlertTriangle size={14} />
            Modo offline — resultados se guardaran en cola local
          </div>
        )}
      </div>

      {/* Results panel */}
      <div className="space-y-4">
        {result ? (
          <>
            {/* Triage badge */}
            {triageCfg && (
              <div className={clsx('flex items-center gap-3 px-4 py-3 rounded-xl border', triageCfg.bg, triageCfg.border)}>
                <triageCfg.icon size={20} className={triageCfg.text} />
                <div>
                  <p className={clsx('text-sm font-bold', triageCfg.text)}>{result.grade_label}</p>
                  <p className="text-xs text-slate-400">
                    Grado ICDR {result.grade} · {(result.confidence * 100).toFixed(1)}% confianza
                  </p>
                </div>
              </div>
            )}

            {/* Grade card */}
            <div className="glass rounded-2xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-xs text-slate-400">Clasificacion ICDR</p>
                  <p className="text-2xl font-bold text-white">{result.grade_label}</p>
                </div>
                <div
                  className="w-14 h-14 rounded-xl flex items-center justify-center text-2xl font-bold text-white"
                  style={{ background: `${GRADE_COLORS[result.grade]}30`, border: `1px solid ${GRADE_COLORS[result.grade]}50` }}
                >
                  {result.grade}
                </div>
              </div>

              {/* Probability bars */}
              <div className="space-y-2">
                <p className="text-xs text-slate-400 font-medium">Probabilidades por grado</p>
                {result.probabilities.map((p) => (
                  <div key={p.label} className="flex items-center gap-3">
                    <p className="text-xs text-slate-400 w-28 truncate">{p.label}</p>
                    <div className="flex-1 h-2 bg-white/5 rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full bar-animate"
                        style={{ width: `${(p.prob * 100).toFixed(1)}%`, background: p.color }}
                      />
                    </div>
                    <p className="text-xs text-slate-300 w-10 text-right">{(p.prob * 100).toFixed(1)}%</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Recommendation + CIE-10 */}
            <div className="glass rounded-2xl p-4 space-y-3">
              <div>
                <p className="text-xs text-slate-400 mb-1">Recomendacion clinica</p>
                <p className="text-sm text-slate-200 leading-relaxed">{result.recommendation}</p>
              </div>
              <div className="pt-2 border-t border-white/5">
                <p className="text-xs text-slate-400">Codigo CIE-10</p>
                <p className="text-sm font-mono text-sky-400 mt-0.5">{result.cie10}</p>
              </div>
            </div>
          </>
        ) : (
          <div className="glass rounded-2xl p-8 flex flex-col items-center justify-center text-center min-h-[200px] text-slate-500">
            <Eye size={40} className="mb-3 opacity-30" />
            <p className="text-sm">Carga una imagen de fondo de ojo y presiona "Analizar imagen" para ver resultados.</p>
          </div>
        )}
      </div>
    </div>
  )
}
