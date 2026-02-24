// RetinAI México — API client (REST + offline queue)

const BASE = import.meta.env.DEV ? '' : ''  // proxy en dev, mismo origen en prod

export interface HealthResponse {
  status: string
  models: { siglip: boolean; medgemma: boolean; medasr: boolean }
  timestamp: string
}

export interface StatsResponse {
  // Campos planos (usados por componentes)
  tamizajes_mes: number
  nom004_pct: number
  referencias_activas: number
  chart_labels: string[]
  chart_data: number[]
  // Campos anidados (opcionales, del backend)
  tamizajes?: { mes: number; semana: number; hoy: number; variacion: string }
  nom004?: { cumplimiento: number; notas_auditadas: number; con_deficiencias: number }
  referencias?: { activas: number; urgentes: number; pendientes: number }
  model_performance?: { qwk_r1: number; qwk_r2_expected: number; accuracy_r1: number; model: string }
  semanal?: { dia: string; count: number }[]
}

export interface ScreenResponse {
  grade: number
  grade_label: string
  confidence: number
  triage: string
  recommendation: string
  cie10: string
  probabilities: { label: string; prob: number; color: string }[]
  timestamp: string
}

export interface AuditResponse {
  is_compliant: boolean
  score: number
  missing_elements: string[]
  warnings: string[]
  timestamp: string
}

export interface SyncPayload {
  results: ScreenResponse[]
  device_id: string
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
  return r.json()
}

export const api = {
  health: () => get<HealthResponse>('/api/health'),
  stats: () => get<StatsResponse>('/api/stats'),

  screen: async (file: File): Promise<ScreenResponse> => {
    const fd = new FormData()
    fd.append('file', file)
    const r = await fetch(`${BASE}/api/screen`, { method: 'POST', body: fd })
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
    return r.json()
  },

  audit: async (fields: Record<string, string>): Promise<AuditResponse> => {
    const fd = new FormData()
    for (const [k, v] of Object.entries(fields)) fd.append(k, v)
    const r = await fetch(`${BASE}/api/audit`, { method: 'POST', body: fd })
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
    return r.json()
  },

  sync: async (payload: SyncPayload): Promise<{ synced: number }> => {
    const r = await fetch(`${BASE}/api/sync`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
    return r.json()
  },
}
