import { useState } from 'react'
import { api, type AuditResponse } from '../services/api'
import { ClipboardList, CheckCircle, XCircle, AlertTriangle, Loader2 } from 'lucide-react'
import clsx from 'clsx'

const FIELDS: { key: string; label: string; placeholder: string; required: boolean }[] = [
  { key: 'patient_name', label: 'Nombre del paciente', placeholder: 'Juan Lopez Garcia', required: true },
  { key: 'patient_age', label: 'Edad', placeholder: '45', required: true },
  { key: 'patient_sex', label: 'Sexo (M/F)', placeholder: 'M', required: true },
  { key: 'patient_curp', label: 'CURP', placeholder: 'LOGJ780512HDFPNS09', required: false },
  { key: 'consultation_date', label: 'Fecha de consulta', placeholder: '2026-02-20', required: true },
  { key: 'consultation_time', label: 'Hora', placeholder: '09:30', required: false },
  { key: 'physician_signature', label: 'Nombre del medico', placeholder: 'Dr. Ana Martinez', required: true },
  { key: 'physician_cedula', label: 'Cedula profesional', placeholder: '1234567', required: true },
  { key: 'allergies', label: 'Alergias', placeholder: 'Ninguna conocida', required: false },
  { key: 'medications', label: 'Medicamentos actuales', placeholder: 'Metformina 850mg', required: false },
]

const FIELD_LABELS_ES: Record<string, string> = {
  patient_name: 'Nombre del paciente',
  patient_age: 'Edad',
  patient_sex: 'Sexo',
  consultation_date: 'Fecha de consulta',
  physician_signature: 'Nombre del medico',
  physician_cedula: 'Cedula profesional',
  clinical_history: 'Historia clinica',
  physical_exam: 'Exploracion fisica',
  diagnosis: 'Diagnostico',
  treatment_plan: 'Plan de tratamiento',
}

export function TabAuditoria() {
  const [fields, setFields] = useState<Record<string, string>>({})
  const [clinicalHistory, setClinicalHistory] = useState('')
  const [physicalExam, setPhysicalExam] = useState('')
  const [diagnosis, setDiagnosis] = useState('')
  const [treatmentPlan, setTreatmentPlan] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<AuditResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleAudit = async () => {
    setLoading(true)
    setError(null)
    try {
      const payload = {
        ...fields,
        clinical_history: clinicalHistory,
        physical_exam: physicalExam,
        diagnosis,
        treatment_plan: treatmentPlan,
      }
      const res = await api.audit(payload)
      setResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Error de conexion')
    } finally {
      setLoading(false)
    }
  }

  const scoreColor = result
    ? result.score >= 0.8 ? 'text-emerald-400' : result.score >= 0.6 ? 'text-amber-400' : 'text-red-400'
    : 'text-white'

  const scoreBg = result
    ? result.score >= 0.8 ? 'from-emerald-500/20' : result.score >= 0.6 ? 'from-amber-500/20' : 'from-red-500/20'
    : 'from-slate-500/20'

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 animate-slide-up">
      {/* Form panel */}
      <div className="space-y-4">
        <div className="glass rounded-2xl p-5 space-y-4">
          <div className="flex items-center gap-2 mb-1">
            <ClipboardList size={16} className="text-emerald-400" />
            <h3 className="text-sm font-semibold text-white">Datos del expediente</h3>
          </div>

          {/* Two-column grid for short fields */}
          <div className="grid grid-cols-2 gap-3">
            {FIELDS.map(({ key, label, placeholder, required }) => (
              <div key={key} className={clsx(key === 'patient_name' || key === 'physician_signature' ? 'col-span-2' : '')}>
                <label className="text-xs text-slate-400 mb-1 block">
                  {label}{required && <span className="text-red-400 ml-1">*</span>}
                </label>
                <input
                  type="text"
                  placeholder={placeholder}
                  value={fields[key] ?? ''}
                  onChange={(e) => setFields(f => ({ ...f, [key]: e.target.value }))}
                  className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500/50 focus:bg-white/8 transition-all"
                />
              </div>
            ))}
          </div>

          {/* Textareas */}
          {[
            { label: 'Historia clinica y padecimiento actual *', value: clinicalHistory, set: setClinicalHistory, placeholder: 'Paciente masculino de 45 años con DM2 de 10 años de evolucion...' },
            { label: 'Exploracion fisica *', value: physicalExam, set: setPhysicalExam, placeholder: 'TA: 130/80 mmHg, FC: 78 lpm, Peso: 82 kg, Talla: 1.70 m...' },
            { label: 'Diagnostico (CIE-10) *', value: diagnosis, set: setDiagnosis, placeholder: 'E11.3 - Diabetes mellitus tipo 2 con complicaciones oftalmicas' },
            { label: 'Plan de tratamiento *', value: treatmentPlan, set: setTreatmentPlan, placeholder: 'Continuar Metformina 850mg c/12h, referir oftalmologia...' },
          ].map(({ label, value, set, placeholder }) => (
            <div key={label}>
              <label className="text-xs text-slate-400 mb-1 block">{label}</label>
              <textarea
                rows={3}
                placeholder={placeholder}
                value={value}
                onChange={(e) => set(e.target.value)}
                className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500/50 focus:bg-white/8 transition-all resize-none"
              />
            </div>
          ))}
        </div>

        <button
          onClick={handleAudit}
          disabled={loading}
          className={clsx(
            'w-full py-3 rounded-xl text-sm font-semibold flex items-center justify-center gap-2 transition-all duration-200',
            !loading
              ? 'bg-gradient-to-r from-emerald-500 to-teal-500 text-white hover:from-emerald-400 hover:to-teal-400 shadow-lg shadow-emerald-500/25'
              : 'bg-white/5 text-slate-500 cursor-not-allowed'
          )}
        >
          {loading ? (
            <><Loader2 size={16} className="animate-spin" /> Auditando...</>
          ) : (
            <><CheckCircle size={16} /> Auditar nota clinica</>
          )}
        </button>

        {error && (
          <div className="flex items-center gap-2 px-4 py-3 rounded-xl bg-red-500/15 border border-red-500/25 text-red-300 text-sm">
            <XCircle size={16} />{error}
          </div>
        )}
      </div>

      {/* Results panel */}
      <div className="space-y-4">
        {result ? (
          <>
            {/* Score gauge */}
            <div className={clsx('glass rounded-2xl p-5 bg-gradient-to-br to-transparent border', scoreBg,
              result.score >= 0.8 ? 'border-emerald-500/25' : result.score >= 0.6 ? 'border-amber-500/25' : 'border-red-500/25')}>
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-xs text-slate-400">Puntuacion NOM-004</p>
                  <p className={clsx('text-4xl font-bold mt-1', scoreColor)}>
                    {(result.score * 100).toFixed(0)}%
                  </p>
                </div>
                <div className={clsx('w-16 h-16 rounded-xl flex items-center justify-center',
                  result.is_compliant ? 'bg-emerald-500/20' : 'bg-red-500/20')}>
                  {result.is_compliant
                    ? <CheckCircle size={32} className="text-emerald-400" />
                    : <XCircle size={32} className="text-red-400" />}
                </div>
              </div>
              <p className={clsx('text-sm font-semibold mt-2', result.is_compliant ? 'text-emerald-300' : 'text-red-300')}>
                {result.is_compliant ? 'Nota clinica CONFORME a NOM-004' : 'Nota clinica NO CONFORME — revisar'}
              </p>
            </div>

            {/* Missing elements */}
            {result.missing_elements.length > 0 && (
              <div className="glass rounded-2xl p-4">
                <div className="flex items-center gap-2 mb-3">
                  <XCircle size={14} className="text-red-400" />
                  <p className="text-xs font-semibold text-red-300">Campos faltantes ({result.missing_elements.length})</p>
                </div>
                <div className="space-y-1.5">
                  {result.missing_elements.map((el) => (
                    <div key={el} className="flex items-center gap-2 text-xs text-slate-300">
                      <div className="w-1.5 h-1.5 rounded-full bg-red-400 flex-shrink-0" />
                      {FIELD_LABELS_ES[el] ?? el}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Warnings */}
            {result.warnings.length > 0 && (
              <div className="glass rounded-2xl p-4">
                <div className="flex items-center gap-2 mb-3">
                  <AlertTriangle size={14} className="text-amber-400" />
                  <p className="text-xs font-semibold text-amber-300">Advertencias ({result.warnings.length})</p>
                </div>
                <div className="space-y-1.5">
                  {result.warnings.map((w, i) => (
                    <div key={i} className="flex items-start gap-2 text-xs text-slate-300">
                      <div className="w-1.5 h-1.5 rounded-full bg-amber-400 flex-shrink-0 mt-1" />
                      {w}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* All good */}
            {result.missing_elements.length === 0 && result.warnings.length === 0 && (
              <div className="glass rounded-2xl p-4 flex items-center gap-3 bg-emerald-500/10 border border-emerald-500/20">
                <CheckCircle size={20} className="text-emerald-400 flex-shrink-0" />
                <p className="text-sm text-emerald-300">Todos los campos obligatorios presentes. Nota clinica completa.</p>
              </div>
            )}
          </>
        ) : (
          <div className="glass rounded-2xl p-8 flex flex-col items-center justify-center text-center min-h-[200px] text-slate-500">
            <ClipboardList size={40} className="mb-3 opacity-30" />
            <p className="text-sm">Completa los datos del expediente y presiona "Auditar" para ver el resultado de cumplimiento NOM-004.</p>
          </div>
        )}
      </div>
    </div>
  )
}
