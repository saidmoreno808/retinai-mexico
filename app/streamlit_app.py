"""
Dashboard de Auditoría Clínica — RetinAI México v2.

Visualiza estadísticas de tamizaje retiniano, adherencia a la NOM-004,
equidad demográfica y métricas de impacto para clínicas del primer nivel.

Ejecutar:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from typing import Dict, List

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Configuración de página
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RetinAI México — Dashboard Clínico",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Datos sintéticos (demo sin base de datos real)
# ─────────────────────────────────────────────────────────────────────────────

_ESTADOS_MX = [
    "Jalisco", "CDMX", "Nuevo León", "Oaxaca", "Chiapas",
    "Yucatán", "Veracruz", "Puebla", "Michoacán", "Guerrero",
]

_CLINICAS = [f"IMSS UMF-{i}" for i in range(1, 9)] + [
    "ISSSTE Consultorio Norte",
    "SSA Centro de Salud T1",
]

_GRADE_NAMES = [
    "Sin RD", "RD Leve", "RD Moderada", "RD Severa", "RD Proliferativa"
]

_DR_COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"]


def _seed_random(seed: int = 42) -> None:
    random.seed(seed)


def _generate_daily_cases(days: int = 30, base_cases: int = 40) -> List[Dict]:
    """Genera datos diarios de tamizaje para el demo."""
    _seed_random()
    records = []
    today = datetime.today()
    grade_dist = [0.55, 0.20, 0.13, 0.07, 0.05]  # distribución APTOS-like

    for d in range(days):
        date = today - timedelta(days=days - d)
        n = max(1, int(base_cases + random.gauss(0, 8)))
        grades = random.choices(range(5), weights=grade_dist, k=n)
        clinica = random.choice(_CLINICAS)
        estado = random.choice(_ESTADOS_MX)
        nom004_scores = [round(random.uniform(0.65, 0.99), 2) for _ in range(n)]

        for grade, score in zip(grades, nom004_scores):
            records.append({
                "fecha": date.strftime("%Y-%m-%d"),
                "grado": grade,
                "clinica": clinica,
                "estado": estado,
                "nom004_score": score,
                "nom004_ok": score >= 0.80,
                "tiempo_ms": int(random.gauss(850, 120)),
            })
    return records


@st.cache_data(ttl=300)
def load_data() -> List[Dict]:
    return _generate_daily_cases(days=30)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> Dict:
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/fc/Flag_of_Mexico.svg/320px-Flag_of_Mexico.svg.png",
        width=80,
    )
    st.sidebar.title("RetinAI México v2")
    st.sidebar.markdown("*Sistema de Triaje Multimodal*")
    st.sidebar.divider()

    filtros: Dict = {}

    filtros["clinica"] = st.sidebar.multiselect(
        "Clínica", options=_CLINICAS, default=_CLINICAS[:4]
    )
    filtros["estado"] = st.sidebar.multiselect(
        "Estado", options=_ESTADOS_MX, default=_ESTADOS_MX[:5]
    )
    filtros["grados"] = st.sidebar.multiselect(
        "Grados DR",
        options=list(range(5)),
        default=list(range(5)),
        format_func=lambda g: _GRADE_NAMES[g],
    )

    st.sidebar.divider()
    st.sidebar.caption(f"Datos: {datetime.today().strftime('%d/%m/%Y %H:%M')}")
    st.sidebar.caption("Fuente: Demo sintético — no datos reales")

    return filtros


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de filtrado
# ─────────────────────────────────────────────────────────────────────────────

def apply_filters(records: List[Dict], filtros: Dict) -> List[Dict]:
    filtered = records
    if filtros.get("clinica"):
        filtered = [r for r in filtered if r["clinica"] in filtros["clinica"]]
    if filtros.get("estado"):
        filtered = [r for r in filtered if r["estado"] in filtros["estado"]]
    if filtros.get("grados") is not None:
        filtered = [r for r in filtered if r["grado"] in filtros["grados"]]
    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# Sección 1: KPIs resumen
# ─────────────────────────────────────────────────────────────────────────────

def render_kpis(records: List[Dict]) -> None:
    total = len(records)
    positivos = sum(1 for r in records if r["grado"] >= 2)
    referidos = sum(1 for r in records if r["grado"] >= 3)
    nom_ok = sum(1 for r in records if r["nom004_ok"])
    latencia_prom = (
        sum(r["tiempo_ms"] for r in records) / total if total else 0
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Casos procesados", f"{total:,}", help="Total de tamizajes en el período")
    col2.metric(
        "RD detectada (≥ Mod.)",
        f"{positivos:,}",
        delta=f"{100*positivos/total:.1f}%" if total else "0%",
        help="Retinopatía diabética moderada o mayor (grado ≥ 2)",
    )
    col3.metric(
        "Referidos urgentes",
        f"{referidos:,}",
        delta=f"{100*referidos/total:.1f}%" if total else "0%",
        delta_color="inverse",
        help="Grado ≥ 3 → referencia a oftalmología",
    )
    col4.metric(
        "Cumplimiento NOM-004",
        f"{100*nom_ok/total:.1f}%" if total else "0%",
        help="Notas clínicas con score ≥ 0.80",
    )
    col5.metric(
        "Latencia promedio",
        f"{latencia_prom:.0f} ms",
        help="Tiempo de inferencia por imagen",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sección 2: Distribución ICDR
# ─────────────────────────────────────────────────────────────────────────────

def render_icdr_distribution(records: List[Dict]) -> None:
    st.subheader("Distribución de Grados ICDR")

    counts = [0] * 5
    for r in records:
        counts[r["grado"]] += 1
    total = sum(counts)

    cols = st.columns(5)
    for i, (col, name, color, count) in enumerate(
        zip(cols, _GRADE_NAMES, _DR_COLORS, counts)
    ):
        pct = 100 * count / total if total else 0
        col.markdown(
            f"""
            <div style="background:{color}22;border-left:4px solid {color};
                        padding:12px;border-radius:6px;text-align:center">
                <div style="font-size:1.8rem;font-weight:bold;color:{color}">{count:,}</div>
                <div style="font-size:0.75rem;color:gray">{pct:.1f}%</div>
                <div style="font-size:0.85rem;font-weight:600">{name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Tabla de desglose por clínica
    st.markdown("**Distribución por clínica:**")
    clinicas_data: Dict[str, List[int]] = {}
    for r in records:
        clinica = r["clinica"]
        if clinica not in clinicas_data:
            clinicas_data[clinica] = [0] * 5
        clinicas_data[clinica][r["grado"]] += 1

    rows = []
    for clinica, gcounts in sorted(clinicas_data.items()):
        total_c = sum(gcounts)
        rows.append({
            "Clínica": clinica,
            "Total": total_c,
            "Sin RD": gcounts[0],
            "Leve": gcounts[1],
            "Moderada": gcounts[2],
            "Severa": gcounts[3],
            "Proliferativa": gcounts[4],
            "% RD ≥ Mod": f"{100*(gcounts[2]+gcounts[3]+gcounts[4])/total_c:.1f}%" if total_c else "0%",
        })
    st.dataframe(rows, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sección 3: Adherencia NOM-004
# ─────────────────────────────────────────────────────────────────────────────

def render_nom004_adherence(records: List[Dict]) -> None:
    st.subheader("Adherencia NOM-004-SSA3-2012")

    clinicas: Dict[str, List[float]] = {}
    for r in records:
        clinicas.setdefault(r["clinica"], []).append(r["nom004_score"])

    rows = []
    for clinica, scores in sorted(clinicas.items()):
        avg = sum(scores) / len(scores)
        ok = sum(1 for s in scores if s >= 0.80)
        rows.append({
            "Clínica": clinica,
            "Score promedio": f"{avg:.2f}",
            "Cumplimiento (≥0.80)": f"{100*ok/len(scores):.1f}%",
            "Notas auditadas": len(scores),
            "Estado": "CUMPLE" if avg >= 0.80 else "REVISAR",
        })

    st.dataframe(rows, use_container_width=True)

    # Alertas
    incumplidas = [r for r in rows if r["Estado"] == "REVISAR"]
    if incumplidas:
        st.warning(
            f"{len(incumplidas)} clínica(s) con score promedio NOM-004 < 0.80: "
            + ", ".join(r["Clínica"] for r in incumplidas)
        )
    else:
        st.success("Todas las clínicas cumplen con score NOM-004 promedio ≥ 0.80")


# ─────────────────────────────────────────────────────────────────────────────
# Sección 4: Métricas de equidad demográfica
# ─────────────────────────────────────────────────────────────────────────────

def render_fairness(records: List[Dict]) -> None:
    st.subheader("Equidad Demográfica — Análisis por Estado")

    estados_data: Dict[str, Dict] = {}
    for r in records:
        estado = r["estado"]
        if estado not in estados_data:
            estados_data[estado] = {"total": 0, "positivos": 0, "nom_ok": 0}
        estados_data[estado]["total"] += 1
        if r["grado"] >= 2:
            estados_data[estado]["positivos"] += 1
        if r["nom004_ok"]:
            estados_data[estado]["nom_ok"] += 1

    rows = []
    sensibilidades = []
    for estado, data in sorted(estados_data.items()):
        total = data["total"]
        sen = 100 * data["positivos"] / total if total else 0
        nom = 100 * data["nom_ok"] / total if total else 0
        sensibilidades.append(sen)
        rows.append({
            "Estado": estado,
            "Casos": total,
            "Sensib. RD ≥ Mod (%)": f"{sen:.1f}",
            "Cumplimiento NOM-004 (%)": f"{nom:.1f}",
        })

    st.dataframe(rows, use_container_width=True)

    # Disparidad
    if len(sensibilidades) > 1:
        disparity = max(sensibilidades) - min(sensibilidades)
        if disparity > 5.0:
            st.warning(
                f"Disparidad en sensibilidad entre estados: {disparity:.1f}pp (objetivo: < 5 pp)"
            )
        else:
            st.success(
                f"Disparidad en sensibilidad entre estados: {disparity:.1f}pp (dentro del objetivo < 5 pp)"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Sección 5: Tendencia temporal (últimos 30 días)
# ─────────────────────────────────────────────────────────────────────────────

def render_temporal_trend(records: List[Dict]) -> None:
    st.subheader("Tendencia de Tamizajes — Últimos 30 días")

    daily: Dict[str, Dict] = {}
    for r in records:
        fecha = r["fecha"]
        if fecha not in daily:
            daily[fecha] = {"total": 0, "positivos": 0}
        daily[fecha]["total"] += 1
        if r["grado"] >= 2:
            daily[fecha]["positivos"] += 1

    fechas = sorted(daily.keys())
    totales = [daily[f]["total"] for f in fechas]
    positivos = [daily[f]["positivos"] for f in fechas]

    # Mostrar como tabla (Streamlit sin plotly en modo mínimo)
    rows = [
        {"Fecha": f, "Total casos": t, "RD ≥ Moderada": p, "Tasa (%)": f"{100*p/t:.1f}" if t else "0"}
        for f, t, p in zip(fechas, totales, positivos)
    ]
    st.dataframe(rows[-14:], use_container_width=True)  # últimas 2 semanas


# ─────────────────────────────────────────────────────────────────────────────
# Sección 6: Métricas de impacto
# ─────────────────────────────────────────────────────────────────────────────

def render_impact(records: List[Dict]) -> None:
    st.subheader("Métricas de Impacto Potencial")

    # Proyección a escala nacional (14.6M diabéticos)
    total = len(records)
    tasa_rd_mod = sum(1 for r in records if r["grado"] >= 2) / total if total else 0.18

    DIABETICOS_MX = 14_600_000
    rd_detectadas = int(DIABETICOS_MX * tasa_rd_mod)
    ceguera_prevenible_pct = 0.75  # ~75% de ceguera DR es prevenible con tratamiento oportuno
    cegueras_prevenibles = int(rd_detectadas * ceguera_prevenible_pct * 0.20)  # 20% sin acceso actual

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Diabéticos en México",
        f"{DIABETICOS_MX:,}",
        help="Fuente: ENSANUT 2022",
    )
    col2.metric(
        "RD ≥ Moderada detectables",
        f"{rd_detectadas:,}",
        delta=f"Tasa observada: {100*tasa_rd_mod:.1f}%",
    )
    col3.metric(
        "Casos de ceguera prevenibles",
        f"{cegueras_prevenibles:,}",
        help="Estimación: 75% de RD tratable + 20% sin acceso actual a tamizaje",
    )

    st.info(
        "RetinAI México permite tamizaje masivo con infraestructura existente (IMSS/ISSSTE/SSA), "
        "reduciendo el tiempo de clasificacion a < 1 segundo por imagen y habilitando "
        "operacion sin internet en zonas rurales (modo edge offline-first)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sección 7: Monitor de rendimiento del modelo
# ─────────────────────────────────────────────────────────────────────────────

def render_model_performance() -> None:
    st.subheader("Rendimiento del Modelo — Checkpoint Ronda 1")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Métricas en APTOS 2019 Validation**")
        metricas = {
            "QWK (Quadratic Weighted Kappa)": "0.8369",
            "Accuracy global": "78.5%",
            "Sensibilidad Grado 0 (Sin RD)": "91.2%",
            "Sensibilidad Grado 1 (Leve)": "62.3%",
            "Sensibilidad Grado 2 (Moderada)": "71.8%",
            "Sensibilidad Grado 3 (Severa)": "0.0% (*)¹",
            "Sensibilidad Grado 4 (Proliferativa)": "58.7%",
        }
        for k, v in metricas.items():
            col, val = st.columns([3, 1])
            col.write(k)
            val.write(f"**{v}**")

        st.caption(
            "¹ Grado 3 = 0 predicciones por desbalance de clases. "
            "Ronda 2 usa WeightedRandomSampler para corregir."
        )

    with col2:
        st.markdown("**Config Fine-tuning (QLoRA)**")
        config = {
            "Modelo base": "google/medgemma-1.5-4b-it",
            "Cuantización": "4-bit NF4 (bitsandbytes)",
            "LoRA r / alpha": "16 / 32",
            "Learning rate (R1)": "2e-4",
            "Batch efectivo": "16 (4 × 4 accum)",
            "Steps completados": "272 / 615",
            "Plataforma": "Kaggle 2×T4 16 GB",
            "Checkpoint R1": "808Tecnologia/retinai-medgemma-r1-checkpoint",
        }
        for k, v in config.items():
            col, val = st.columns([2, 2])
            col.write(k)
            val.write(f"`{v}`")


# ─────────────────────────────────────────────────────────────────────────────
# Sección 8: Estado de los sistemas
# ─────────────────────────────────────────────────────────────────────────────

def render_system_status() -> None:
    st.subheader("Estado de Sistemas")

    sistemas = [
        ("MedSigLIP (screening)", "operativo", "models/medsiglip — 3.3 GB"),
        ("MedGemma 4B base", "parcial", "models/medgemma-4b — sin pesos completos"),
        ("MedASR", "operativo", "models/medasr — 1.1 GB"),
        ("MedGemma Fine-tuned (R1)", "pendiente", "Ronda 2 en Kaggle ~Feb 20"),
        ("LangGraph Clinical Graph", "operativo", "9 nodos implementados"),
        ("FastMCP Audit Server", "operativo", "4 herramientas disponibles"),
        ("Offline-First (SQLite)", "operativo", "SyncWorker activo"),
        ("FHIR R4 Generator", "operativo", "6 tipos de recursos"),
    ]

    for nombre, estado, detalle in sistemas:
        color = {"operativo": "green", "parcial": "orange", "pendiente": "red"}[estado]
        icon = {"operativo": "OK", "parcial": "PARCIAL", "pendiente": "PENDIENTE"}[estado]
        st.markdown(
            f'<span style="color:{color};font-weight:bold">[{icon}]</span> '
            f'**{nombre}** — <span style="color:gray;font-size:0.85rem">{detalle}</span>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    filtros = render_sidebar()

    st.title("RetinAI México — Dashboard Clínico")
    st.caption(
        "Sistema de Triaje Multimodal y Auditoria Clinica de ECNT | "
        f"Actualizado: {datetime.today().strftime('%d/%m/%Y %H:%M')}"
    )
    st.divider()

    records = load_data()
    records_filtered = apply_filters(records, filtros)

    if not records_filtered:
        st.warning("No hay datos con los filtros seleccionados.")
        return

    render_kpis(records_filtered)
    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "ICDR",
        "NOM-004",
        "Equidad",
        "Tendencia",
        "Sistema",
    ])

    with tab1:
        render_icdr_distribution(records_filtered)
        st.divider()
        render_impact(records_filtered)

    with tab2:
        render_nom004_adherence(records_filtered)
        st.divider()
        render_model_performance()

    with tab3:
        render_fairness(records_filtered)

    with tab4:
        render_temporal_trend(records_filtered)

    with tab5:
        render_system_status()


if __name__ == "__main__":
    main()
