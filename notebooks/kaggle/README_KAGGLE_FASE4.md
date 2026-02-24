# Guía de Ejecución: Fase 4 en Kaggle

## 📋 Tabla de Contenidos
1. [Pre-requisitos](#pre-requisitos)
2. [Orden de Ejecución](#orden-de-ejecución)
3. [Instrucciones Paso a Paso](#instrucciones-paso-a-paso)
4. [Troubleshooting](#troubleshooting)

---

## Pre-requisitos

### 1. Crear Datasets en Kaggle

Antes de ejecutar los notebooks, debes subir los módulos de preprocesamiento como un Kaggle Dataset:

#### Dataset: `retinai-preprocessing`
**Contenido**:
- `image_quality.py` (desde `src/preprocessing/`)
- `augmentation.py` (desde `src/preprocessing/`)
- `prepare_dataset.py` (desde `src/preprocessing/`)

**Cómo crear**:
1. Ve a Kaggle → Your Work → Datasets → New Dataset
2. Upload los 3 archivos `.py`
3. Nombra el dataset: `retinai-preprocessing`
4. Set visibility: Private
5. Make it public o mantenerlo privado según prefieras

### 2. Datasets de Entrada Requeridos

Los notebooks utilizan estos datasets públicos de Kaggle:
- **APTOS 2019 Blindness Detection** ([link](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data))
  - Ya disponible en Kaggle, agrégalo con "Add Data"

---

## Orden de Ejecución

> [!IMPORTANT]
> Ejecutar notebooks en este orden secuencial:

```
01_quality_control_analysis.ipynb
    ↓ (genera: quality_report.csv)
02_augmentation_pipeline.ipynb
    ↓ (genera: recommended_augmentation_config.txt)
03_dataset_preparation.ipynb
    ↓ (genera: aptos_train.csv, aptos_val.csv, class_weights.json)
04_pipeline_evaluation.ipynb
    ↓ (genera: pipeline_validation_report.md)
```

Cada notebook genera outputs que son consumidos por los siguientes.

---

## Instrucciones Paso a Paso

### Notebook 01: Quality Control Analysis

**Propósito**: Analizar calidad de imágenes (blur, brightness, contrast)

**Pasos**:
1. Crear nuevo Kaggle Notebook
2. **Add Data**:
   - `aptos2019-blindness-detection` (dataset público)
   - `retinai-preprocessing` (tu dataset privado)
3. Copiar el código de `01_quality_control_analysis.ipynb`
4. **Run All**
5. **Verificar outputs**:
   - `quality_report.csv` (descargar para usar localmente o guardar como dataset)
   - `quality_summary.json`
   - `quality_distributions.png`

**Tiempo estimado**: ~10-15 min

**Guardar outputs como dataset**:
- Nombre: `retinai-quality-report`
- Archivos: `quality_report.csv`, `quality_summary.json`

---

### Notebook 02: Augmentation Pipeline

**Propósito**: Benchmarkear velocidad de diferentes configuraciones de augmentation

**Pasos**:
1. Crear nuevo Kaggle Notebook
2. **Add Data**:
   - `aptos2019-blindness-detection`
   - `retinai-preprocessing`
3. Copiar el código de `02_augmentation_pipeline.ipynb`
4. **Run All**
5. **Analizar resultados**:
   - Revisar benchmark (velocidad vs. augmentation complexity)
   - Decidir qué configuración usar (baseline/light/medium/heavy)
   - Ver `augmentation_examples.png` para validar visualmente

**Tiempo estimado**: ~5-10 min

**Output**: `recommended_augmentation_config.txt` (baseline/light/medium/heavy)

---

### Notebook 03: Dataset Preparation

**Propósito**: Crear splits train/val estratificados con filtro de calidad

**Pasos**:
1. Crear nuevo Kaggle Notebook
2. **Add Data**:
   - `aptos2019-blindness-detection`
   - `retinai-preprocessing`
   - `retinai-quality-report` (del Notebook 01)
3. Copiar el código de `03_dataset_preparation.ipynb`
4. **Run All**
5. **Verificar outputs**:
   - `aptos_train.csv` (split de entrenamiento)
   - `aptos_val.csv` (split de validación)
   - `class_weights.json` (para balanceo de clases)
   - `dataset_statistics.json`
   - `dataset_distribution.png`

**Tiempo estimado**: ~3-5 min

**Guardar outputs como dataset**:
- Nombre: `retinai-aptos-splits`
- Archivos: `aptos_train.csv`, `aptos_val.csv`, `class_weights.json`, `dataset_statistics.json`

---

### Notebook 04: Pipeline Evaluation

**Propósito**: Validar pipeline end-to-end antes de fine-tuning

**Pasos**:
1. Crear nuevo Kaggle Notebook
2. **Add Data**:
   - `aptos2019-blindness-detection`
   - `retinai-preprocessing`
   - `retinai-aptos-splits` (del Notebook 03)
3. Copiar el código de `04_pipeline_evaluation.ipynb`
4. **Run All**
5. **Revisar reporte**:
   - `pipeline_validation_report.md` (reporte completo)
   - Verificar visual inspection (grid de 50 imágenes)
   - Confirmar benchmark de velocidad (batches/sec)
   - Validar estadísticas (mean/std deben estar cerca de ImageNet)

**Tiempo estimado**: ~10-15 min

**Criterios de éxito**:
- ✅ Todas las imágenes existen y son válidas
- ✅ Distribución de clases estratificada
- ✅ Velocidad de carga >50 imágenes/seg
- ✅ Mean/Std cercanos a ImageNet: [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

---

## Troubleshooting

### Problema: "Module not found: image_quality"

**Causa**: El dataset `retinai-preprocessing` no está agregado o la ruta es incorrecta

**Solución**:
```python
import sys
sys.path.append("/kaggle/input/retinai-preprocessing")
```

Verifica que el dataset se llame exactamente `retinai-preprocessing` (sin mayúsculas ni espacios).

---

### Problema: "FileNotFoundError: quality_report.csv"

**Causa**: El Notebook 03 no puede encontrar el output del Notebook 01

**Solución**:
1. Asegúrate de haber guardado `quality_report.csv` como dataset `retinai-quality-report`
2. Agrega ese dataset en "Add Data" del Notebook 03
3. Ajusta la ruta:
   ```python
   quality_df = pd.read_csv("/kaggle/input/retinai-quality-report/quality_report.csv")
   ```

**Alternativa**: Si no tienes el quality report, el Notebook 03 puede ejecutarse sin filtrado de calidad (usará dataset completo).

---

### Problema: Velocidad de carga muy lenta

**Causa**: Configuración de DataLoader no optimizada

**Solución**:
```python
# Ajustar num_workers según tu GPU
NUM_WORKERS = 4  # Para T4, usar 2-4
BATCH_SIZE = 32  # Reducir a 16 si hay problemas de memoria
```

---

### Problema: Out of Memory (OOM)

**Causa**: Batch size muy grande o augmentation muy pesada

**Solución**:
1. Reducir `BATCH_SIZE` (32 → 16 → 8)
2. Usar configuración de augmentation más ligera (medium → light → baseline)
3. Reducir `NUM_WORKERS` (4 → 2)

---

## Siguientes Pasos (Fase 5)

Una vez completada la Fase 4, los outputs estarán listos para:

**Fase 5: Fine-tuning MedGemma 4B**
- Usar `aptos_train.csv` y `aptos_val.csv` para cargar datos
- Aplicar `class_weights.json` en la función de pérdida
- Usar la configuración de augmentation recomendada
- Estimar tiempo de entrenamiento usando el benchmark de velocidad

**Archivos necesarios para Fase 5**:
- ✅ `retinai-aptos-splits` dataset
- ✅ `class_weights.json`
- ✅ Configuración de augmentation recomendada
- ✅ Benchmark de velocidad (para estimar epochs en 12h)

---

## Checklist de Completitud

- [ ] Notebook 01 ejecutado → `quality_report.csv` generado
- [ ] Notebook 02 ejecutado → Configuración óptima seleccionada
- [ ] Notebook 03 ejecutado → Splits train/val generados
- [ ] Notebook 04 ejecutado → Pipeline validado
- [ ] Datasets de outputs guardados en Kaggle para Fase 5
- [ ] `pipeline_validation_report.md` revisado y aprobado

**Una vez completado todo**: ✅ **Fase 4 COMPLETA** → Proceder a Fase 5

---

## Recursos Adicionales

- **CLAUDE.md**: Plan completo del proyecto (15 fases)
- **implementation_plan.md**: Detalles de Fase 4
- **Documentación de módulos**:
  - `src/preprocessing/image_quality.py`: Quality checker
  - `src/preprocessing/augmentation.py`: Transforms y Dataset
  - `src/preprocessing/prepare_dataset.py`: Dataset preparation helpers
