# Video Script — RetinAI México
## MedGemma Competition 2026 | 3:00 min exactos

> **Setup antes de grabar:**
> - OBS Studio abierto, resolución 1920×1080 30fps
> - HuggingFace Space cargado en Chrome (tab 1)
> - Imagen de prueba retinal lista para subir (`test_retina.png`, grado 2 o 3)
> - JSON de benchmark abierto en un editor (tab 2) — para mostrar métricas
> - Velocidad de locución objetivo: ~150 palabras/minuto (conversacional, claro)

---

## [0:00 – 0:30] EL PROBLEMA (30 seg)

**Pantalla:** Diapositiva o pantalla negra con texto animado mientras hablas.
Puedes usar una imagen de fondo: mapa de México + íconos de ojo + diabetes.

**Narración:**
> "México tiene 14 millones y medio de personas con diabetes —
> la sexta mayor población diabética del mundo.
> Sin embargo, solo el 39% recibe el tamizaje ocular anual que recomienda la norma.
> El resultado: medio millón de casos de retinopatía diabética sin detectar cada año,
> la primera causa de ceguera en adultos en edad productiva.
> El problema no es voluntad médica — es tiempo.
> Un médico de primer nivel tiene 10 minutos por consulta
> para revisar el fondo de ojo, estructurar la nota clínica,
> verificar las guías de práctica clínica, y generar la referencia.
> RetinAI México resuelve exactamente eso."

*[0:28 — transición a demo]*

---

## [0:30 – 1:00] ARQUITECTURA EN 30 SEGUNDOS (30 seg)

**Pantalla:** Tab del Space abierto. Muestra el sidebar izquierdo con las 4 secciones.
O: diapositiva rápida con las 3 capas (5 seg) antes de entrar a la app.

**Narración:**
> "El sistema trabaja en tres capas simultáneas:
> visión — clasifica el fondo de ojo con MedGemma fine-tuned y MedSigLIP;
> documentación — transcribe la consulta y genera la nota según la NOM-004;
> y auditoría — verifica la nota contra las guías clínicas del CENETEC
> y genera el paquete FHIR para referencia a segundo nivel.
> Todo orquestado por un grafo agéntico LangGraph con diez nodos.
> Veamos en vivo."

*[1:00 — empieza el demo]*

---

## [1:00 – 1:45] DEMO EN VIVO — TAMIZAJE RETINAL (45 seg)

**Pantalla:** Tab "Tamizaje" del Space. Prepara imagen `test_retina.png` lista.

### Acciones en pantalla (sincronizadas con narración):

**[1:00]** Haz clic en el tab "Tamizaje" del sidebar.

**Narración:**
> "Médico de primer nivel, paciente diabético, 52 años.
> Subimos la imagen del fondo de ojo."

**[1:05]** Arrastra la imagen al área de drag-and-drop. Espera 2–3 segundos de inferencia.

**Narración:**
> "MedSigLIP hace el screening en menos de 100 milisegundos.
> Si detecta hallazgos, pasa a MedGemma fine-tuned para análisis detallado."

**[1:12]** El resultado aparece. Muestra con el cursor:
- El grado ICDR predicho (resalta el número, ej. "Grado 2 — Moderada")
- Las barras de probabilidad por clase
- El heatmap de atención sobre la imagen

**Narración:**
> "Grado dos — retinopatía moderada, 59% de probabilidad.
> El overlay de atención muestra exactamente qué regiones de la retina activaron el modelo:
> microaneurismas y exudados en arcada temporal superior.
> El sistema genera automáticamente el triaje:
> referencia programada en cuatro semanas."

**[1:30]** Desplaza hacia abajo para mostrar el reporte clínico generado en español.

**Narración:**
> "El reporte está en español médico mexicano, con terminología NOM-004
> y el código CIE-10 correspondiente."

*[1:45 — cambia de tab]*

---

## [1:45 – 2:20] DEMO EN VIVO — AUDITORÍA Y PIPELINE AGÉNTICO (35 seg)

**Pantalla:** Tab "Auditoría" o "Pipeline" del Space.

**[1:45]** Haz clic en tab "Pipeline" para mostrar el grafo animado LangGraph.

**Narración:**
> "La nota clínica entra al grafo agéntico.
> Diez nodos en secuencia: validación del paciente, análisis de imagen,
> transcripción del audio, estructuración de la nota,
> triaje, auditoría — aquí es donde entra MedGemma 27B."

**[1:55]** Haz clic en tab "Auditoría". Muestra el formulario de nota NOM-004.
Si ya hay una nota pre-cargada, muestra el score.

**Narración:**
> "La auditoría es híbrida: 40% determinístico —
> verifica los doce campos obligatorios de la NOM-004 —
> y 60% razonamiento clínico de MedGemma 27B
> que compara el diagnóstico con las guías CENETEC
> y detecta inconsistencias entre tratamiento y comorbilidades."

**[2:05]** Muestra el score gauge (ej. 0.84) y el checklist de items.

**Narración:**
> "Score 84 sobre 100 — aprueba el umbral de 80.
> Los campos en rojo son los que el médico debe completar.
> Si la nota falla tres veces, escala automáticamente a revisión humana."

*[2:20 — siguiente sección]*

---

## [2:20 – 2:45] EDGE + FHIR + RESULTADOS (25 seg)

**Pantalla:** Alterna entre tab "Dashboard" y terminal/JSON de resultados.

**[2:20]** Muestra el tab Dashboard con los KPIs y el mapa de triaje.

**Narración:**
> "El sistema funciona sin internet.
> MedGemma 4B cuantizado a INT4 corre en cualquier laptop con 6 gigabytes de RAM.
> Los casos se guardan en SQLite local y se sincronizan cuando hay conexión —
> diseñado para las zonas rurales donde viven los pacientes que más lo necesitan."

**[2:30]** Rápidamente muestra el benchmark JSON o una diapositiva con los números clave.

**Narración:**
> "Los resultados del fine-tuning hablan solos:
> QWK de 0.90 en APTOS 2019 — por encima del objetivo del proyecto.
> Sensibilidad del 97.8% para detección de casos normales —
> prácticamente ningún paciente sano recibe una referencia innecesaria.
> Y 83.7% de sensibilidad para urgencia: grados 3 y 4 que necesitan retinólogo esta semana."

*[2:45 — cierre]*

---

## [2:45 – 3:00] CIERRE Y CALL TO ACTION (15 seg)

**Pantalla:** Logo del proyecto o pantalla del Space con el URL visible.

**Narración:**
> "Todo el código, el modelo y los notebooks son open source bajo Apache 2.0.
> El modelo está en HuggingFace: 808Tecnologia/retinai-medgemma-r2-checkpoint.
> Con la infraestructura existente del IMSS, este sistema puede escalar
> a 60,000 tamizajes diarios y cambiar el destino visual
> de los 14 millones de mexicanos con diabetes."

*[3:00 — corte]*

---

## Notas de Producción

### Antes de grabar
- [ ] Compilar frontend: `cd frontend && npm run build`
- [ ] Levantar API local: `python app/api.py` (puerto 8080)
- [ ] O usar el Space de HuggingFace directamente (más limpio)
- [ ] Tener `test_retina.png` lista — usar imagen APTOS grado 2 o 3 para resultado interesante
- [ ] Silenciar notificaciones del sistema

### Durante la grabación
- Habla **despacio y claro** — 150 palabras/minuto
- Mueve el cursor con intención — sobre los elementos que mencionas
- No leas los números de la pantalla si ya los dices — sincroniza

### Post-producción (OBS → MP4)
- Exportar: H.264, CRF 18, resolución 1920×1080
- Subtítulos opcionales: añade texto en pantalla con los números clave
  - "14.6M diabéticos en México"
  - "QWK = 0.9002"
  - "97.8% sensibilidad screening negativo"
  - "Apache 2.0 — Open Source"
- Duración total objetivo: **2:55 – 3:00**

### Imágenes de apoyo sugeridas
- Mapa de México con puntos de clínicas IMSS (0:00–0:30)
- Diagrama de 3 capas (0:30–1:00) — puede ser el de README.md
- Overlay de heatmap en imagen retinal (1:12–1:30)
- Grafo LangGraph animado (1:45–2:05)
- Comparativa before/after de nota NOM-004 (2:05–2:20)

---

*Tiempo total estimado con este script: 2:58 — dentro del límite de 3:00*
