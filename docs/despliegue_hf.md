# Guía de Despliegue en Hugging Face Spaces (React + FastAPI vía Docker)

Dado que los archivos del fine-tuning ya se encuentran en Hugging Face Hub, el proceso de despliegue se simplifica a la creación y sincronización del Space utilizando la infraestructura Docker pre-configurada.

Esta guía asume que cuentas con el frontend desarrollado en React (dentro de `frontend/`) y el backend en FastAPI (`app/api.py`).

---

## Requisitos Previos

1.  Asegúrate de tener instalado el paquete `huggingface_hub` en tu entorno de Python local:
    ```bash
    pip install huggingface_hub python-dotenv
    ```
2.  Verifica que el archivo `.env` exista en la raíz de tu proyecto (junto a `pyproject.toml`) y tenga los valores correctos:
    ```env
    HF_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    HF_USERNAME=tu_usuario_de_hf
    HF_MODEL_REPO=tu_usuario_de_hf/retinai-medgemma-dr-mexico
    HF_SPACE_REPO=tu_usuario_de_hf/retinai-mexico-app
    ```
    *Nota: Tu `HF_TOKEN` debe ser un token con permisos de **escritura (Write)** generado desde tu configuración de cuenta en Hugging Face (Settings > Access Tokens).*

---

## Paso 1: Ejecutar el Script de Despliegue

La configuración del proyecto utiliza un script maestro que orquesta la creación del Space en Hugging Face y sube todos los archivos necesarios para que la compilación (build) de React y Python ocurra en sus servidores.

1.  Abre una terminal o PowerShell en la carpeta raíz del proyecto.
2.  Ejecuta el siguiente comando para crear o actualizar únicamente el Space, omitiendo el proceso de subida del modelo:

    ```bash
    python scripts/deploy_to_hf.py --create_space
    ```

### ¿Qué ocurre internamente en este comando?
- El script lee tu configuración del `.env`.
- Crea un nuevo Space en Hugging Face configurado con `sdk: docker`.
- Sube todos los archivos del código fuente, excluyendo carpetas pesadas innecesarias y credenciales (`node_modules/`, `models/`, `.git/`, `.env`, datos locales, etc.) para que la transferencia sea rápida.
- Hugging Face arranca el proceso de la nube: lee el `Dockerfile`, compila tu aplicación React (`npm run build`), instala las librerías de Python e inicia el servidor en el puerto `8080`.

---

## Paso 2: Verificar el Build en Hugging Face

1.  Al finalizar el script, la consola imprimirá un enlace a tu Space (ej. `https://huggingface.co/spaces/tu_usuario_de_hf/retinai-mexico-app`). Haz clic en él o cópialo en tu navegador.
2.  Notarás que el estado de tu Space estará en **"Building"** (Construyendo).
3.  Este proceso toma desde varios minutos hasta unos 10 o 15 minutos en completarse, dependiendo de los recursos de la cuenta gratuita. Durante el build, el sistema estará ejecutando el proceso _multi-stage_ de Docker detallado previamente.
4.  Para ver el progreso de la nube, puedes ir a los logs del Space (el ícono superior derecho de consola cerca del estado "Building").
5.  Una vez finalizado este proceso, el estado cambiará a **"Running"** de forma automática y se iluminará en verde.

---

## Paso 3: Interactúa con la Aplicación React

- Desde que tu estado cambia a "Running", verás que la página de tu Space cargará el frontend pulido en React.
- La aplicación servirá tanto como la interfaz visual para los usuarios como tu propio sistema de pruebas directo interactuando con los modelos.
- Realiza una prueba manual subiendo la imagen `test_retina.png` incluida en la raíz. Selecciona un triage, revisa resultados en la pantalla, evalúa todo el funcionamiento de la nota clínica interactuando con las métricas de las Guías de Práctica Clínica y asegúrate que el comportamiento es el deseado.

---

## Paso 4: Grabación del Video Demo (Competencia)

Dado que la competición requiere un video de máximo 3 minutos de duración y la interfaz principal debe resaltar el modelo en ejecución, utiliza este Space (React + FastAPI) como protagonista.

La estructura recomendada para grabar tu demostración es la siguiente:

1.  **[0:00 - 0:30] Presentación Práctica de la Problemática** (Diabetes y falta de revisión a tiempo, uso de recursos reducidos).
2.  **[0:30 - 1:00] Arquitectura de la Solución (3 Capas)** (Lectura rápida del planteamiento de 3 capas + Normativa).
3.  **[1:00 - 1:45] Frontend React interactivo - "Tamizaje"** _(Protagonista)_
    - Carga la imagen de un fondo de ojo en la plataforma.
    - Demuestra en pantalla el filtro dinámico y el Heatmap de Atención visual.
    - Ejecuta el modelo haciendo énfasis visual en los resultados (Grado ICDR, Confianza, Reporte clínico básico).
4.  **[1:45 - 2:20] Frontend React interactivo - "Auditoría Clínica (NOM-004)"**
    - Despliega una nota del paciente generada y analiza los campos validando su determinismo + modelos de Razonamiento (MedGemma).
    - Muestra los resultados sobre las Guías de Práctica Clínica y en general el flujo del triage médico real.
5.  **[2:20 - 2:40] FHIR R4 Y Flujo al Expediente Clínico**
    - Muestra la vista que genera los resultados de interoperabilidad FHIR R4 (para un caso offline primero en SQLite, o directo en base de datos PostgreSQL si así lo adaptaste).
6.  **[2:40 - 3:00] Despedida y Open Source** (Rápido cierre invitando a replicar la solución, licencia Apache 2).

Recuerda grabar todo usando resolución de *1920x1080 (30fps)* y software gratuito fácil de usar como **OBS Studio**.
