# 🎥 SAM 3 Video Censorship Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.7+">
  <img src="https://img.shields.io/badge/CUDA-12.8%2B-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA Support">
  <img src="https://img.shields.io/badge/License-SAM%20License-blue?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/PRs-Welcome-brightgreen?style=for-the-badge" alt="PRs Welcome">
  <img src="https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

<p align="center">
  <strong>Procesamiento masivo de vídeo para privacidad automatizada</strong> utilizando el modelo de segmentación de vocabulario abierto de Meta (SAM 3) con arquitectura adaptativa a la memoria de la GPU.
</p>

<p align="center">
  <em>Detecta, rastrea y censura automáticamente rostros, matrículas, logos y cualquier concepto descrito en texto — sin entrenamiento adicional.</em>
</p>

---

## 🔥 Características Clave

| Icono | Capacidad | Descripción |
|:---:|---|---|
| 🗣️ | **Open-Vocabulary Text Prompting** | Describe lo que quieres censurar con lenguaje natural: `"face"`, `"license plate"`, `"tattoo"`. SAM 3 entiende miles de conceptos sin entrenamiento previo. |
| 🎬 | **Native Video Tracking** | Una sola prompt por frame inicial. SAM 3 propaga las máscaras frame a frame con su tracker nativo — sin re-evaluar texto en cada fotograma. |
| 🎯 | **Zero-Shot Censorship** | No necesitas dataset de entrenamiento, bounding boxes ni anotaciones manuales. Escribe el concepto y el modelo lo encuentra. |
| 🧠 | **VRAM-Adaptive Architecture** | Tres perfiles de ejecución que se adaptan dinámicamente al hardware: desde una GTX 1650 de 4 GB hasta una A100 de 80 GB sin modificar una línea de código. |
| 🎨 | **3 Efectos de Censura** | Desenfoque Gaussiano, Pixelado y Caja Negra — aplicados con alpha blending suave sobre las máscaras detectadas. |
| 🖥️ | **Dashboard Streamlit** | Interfaz web moderna con comparativa lado a lado, barra de progreso en tiempo real y descarga directa del vídeo censurado. |
| 🔊 | **Audio Preservation** | El audio original se extrae, preserva y reinyecta sin re-codificación — calidad intacta. |

---

## 🧠 Arquitectura y Adaptabilidad VRAM

El pipeline implementa un sistema de **perfiles de hardware dinámicos** (`HardwareProfile`) que ajusta tres variables críticas según la capacidad de la GPU:

1. **Precisión numérica** (`torch.float16` vs `torch.float32`) — reduce el consumo de memoria de activaciones hasta un 50%.
2. **Resolución de entrada** — re-escala los frames vía FFmpeg antes de que entren al modelo, evitando OOM en GPUs de consumo.
3. **Estrategia de garbage collection** — libera caché de CUDA de forma agresiva (cada frame) o conservadora (cada 30 frames / nunca) según el perfil.

### Tabla de Perfiles de Hardware

| Parámetro | 🟠 Gama Baja / Laptop | 🔵 Gama Media / Estándar | 🟢 Gama Alta / Servidor |
|---|:---:|:---:|:---:|
| **VRAM objetivo** | `< 6 GB` | `6 – 12 GB` | `> 12 GB` |
| **Ejemplo GPU** | GTX 1650, RTX 3050 | RTX 3060, RTX 4070 | A100, H100, RTX 4090 |
| **Precisión (`dtype`)** | `float16` | `float16` | `float32` |
| **Resolución máxima** | **720p** | **1080p** | **Nativa (4K)** |
| **Garbage Collection** | Agresiva (cada frame) | Cada 30 frames | Desactivada |
| **Velocidad relativa** | 🐢 Lenta | 🏃 Moderada | 🚀 Máxima |
| **Fidelidad visual** | Aceptable | Buena | Óptima |

> **Nota:** La detección del perfil es automática. El pipeline consulta `torch.cuda.get_device_properties(0).total_mem` al iniciar y sugiere el perfil adecuado, pero el usuario puede sobrescribirlo manualmente desde la interfaz web o la línea de comandos.

---

## 🚀 Quick Start — Instalación en 3 pasos

### Paso 1: Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/sam3-video-censorship.git
cd sam3-video-censorship
```

### Paso 2: Ejecutar el script de setup

```bash
bash setup_sam3.sh
source sam3_env/bin/activate
```

> El script verifica dependencias del sistema (`python3`, `ffmpeg`, `nvcc`), crea el entorno virtual, instala PyTorch con CUDA, clona e instala SAM 3 en modo editable, y descarga las dependencias adicionales.

### Paso 3: Autenticar en HuggingFace (obligatorio para el checkpoint)

```bash
pip install huggingface_hub
huggingface-cli login
```

> ⚠️ El checkpoint de SAM 3 requiere **solicitar acceso** en [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3). Una vez aprobado, la autenticación permite la descarga automática del modelo la primera vez que se ejecuta el pipeline.

---

## 💻 Ejemplos de Uso

### Línea de comandos

Procesar un vídeo con prompts por defecto:

```bash
python censorship_pipeline.py input_video.mp4
```

Especificar prompts de censura y ruta de salida:

```bash
python censorship_pipeline.py \
  mi_video.mp4 \
  "face, license plate, logo" \
  resultado_censurado.mp4
```

Forzar un perfil de hardware específico:

```bash
python censorship_pipeline.py \
  video_4k.mp4 \
  "person, car" \
  output.mp4 \
  high
```

Perfiles disponibles: `auto` (detección automática), `low`, `mid`, `high`.

### Interfaz Web con Streamlit

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Accede a `http://localhost:8501` y disfruta de:

- **Barra lateral:** Selector de perfil de hardware, dispositivo, checkpoint, intensidad y tipo de censura.
- **Zona principal:** Arrastra y suelta tu vídeo, escribe los prompts y pulsa "Comenzar Procesamiento".
- **Resultados:** Comparativa lado a lado del vídeo original vs censurado con botón de descarga directa.

---

## 📂 Estructura del Proyecto

```
sam3-video-censorship/
├── setup_sam3.sh              # Script de automatización del entorno
├── requirements.txt           # Dependencias Python
├── censorship_pipeline.py     # Pipeline principal (VRAM-Adaptive)
├── app.py                     # Dashboard Streamlit
├── weights/                   # Directorio para checkpoints del modelo
│   └── sam3.pt               # Se descarga automáticamente desde HF
└── README.md                  # Este archivo
```

---

## ⚙️ Requisitos del Sistema

| Dependencia | Versión mínima | Notas |
|---|---|---|
| **Python** | 3.12+ | Requerido por SAM 3 |
| **PyTorch** | 2.7+ | Con soporte CUDA |
| **CUDA Toolkit** | 12.6+ | Para aceleración GPU |
| **FFmpeg** | 5.0+ | Extracción de frames y audio |
| **Git** | 2.0+ | Clonado del repositorio SAM 3 |
| **GPU (recomendada)** | 4+ GB VRAM | Mínimo GTX 1650 |

---

## 🤝 Contribuir

¡Las contribuciones son bienvenidas! Este proyecto es open source y busca mejorar continuamente.

- 🐛 **¿Encontraste un bug?** Abre un [Issue](https://github.com/tu-usuario/sam3-video-censorship/issues) con una descripción clara y pasos para reproducirlo.
- 💡 **¿Tienes una idea?** Abre una [Discussion](https://github.com/tu-usuario/sam3-video-censorship/discussions) para proponer nuevas funcionalidades.
- 🔧 **¿Quieres contribuir código?** Haz un fork, crea una rama con tu cambio (`feature/nueva-funcionalidad`) y abre un **Pull Request**.

### Guía rápida para PRs

```bash
# 1. Fork y clona tu fork
git clone https://github.com/tu-usuario/sam3-video-censorship.git

# 2. Crea una rama
git checkout -b feature/mi-mejora

# 3. Haz tus cambios y commitea
git add .
git commit -m "feat: descripción clara del cambio"

# 4. Push y abre PR
git push origin feature/mi-mejora
```

---

## 📄 Licencia

Este proyecto utiliza **SAM 3** de Meta, que está licenciado bajo la [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).

El código de este pipeline (setup, pipeline y dashboard) se distribuye bajo la licencia **MIT**.

> El uso de los checkpoints de SAM 3 requiere aceptar los términos de la licencia de Meta. Consulta [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) para más detalles.

---

## 📚 Referencias

- **SAM 3 Paper:** [SAM 3: Segment Anything with Concepts](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/)
- **Repositorio oficial:** [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- **Demo interactiva:** [segment-anything.com](https://segment-anything.com/)
- **Checkpoints:** [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)

---

<p align="center">
  <em>Hecho con :heart: para la comunidad de visión artificial y privacidad digital.</em>
</p>

<p align="center">
  <sub>Powered by Meta SAM 3 · PyTorch · OpenCV · FFmpeg · Streamlit</sub>
</p>
