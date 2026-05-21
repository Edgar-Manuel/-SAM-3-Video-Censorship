"""
app.py — VRAM-Adaptive Streamlit Dashboard for SAM 3 Video Censorship Pipeline

Modern, production-ready UI with hardware profile selection that dynamically
adapts precision, memory management, and resolution to GPU capabilities.
"""

import gc
import os
import shutil
import tempfile

import streamlit as st
import torch

from censorship_pipeline import (
    HARDWARE_PROFILES,
    HIGH_END_PROFILE,
    LOW_END_PROFILE,
    MID_RANGE_PROFILE,
    HardwareProfile,
    VideoCensorshipPipeline,
    auto_select_profile,
    detect_gpu_vram_gb,
    get_video_fps,
)

# ====================================================================== #
#  Page configuration
# ====================================================================== #

st.set_page_config(
    page_title="SAM 3 Video Censorship",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ====================================================================== #
#  Custom CSS — Modern dark theme
# ====================================================================== #

st.markdown(
    """
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #e0e0ff;
        font-weight: 700;
    }

    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6366f1, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }

    .video-label {
        font-size: 1.15rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 0.5rem;
        padding: 0.5rem 1rem;
        background: rgba(255, 255, 255, 0.04);
        border-radius: 10px;
        display: inline-block;
    }
    .video-label-original {
        border-left: 4px solid #6366f1;
    }
    .video-label-censored {
        border-left: 4px solid #22c55e;
    }

    .success-banner {
        padding: 1rem 1.5rem;
        background: rgba(34, 197, 94, 0.1);
        border: 1px solid rgba(34, 197, 94, 0.3);
        border-radius: 12px;
        color: #86efac;
        font-weight: 600;
        margin-bottom: 1.5rem;
    }

    .profile-card {
        padding: 0.75rem 1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }
    .profile-low {
        background: rgba(251, 146, 60, 0.08);
        border: 1px solid rgba(251, 146, 60, 0.25);
        color: #fdba74;
    }
    .profile-mid {
        background: rgba(96, 165, 250, 0.08);
        border: 1px solid rgba(96, 165, 250, 0.25);
        color: #93c5fd;
    }
    .profile-high {
        background: rgba(52, 211, 153, 0.08);
        border: 1px solid rgba(52, 211, 153, 0.25);
        color: #6ee7b7;
    }

    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input {
        background-color: rgba(255, 255, 255, 0.05);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #6366f1, #a78bfa);
    }
</style>
""",
    unsafe_allow_html=True,
)

# ====================================================================== #
#  Session state initialization
# ====================================================================== #

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "input_video_path" not in st.session_state:
    st.session_state.input_video_path = None
if "output_video_path" not in st.session_state:
    st.session_state.output_video_path = None
if "processing_done" not in st.session_state:
    st.session_state.processing_done = False
if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = None

# ====================================================================== #
#  SIDEBAR — Hardware Profile + Model Configuration
# ====================================================================== #

with st.sidebar:
    st.markdown("## :shield: Configuración")
    st.divider()

    # --- Hardware Profile Selector ---
    st.markdown("### :gpu: Perfil de Hardware")

    vram_gb = detect_gpu_vram_gb()
    auto_profile = auto_select_profile()

    profile_labels = {
        "low": LOW_END_PROFILE.label,
        "mid": MID_RANGE_PROFILE.label,
        "high": HIGH_END_PROFILE.label,
    }

    selected_profile_key = st.selectbox(
        "Capacidad de la GPU",
        options=["low", "mid", "high"],
        index=["low", "mid", "high"].index(
            "low" if vram_gb < 6.0 else ("mid" if vram_gb <= 12.0 else "high")
        ) if vram_gb > 0 else 0,
        format_func=lambda k: profile_labels[k],
        help="Selecciona el perfil que mejor se adapte a tu tarjeta gráfica.",
    )

    active_profile: HardwareProfile = HARDWARE_PROFILES[selected_profile_key]

    # Profile detail cards
    if selected_profile_key == "low":
        st.markdown(
            '<div class="profile-card profile-low">'
            ":zap: <b>Gama Baja / Laptop</b><br>"
            "• Precisión: <b>FP16</b> (media)<br>"
            "• Resolución máx: <b>720p</b><br>"
            "• GC: Agresiva (cada frame)<br>"
            "• VRAM recomendada: <b>< 6 GB</b>"
            "</div>",
            unsafe_allow_html=True,
        )
    elif selected_profile_key == "mid":
        st.markdown(
            '<div class="profile-card profile-mid">'
            ":computer: <b>Gama Media / Estándar</b><br>"
            "• Precisión: <b>FP16</b> (media)<br>"
            "• Resolución máx: <b>1080p</b><br>"
            "• GC: Cada 30 frames<br>"
            "• VRAM recomendada: <b>6-12 GB</b>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="profile-card profile-high">'
            ":rocket: <b>Gama Alta / Servidor</b><br>"
            "• Precisión: <b>FP32</b> (completa)<br>"
            "• Resolución máx: <b>Nativa (4K)</b><br>"
            "• GC: Desactivada (máx. velocidad)<br>"
            "• VRAM recomendada: <b>> 12 GB</b>"
            "</div>",
            unsafe_allow_html=True,
        )

    if vram_gb > 0:
        st.caption(f"VRAM detectada: {vram_gb:.1f} GB — Perfil auto-sugerido: {profile_labels[[k for k, p in HARDWARE_PROFILES.items() if p == auto_profile][0]]}")
    else:
        st.caption("Sin GPU detectada — ejecutando en modo CPU.")

    st.divider()

    # --- Device selector ---
    device_options = ["cuda" if torch.cuda.is_available() else "cpu"]
    if "cpu" not in device_options:
        device_options.append("cpu")
    if "cuda" not in device_options:
        device_options.insert(0, "cuda")
    device_options = list(dict.fromkeys(device_options))
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = st.selectbox(
        "Dispositivo de inferencia",
        options=device_options,
        index=device_options.index(default_device),
        help="GPU (CUDA) para máxima velocidad o CPU para compatibilidad.",
    )

    # --- Checkpoint path ---
    default_checkpoint = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "weights", "sam3.pt"
    )
    checkpoint_path = st.text_input(
        "Ruta del checkpoint",
        value=default_checkpoint,
        help="Ruta local al archivo .pt del modelo SAM 3. Si no existe, se descargará automáticamente de HuggingFace (requiere autenticación previa).",
    )

    if not os.path.isfile(checkpoint_path):
        st.caption(
            ":warning: Checkpoint no encontrado localmente. Se descargará de HuggingFace la primera vez."
        )

    st.divider()

    # --- Censorship settings ---
    st.markdown("### :art: Efectos de Censura")

    blur_kernel = st.slider(
        "Intensidad del Desenfoque",
        min_value=5,
        max_value=105,
        value=25,
        step=2,
        help="Tamaño del kernel de efecto. Valores más altos = censura más intensa.",
    )

    censorship_type = st.selectbox(
        "Tipo de Censura",
        options=["gaussian_blur", "pixelate", "black_box"],
        format_func=lambda x: {
            "gaussian_blur": "Desenfoque Gaussiano",
            "pixelate": "Pixelado",
            "black_box": "Caja Negra",
        }[x],
        help="Efecto visual aplicado sobre las regiones detectadas.",
    )

    st.divider()

    # --- GPU info ---
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        st.success(f"GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
    else:
        st.warning("Ejecutando en CPU. El procesamiento será significativamente más lento.")

# ====================================================================== #
#  MAIN AREA
# ====================================================================== #

st.markdown('<p class="main-title">SAM 3 Video Censorship</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Protege la privacidad en tus vídeos con segmentación inteligente impulsada por IA. '
    "Detecta y censura automáticamente objetos, rostros, matrículas y más.</p>",
    unsafe_allow_html=True,
)

# Two-column layout for upload and prompts
col_upload, col_prompt = st.columns([1.2, 1])

with col_upload:
    st.markdown("### :paperclip: Subir Vídeo")
    uploaded_file = st.file_uploader(
        "Arrastra y suelta tu vídeo aquí, o haz clic para seleccionar",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        label_visibility="collapsed",
    )

with col_prompt:
    st.markdown("### :pencil: Prompts de Texto")
    text_prompts = st.text_input(
        label="Objetos a censurar (separados por comas)",
        placeholder="face, license plate, logo, tattoo",
        label_visibility="collapsed",
    )
    st.caption(
        ":information_source: Escribe los conceptos que SAM 3 debe detectar y censurar en el vídeo."
    )

# ====================================================================== #
#  PROCESSING BUTTON
# ====================================================================== #

can_process = uploaded_file is not None and text_prompts.strip() != ""

st.markdown("<br>", unsafe_allow_html=True)

process_btn = st.button(
    ":rocket: Comenzar Procesamiento",
    type="primary",
    use_container_width=True,
    disabled=not can_process,
)

if process_btn:
    temp_dir = tempfile.mkdtemp(prefix="sam3_app_")
    st.session_state.temp_dir = temp_dir

    input_path = os.path.join(temp_dir, "input_video.mp4")
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    output_path = os.path.join(temp_dir, "censored_output.mp4")

    prompt_list = [p.strip() for p in text_prompts.split(",") if p.strip()]

    effective_checkpoint = checkpoint_path if os.path.isfile(checkpoint_path) else None

    progress_bar = st.progress(0, text="Iniciando pipeline...")
    status_placeholder = st.empty()

    try:
        with st.spinner("Cargando modelo SAM 3 en GPU... Esto puede tardar unos segundos."):
            status_placeholder.info(":gear: Inicializando modelo SAM 3...")

            pipeline = VideoCensorshipPipeline(
                sam3_checkpoint=effective_checkpoint,
                device=device,
                hardware_profile=active_profile,
            )
            st.session_state.pipeline = pipeline
            progress_bar.progress(10, text="Modelo cargado correctamente.")

        status_placeholder.info(":microphone: Extrayendo audio y frames del vídeo...")
        audio_path, frame_dir = pipeline.extract_audio_and_frames(input_path)
        progress_bar.progress(25, text="Audio y frames extraídos.")

        fps = get_video_fps(input_path)

        total_frames_ref = [0]

        def update_progress(current: int, total: int) -> None:
            total_frames_ref[0] = total
            pct = 25 + int(55 * current / max(total, 1))
            progress_bar.progress(pct, text=f"Procesando frame {current}/{total} con SAM 3...")

        status_placeholder.info(
            f":brain: Procesando frames con SAM 3 — Detectando: **{', '.join(prompt_list)}**..."
        )
        processed_dir = pipeline.process_video(
            frame_dir=frame_dir,
            text_prompts=prompt_list,
            intensity=blur_kernel,
            censorship_type=censorship_type,
            progress_callback=update_progress,
        )
        progress_bar.progress(80, text="Frames procesados con éxito.")

        status_placeholder.info(":film_projector: Reensamblando vídeo final con audio original...")
        pipeline.assemble_final_video(
            processed_frame_dir=processed_dir,
            audio_path=audio_path,
            output_path=output_path,
            fps=fps,
        )
        progress_bar.progress(100, text="Procesamiento completado.")

        status_placeholder.success(":white_check_mark: ¡Vídeo censurado generado correctamente!")

        st.session_state.input_video_path = input_path
        st.session_state.output_video_path = output_path
        st.session_state.processing_done = True

    except Exception as e:
        progress_bar.empty()
        status_placeholder.empty()
        st.error(f":x: Error durante el procesamiento:\n\n```\n{str(e)}\n```")
        st.exception(e)

        if st.session_state.temp_dir and os.path.exists(st.session_state.temp_dir):
            shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
            st.session_state.temp_dir = None

# ====================================================================== #
#  RESULTS — Side-by-side comparison
# ====================================================================== #

if st.session_state.processing_done and st.session_state.output_video_path:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="success-banner">:tada: Procesamiento completado — Compara el resultado abajo</div>',
        unsafe_allow_html=True,
    )

    col_original, col_censored = st.columns(2)

    with col_original:
        st.markdown(
            '<p class="video-label video-label-original">:film_frames: Vídeo Original</p>',
            unsafe_allow_html=True,
        )
        if st.session_state.input_video_path and os.path.exists(
            st.session_state.input_video_path
        ):
            st.video(st.session_state.input_video_path)
        else:
            st.warning("El vídeo original ya no está disponible (temporal eliminado).")

    with col_censored:
        st.markdown(
            '<p class="video-label video-label-censored">:shield: Vídeo Censurado</p>',
            unsafe_allow_html=True,
        )
        if st.session_state.output_video_path and os.path.exists(
            st.session_state.output_video_path
        ):
            st.video(st.session_state.output_video_path)

            with open(st.session_state.output_video_path, "rb") as f:
                video_bytes = f.read()

            st.download_button(
                label=":arrow_down: Descargar Vídeo Censurado (.mp4)",
                data=video_bytes,
                file_name="censored_video.mp4",
                mime="video/mp4",
                type="primary",
                use_container_width=True,
            )
        else:
            st.warning("El vídeo censurado ya no está disponible (temporal eliminado).")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button(":broom: Limpiar archivos temporales", use_container_width=True):
        if st.session_state.temp_dir and os.path.exists(st.session_state.temp_dir):
            shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
        st.session_state.input_video_path = None
        st.session_state.output_video_path = None
        st.session_state.processing_done = False
        st.session_state.temp_dir = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        st.rerun()

# ====================================================================== #
#  Footer
# ====================================================================== #

st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.markdown(
    '<p style="text-align: center; color: #475569; font-size: 0.85rem;">'
    "SAM 3 Video Censorship Dashboard — VRAM-Adaptive — Powered by Meta SAM 3 + OpenCV + Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
