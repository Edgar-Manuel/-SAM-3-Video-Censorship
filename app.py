"""
app.py — VRAM-Adaptive Streamlit Dashboard for SAM 3 Video Censorship Pipeline

Production-ready UI with hardware profile selection that dynamically adapts
precision, memory management, and resolution to GPU capabilities.
"""

from __future__ import annotations

import gc
import html
import logging
import os
import re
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

_log = logging.getLogger(__name__)

# ── Security constants ────────────────────────────────────────────────────── #

# Checkpoint files must reside inside the weights/ directory.
# This prevents path-traversal attacks via the UI checkpoint field.
_WEIGHTS_DIR: str = os.path.realpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
)

# Maximum video upload size (bytes). Rejects oversized files before writing to disk.
_MAX_UPLOAD_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB

# Text-prompt validation — allows Unicode letters, digits, spaces and common punctuation.
# Rejects angle brackets, backticks, dollar signs and other HTML/shell-sensitive chars.
_PROMPT_SAFE_RE = re.compile(r"^[^\x00\r\n<>`$|;&{}\\]+$")
_MAX_PROMPTS: int = 20
_MAX_PROMPT_LEN: int = 200

# ── Page configuration ────────────────────────────────────────────────────── #

st.set_page_config(
    page_title="SAM 3 Video Censorship",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────── #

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
    section[data-testid="stSidebar"] .stMarkdown h2 { color: #e0e0ff; font-weight: 700; }
    .main-title {
        font-size: 2.8rem; font-weight: 800;
        background: linear-gradient(90deg, #6366f1, #a78bfa, #c084fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .subtitle { color: #94a3b8; font-size: 1.1rem; margin-bottom: 1.5rem; }
    .video-label {
        font-size: 1.15rem; font-weight: 600; color: #e2e8f0;
        margin-bottom: 0.5rem; padding: 0.5rem 1rem;
        background: rgba(255,255,255,0.04); border-radius: 10px; display: inline-block;
    }
    .video-label-original  { border-left: 4px solid #6366f1; }
    .video-label-censored  { border-left: 4px solid #22c55e; }
    .success-banner {
        padding: 1rem 1.5rem;
        background: rgba(34,197,94,0.1); border: 1px solid rgba(34,197,94,0.3);
        border-radius: 12px; color: #86efac; font-weight: 600; margin-bottom: 1.5rem;
    }
    .profile-card { padding: 0.75rem 1rem; border-radius: 10px; margin-bottom: 0.5rem; font-size: 0.85rem; }
    .profile-low  { background: rgba(251,146,60,0.08);  border: 1px solid rgba(251,146,60,0.25);  color: #fdba74; }
    .profile-mid  { background: rgba(96,165,250,0.08);  border: 1px solid rgba(96,165,250,0.25);  color: #93c5fd; }
    .profile-high { background: rgba(52,211,153,0.08);  border: 1px solid rgba(52,211,153,0.25);  color: #6ee7b7; }
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input {
        background-color: rgba(255,255,255,0.05); color: #e2e8f0;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .stSlider > div > div > div > div { background: linear-gradient(90deg, #6366f1, #a78bfa); }
</style>
""",
    unsafe_allow_html=True,
)

# ── Helpers ───────────────────────────────────────────────────────────────── #

def _validate_checkpoint_path(raw: str) -> str | None:
    """Return the resolved checkpoint path only if it lives inside *_WEIGHTS_DIR*.

    Rejects symlink escapes, ``..`` traversal, and absolute paths to other locations,
    preventing arbitrary-file reads and unsafe torch.load calls on attacker-supplied files.
    """
    if not raw or not raw.strip():
        return None
    resolved = os.path.realpath(os.path.abspath(raw.strip()))
    weights_root = _WEIGHTS_DIR + os.sep
    if resolved != _WEIGHTS_DIR and not resolved.startswith(weights_root):
        return None  # silently reject paths outside the allowed directory
    return resolved if os.path.isfile(resolved) else None


def _sanitize_prompts(raw: str) -> list[str]:
    """Parse and validate comma-separated text prompts from user input.

    Raises ValueError with a user-friendly message on invalid input.
    """
    if len(raw) > 2000:
        raise ValueError("Prompt string exceeds the maximum allowed length (2000 chars).")
    if not _PROMPT_SAFE_RE.match(raw):
        raise ValueError(
            "Prompts contain invalid characters. "
            "Avoid: < > ` $ | ; & { } \\ and control characters."
        )
    prompts = [p.strip() for p in raw.split(",") if p.strip()]
    if not prompts:
        raise ValueError("Please enter at least one non-empty prompt.")
    if len(prompts) > _MAX_PROMPTS:
        raise ValueError(f"Too many prompts: maximum {_MAX_PROMPTS} allowed.")
    for p in prompts:
        if len(p) > _MAX_PROMPT_LEN:
            raise ValueError(
                f"Prompt too long: {p[:40]!r}… "
                f"(max {_MAX_PROMPT_LEN} characters per prompt)."
            )
    return prompts


# ── Session state ─────────────────────────────────────────────────────────── #

_DEFAULTS: dict = {
    "input_video_path": None,
    "output_video_path": None,
    "processing_done": False,
    "temp_dir": None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── SIDEBAR — Hardware Profile + Model Configuration ──────────────────────── #

with st.sidebar:
    st.markdown("## :shield: Configuración")
    st.divider()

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
        index=(
            ["low", "mid", "high"].index(
                "low" if vram_gb < 6.0 else ("mid" if vram_gb <= 12.0 else "high")
            )
            if vram_gb > 0
            else 0
        ),
        format_func=lambda k: profile_labels[k],
        help="Selecciona el perfil que mejor se adapte a tu tarjeta gráfica.",
    )

    active_profile: HardwareProfile = HARDWARE_PROFILES[selected_profile_key]

    _profile_cards = {
        "low": (
            "profile-low",
            ":zap: <b>Gama Baja / Laptop</b><br>"
            "• Precisión: <b>FP16</b><br>• Resolución máx: <b>720p</b><br>"
            "• GC: Agresiva (cada frame)<br>• VRAM: <b>&lt; 6 GB</b>",
        ),
        "mid": (
            "profile-mid",
            ":computer: <b>Gama Media / Estándar</b><br>"
            "• Precisión: <b>FP16</b><br>• Resolución máx: <b>1080p</b><br>"
            "• GC: Cada 30 frames<br>• VRAM: <b>6-12 GB</b>",
        ),
        "high": (
            "profile-high",
            ":rocket: <b>Gama Alta / Servidor</b><br>"
            "• Precisión: <b>FP32</b><br>• Resolución máx: <b>Nativa (4K)</b><br>"
            "• GC: Desactivada<br>• VRAM: <b>&gt; 12 GB</b>",
        ),
    }
    css_cls, card_html = _profile_cards[selected_profile_key]
    st.markdown(
        f'<div class="profile-card {css_cls}">{card_html}</div>',
        unsafe_allow_html=True,
    )

    if vram_gb > 0:
        auto_key = next(k for k, p in HARDWARE_PROFILES.items() if p == auto_profile)
        st.caption(
            f"VRAM detectada: {vram_gb:.1f} GB — Perfil auto-sugerido: {profile_labels[auto_key]}"
        )
    else:
        st.caption("Sin GPU detectada — ejecutando en modo CPU.")

    st.divider()

    # Device selector
    device_options: list[str] = []
    if torch.cuda.is_available():
        device_options.append("cuda")
    device_options.append("cpu")
    default_device = device_options[0]

    device = st.selectbox(
        "Dispositivo de inferencia",
        options=device_options,
        index=0,
        help="GPU (CUDA) para máxima velocidad o CPU para compatibilidad.",
    )

    # Checkpoint path — restricted to weights/ for security
    default_checkpoint = os.path.join(_WEIGHTS_DIR, "sam3.pt")
    raw_checkpoint = st.text_input(
        "Ruta del checkpoint",
        value=default_checkpoint,
        help=(
            "Ruta local al archivo .pt del modelo SAM 3 dentro de la carpeta weights/. "
            "Si no existe, se descargará automáticamente de HuggingFace."
        ),
    )

    effective_checkpoint = _validate_checkpoint_path(raw_checkpoint)
    if not effective_checkpoint:
        if raw_checkpoint.strip():
            resolved = os.path.realpath(os.path.abspath(raw_checkpoint.strip()))
            if not resolved.startswith(_WEIGHTS_DIR + os.sep):
                st.warning(
                    ":lock: La ruta del checkpoint debe estar dentro de la carpeta `weights/`. "
                    "Se usará descarga automática desde HuggingFace."
                )
            else:
                st.caption(
                    ":warning: Checkpoint no encontrado. "
                    "Se descargará de HuggingFace la primera vez."
                )
        else:
            st.caption(
                ":warning: Checkpoint no encontrado. "
                "Se descargará de HuggingFace la primera vez."
            )

    st.divider()

    # Censorship settings
    st.markdown("### :art: Efectos de Censura")

    blur_kernel = st.slider(
        "Intensidad del Desenfoque",
        min_value=5,
        max_value=105,
        value=25,
        step=2,
        help="Tamaño del kernel. Valores más altos = censura más intensa.",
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

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        st.success(f"GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
    else:
        st.warning("Ejecutando en CPU. El procesamiento será significativamente más lento.")

# ── MAIN AREA ─────────────────────────────────────────────────────────────── #

st.markdown('<p class="main-title">SAM 3 Video Censorship</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">'
    "Protege la privacidad en tus vídeos con segmentación inteligente impulsada por IA. "
    "Detecta y censura automáticamente objetos, rostros, matrículas y más."
    "</p>",
    unsafe_allow_html=True,
)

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
    text_prompts_raw = st.text_input(
        label="Objetos a censurar (separados por comas)",
        placeholder="face, license plate, logo, tattoo",
        label_visibility="collapsed",
    )
    st.caption(
        ":information_source: Escribe los conceptos que SAM 3 debe detectar y censurar."
    )

# ── PROCESSING BUTTON ─────────────────────────────────────────────────────── #

can_process = uploaded_file is not None and bool(text_prompts_raw.strip())

st.markdown("<br>", unsafe_allow_html=True)
process_btn = st.button(
    ":rocket: Comenzar Procesamiento",
    type="primary",
    use_container_width=True,
    disabled=not can_process,
)

if process_btn:
    # Validate prompts before touching the filesystem
    try:
        prompt_list = _sanitize_prompts(text_prompts_raw)
    except ValueError as exc:
        st.error(f":x: Prompts inválidos: {exc}")
        st.stop()

    # Reject oversized uploads before writing to disk
    if uploaded_file.size > _MAX_UPLOAD_BYTES:
        st.error(
            f":x: El archivo es demasiado grande "
            f"({uploaded_file.size / 1e9:.1f} GB). "
            f"Máximo permitido: {_MAX_UPLOAD_BYTES // (1024**3)} GB."
        )
        st.stop()

    temp_dir = tempfile.mkdtemp(prefix="sam3_app_")
    st.session_state.temp_dir = temp_dir

    input_path = os.path.join(temp_dir, "input_video.mp4")
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    output_path = os.path.join(temp_dir, "censored_output.mp4")

    progress_bar = st.progress(0, text="Iniciando pipeline…")
    status_placeholder = st.empty()

    try:
        with st.spinner("Cargando modelo SAM 3 en GPU…"):
            status_placeholder.info(":gear: Inicializando modelo SAM 3…")
            pipeline = VideoCensorshipPipeline(
                sam3_checkpoint=effective_checkpoint,
                device=device,
                hardware_profile=active_profile,
            )
            progress_bar.progress(10, text="Modelo cargado correctamente.")

        status_placeholder.info(":microphone: Extrayendo audio y frames del vídeo…")
        audio_path, frame_dir = pipeline.extract_audio_and_frames(input_path)
        progress_bar.progress(25, text="Audio y frames extraídos.")

        fps = get_video_fps(input_path)

        total_frames_ref = [0]

        def _update_progress(current: int, total: int) -> None:
            total_frames_ref[0] = total
            pct = 25 + int(55 * current / max(total, 1))
            progress_bar.progress(
                pct, text=f"Procesando frame {current}/{total} con SAM 3…"
            )

        # Display prompt list with HTML escaping to prevent XSS
        safe_prompts_html = html.escape(", ".join(prompt_list))
        status_placeholder.info(
            f":brain: Procesando con SAM 3 — Detectando: **{safe_prompts_html}**…"
        )

        processed_dir = pipeline.process_video(
            frame_dir=frame_dir,
            text_prompts=prompt_list,
            intensity=blur_kernel,
            censorship_type=censorship_type,
            progress_callback=_update_progress,
        )
        progress_bar.progress(80, text="Frames procesados con éxito.")

        status_placeholder.info(":film_projector: Reensamblando vídeo final con audio original…")
        pipeline.assemble_final_video(
            processed_frame_dir=processed_dir,
            audio_path=audio_path,
            output_path=output_path,
            fps=fps,
        )

        # Release inner temp dirs (frames, audio) — the final video stays in temp_dir
        pipeline.cleanup()

        progress_bar.progress(100, text="Procesamiento completado.")
        status_placeholder.success(":white_check_mark: ¡Vídeo censurado generado correctamente!")

        st.session_state.input_video_path = input_path
        st.session_state.output_video_path = output_path
        st.session_state.processing_done = True

    except ValueError as exc:
        # Input validation errors — safe to show to the user
        progress_bar.empty()
        status_placeholder.empty()
        st.error(f":x: Error de validación: {exc}")
        if st.session_state.temp_dir and os.path.exists(st.session_state.temp_dir):
            shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
            st.session_state.temp_dir = None

    except Exception:
        # Internal errors — log full traceback server-side, show a safe message in UI
        _log.exception("Unhandled error during video processing")
        progress_bar.empty()
        status_placeholder.empty()
        st.error(
            ":x: Se produjo un error durante el procesamiento. "
            "Consulta los logs del servidor para más detalles."
        )
        if st.session_state.temp_dir and os.path.exists(st.session_state.temp_dir):
            shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
            st.session_state.temp_dir = None

# ── RESULTS ───────────────────────────────────────────────────────────────── #

if st.session_state.processing_done and st.session_state.output_video_path:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="success-banner">'
        ":tada: Procesamiento completado — Compara el resultado abajo"
        "</div>",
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
            st.warning("El vídeo original ya no está disponible.")

    with col_censored:
        st.markdown(
            '<p class="video-label video-label-censored">:shield: Vídeo Censurado</p>',
            unsafe_allow_html=True,
        )
        out_path = st.session_state.output_video_path
        if out_path and os.path.exists(out_path):
            st.video(out_path)
            with open(out_path, "rb") as f:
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
            st.warning("El vídeo censurado ya no está disponible.")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button(":broom: Limpiar archivos temporales", use_container_width=True):
        if st.session_state.temp_dir and os.path.exists(st.session_state.temp_dir):
            shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
        for key, val in _DEFAULTS.items():
            st.session_state[key] = val
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        st.rerun()

# ── Footer ────────────────────────────────────────────────────────────────── #

st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.markdown(
    '<p style="text-align:center;color:#475569;font-size:0.85rem;">'
    "SAM 3 Video Censorship Dashboard — VRAM-Adaptive — "
    "Powered by Meta SAM 3 + OpenCV + Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
