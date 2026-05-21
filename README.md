# SAM 3 Video Censorship Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.10+">
  <img src="https://img.shields.io/badge/CUDA-12.8%2B-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA 12.8+">
  <img src="https://img.shields.io/badge/Streamlit-1.37%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License">
  <img src="https://img.shields.io/badge/PRs-Welcome-brightgreen?style=for-the-badge" alt="PRs Welcome">
</p>

<p align="center">
  <strong>Automated video privacy protection</strong> powered by Meta SAM 3 — zero-shot
  detection of faces, license plates, logos and any free-text concept, with a
  VRAM-adaptive architecture that runs from a GTX 1650 to an A100 without
  changing a single line of code.
</p>

---

## Features

| | Capability | Description |
|:---:|---|---|
| 🗣️ | **Open-Vocabulary Prompting** | Describe what to censor in plain language: `"face"`, `"license plate"`, `"tattoo"`. SAM 3 understands thousands of concepts with zero training. |
| 🎬 | **Native Video Tracking** | One prompt on frame 0; SAM 3 propagates the mask through the entire video with its built-in tracker. |
| 🎯 | **Zero-Shot Censorship** | No dataset, no bounding boxes, no manual annotations required. |
| 🧠 | **VRAM-Adaptive Architecture** | Three hardware profiles auto-selected by VRAM detection; individually overridable. |
| 🎨 | **3 Censorship Effects** | Gaussian blur, pixelation, and solid black box — all with alpha-blended soft edges. |
| 🖥️ | **Streamlit Dashboard** | Side-by-side comparison, real-time progress bar, and one-click download. |
| 🔊 | **Lossless Audio Preservation** | Audio is extracted with stream copy (no re-encoding) and remuxed into the final output. |

---

## Architecture — VRAM-Adaptive Hardware Profiles

The pipeline uses frozen `HardwareProfile` dataclasses to adjust three variables dynamically:

1. **Numerical precision** — `float16` vs `float32` (halves activation memory)
2. **Input resolution** — FFmpeg downscale before model inference
3. **GC strategy** — per-frame, every N frames, or disabled

| Parameter | 🟠 Low (< 6 GB) | 🔵 Mid (6 – 12 GB) | 🟢 High (> 12 GB) |
|---|:---:|:---:|:---:|
| Example GPU | GTX 1650, RTX 3050 | RTX 3060, RTX 4070 | A100, H100, RTX 4090 |
| Precision | `float16` | `float16` | `float32` |
| Max resolution | 720p | 1080p | Native (4K) |
| GC strategy | Every frame | Every 30 frames | Disabled |

Profile selection is automatic but can be overridden via the UI or `--profile` flag.

---

## Quick Start

### 1 — Clone the repository

```bash
git clone https://github.com/your-org/sam3-video-censorship.git
cd sam3-video-censorship
```

### 2 — Run the setup script

```bash
bash setup_sam3.sh
source sam3_env/bin/activate
```

The script verifies system dependencies, creates a virtual environment, installs
PyTorch with CUDA support, pins the SAM 3 source to a known commit, and installs
all project dependencies.

> **Supply-chain safety:** SAM 3 is cloned and pinned to a specific commit SHA
> via the `SAM3_PINNED_COMMIT` environment variable. The script warns when this
> is not set and refuses to silently pull new upstream code.

### 3 — Authenticate with HuggingFace

```bash
huggingface-cli login
```

> The SAM 3 checkpoint requires requesting access at
> [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3).
> Once approved, the pipeline downloads it automatically on first run.

---

## Usage

### Streamlit Dashboard

```bash
# Local access only (recommended default)
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://localhost:8501` in your browser.

> **Network exposure:** If you need to serve the dashboard over a network,
> place it behind a reverse proxy (nginx / Caddy) with TLS and authentication.
> See the [Security](#security) section below.

### Command-Line Interface

```bash
# Auto-detect hardware profile
python censorship_pipeline.py input.mp4 "face, license plate" output.mp4

# Force a specific profile
python censorship_pipeline.py input.mp4 "person" output.mp4 --profile high

# Pixelation effect with custom intensity
python censorship_pipeline.py input.mp4 "logo" output.mp4 \
  --censorship-type pixelate --intensity 40
```

Full argument reference:

```
positional arguments:
  input                 Input video file
  prompts               Comma-separated text prompts (default: "face, license plate")
  output                Output file (must be within the current directory)

options:
  --profile {auto,low,mid,high}
  --censorship-type {black_box,gaussian_blur,pixelate}
  --intensity N         Kernel / block size (default: 25)
```

### Python API

```python
from censorship_pipeline import (
    VideoCensorshipPipeline,
    auto_select_profile,
    get_video_fps,
    KNOWN_CHECKPOINT_HASHES,
)

# Pin your checkpoint in production
KNOWN_CHECKPOINT_HASHES["abc123...your_sha256..."] = "sam3-v1.0"

profile = auto_select_profile()
fps = get_video_fps("input.mp4")

with VideoCensorshipPipeline(
    sam3_checkpoint="weights/sam3.pt",
    device="cuda",
    hardware_profile=profile,
) as pipeline:
    audio, frames = pipeline.extract_audio_and_frames("input.mp4")
    censored_frames = pipeline.process_video(
        frames,
        text_prompts=["face", "license plate"],
        intensity=25,
        censorship_type="gaussian_blur",
    )
    pipeline.assemble_final_video(censored_frames, audio, "output.mp4", fps)
# All temp dirs are cleaned up automatically on context exit
```

---

## Project Structure

```
sam3-video-censorship/
├── censorship_pipeline.py   # Core pipeline (VRAM-adaptive, context manager)
├── app.py                   # Streamlit dashboard
├── setup_sam3.sh            # Reproducible environment setup
├── requirements.txt         # Pinned Python dependencies
├── weights/                 # Checkpoint directory (gitignored)
│   └── sam3.pt              # Downloaded on first run
└── README.md
```

---

## System Requirements

| Dependency | Minimum | Notes |
|---|---|---|
| Python | 3.12+ | Required by SAM 3 |
| PyTorch | 2.10+ | CUDA build installed by `setup_sam3.sh` |
| CUDA Toolkit | 12.6+ | GPU acceleration |
| FFmpeg | 5.0+ | Frame extraction and audio remux |
| Git | 2.0+ | SAM 3 repository checkout |
| GPU (recommended) | 4+ GB VRAM | GTX 1650 minimum |

---

## Security

This section documents the threat model and mitigations implemented in the codebase.

### Checkpoint path restriction

The Streamlit UI restricts the checkpoint path to the `weights/` subdirectory
of the project. Any path outside this directory is silently rejected and the
pipeline falls back to automatic HuggingFace download. This prevents
path-traversal attacks where a malicious user could point the field at
`/etc/passwd` or another sensitive file, which `torch.load` (pickle-based)
would then deserialise and potentially execute.

### Checkpoint integrity verification

`KNOWN_CHECKPOINT_HASHES` in `censorship_pipeline.py` maps SHA-256 fingerprints
to version labels. Populate it before deploying to production:

```python
from censorship_pipeline import KNOWN_CHECKPOINT_HASHES
KNOWN_CHECKPOINT_HASHES["<sha256_of_your_sam3.pt>"] = "sam3-v1.0"
```

The pipeline refuses to load a checkpoint whose hash is not in this dict,
guarding against supply-chain substitution of the model file.

### FFmpeg input sanitisation

All values interpolated into FFmpeg arguments (frame duration from `ffprobe`,
resolution from hardware profiles) are validated with a strict decimal regex
(`^\d+(\.\d+)?$`) or enforced as `int` before use, preventing filtergraph
injection via crafted video containers.

### Text-prompt sanitisation

User-supplied prompts are validated against a safe-character allowlist before
being passed to SAM 3 or rendered in the UI. HTML encoding is applied when
embedding prompts in Streamlit status messages.

### Error handling

Internal errors are logged server-side with a full traceback (`logging.exception`)
but the browser receives only a generic message. This prevents leaking server
paths, library versions, or internal state to unauthenticated users.

### CLI output path restriction

The CLI validates that the output path resolves to a location within the current
working directory, preventing accidental or malicious writes to arbitrary
filesystem locations.

### Network exposure

The `setup_sam3.sh` summary and README examples default to
`--server.address 127.0.0.1`. For networked deployments:

1. Use a reverse proxy (nginx/Caddy) with TLS termination.
2. Add HTTP Basic Auth or Streamlit's built-in `[auth]` configuration.
3. Apply rate limiting and maximum upload size enforcement at the proxy layer.

### Supply-chain (SAM 3 dependency)

`setup_sam3.sh` pins the SAM 3 clone to a commit SHA via the
`SAM3_PINNED_COMMIT` environment variable. The script never runs `git pull`
silently — it checks the current HEAD against the expected SHA and only fetches
if a specific pinned upgrade is requested.

---

## Contributing

Contributions are welcome.

- **Bug reports:** Open an [Issue](https://github.com/your-org/sam3-video-censorship/issues) with reproduction steps.
- **Feature proposals:** Start a [Discussion](https://github.com/your-org/sam3-video-censorship/discussions).
- **Code changes:** Fork → branch (`feat/my-change`) → PR against `main`.

```bash
git checkout -b feat/my-change
# ... make changes ...
git commit -m "feat: clear description of the change"
git push origin feat/my-change
```

Please ensure any new user-facing input goes through validation before use,
and that internal errors are logged server-side rather than surfaced to the UI.

---

## License

The pipeline code (`censorship_pipeline.py`, `app.py`, `setup_sam3.sh`) is
released under the **MIT License** — see [`LICENSE`](LICENSE).

SAM 3 model weights are subject to Meta's
[SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
Accept the terms at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)
before downloading.

---

## References

- **SAM 3 paper:** [Segment Anything with Concepts](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/)
- **Official repo:** [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- **Checkpoints:** [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)

---

<p align="center">
  <sub>Powered by Meta SAM 3 · PyTorch · OpenCV · FFmpeg · Streamlit</sub>
</p>
