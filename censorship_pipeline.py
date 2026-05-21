"""
censorship_pipeline.py — VRAM-Adaptive Video Censorship Pipeline

Applies censorship masks (Gaussian blur, pixelation, black box) over objects
detected and tracked by SAM 3 via text prompts, with dynamic hardware profiles
that adapt precision, memory management, and resolution to GPU capabilities.
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
import torch

__all__ = [
    "HardwareProfile",
    "LOW_END_PROFILE",
    "MID_RANGE_PROFILE",
    "HIGH_END_PROFILE",
    "HARDWARE_PROFILES",
    "KNOWN_CHECKPOINT_HASHES",
    "VideoCensorshipPipeline",
    "auto_select_profile",
    "detect_gpu_vram_gb",
    "get_video_fps",
]

_log = logging.getLogger(__name__)

# ── Validation constants ──────────────────────────────────────────────────── #

# Accepts only plain decimal numbers from ffprobe output before FFmpeg interpolation.
_DURATION_RE = re.compile(r"^\d+(\.\d+)?$")

_VALID_CENSORSHIP_TYPES: frozenset[str] = frozenset({"gaussian_blur", "pixelate", "black_box"})

# SHA-256 fingerprints of trusted checkpoint files.
# Populate this dict before deploying to production:
#   {"<sha256_hex>": "<version_label>", ...}
# Leave empty to skip integrity verification (not recommended for production).
KNOWN_CHECKPOINT_HASHES: dict[str, str] = {}


# ── Hardware Profiles ─────────────────────────────────────────────────────── #

@dataclass(frozen=True)
class HardwareProfile:
    """Immutable compute parameters for a given GPU tier."""

    dtype: torch.dtype
    aggressive_garbage_collection: bool
    max_resolution: Optional[int]
    gc_every_n_frames: int
    label: str


LOW_END_PROFILE = HardwareProfile(
    dtype=torch.float16,
    aggressive_garbage_collection=True,
    max_resolution=720,
    gc_every_n_frames=1,
    label="Gama Baja / Laptop (<6 GB VRAM)",
)

MID_RANGE_PROFILE = HardwareProfile(
    dtype=torch.float16,
    aggressive_garbage_collection=False,
    max_resolution=1080,
    gc_every_n_frames=30,
    label="Gama Media / Estándar (6-12 GB VRAM)",
)

HIGH_END_PROFILE = HardwareProfile(
    dtype=torch.float32,
    aggressive_garbage_collection=False,
    max_resolution=None,
    gc_every_n_frames=0,
    label="Gama Alta / Servidor (>12 GB VRAM)",
)

HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "low": LOW_END_PROFILE,
    "mid": MID_RANGE_PROFILE,
    "high": HIGH_END_PROFILE,
}


# ── Pipeline ──────────────────────────────────────────────────────────────── #

class VideoCensorshipPipeline:
    """VRAM-adaptive video censorship pipeline backed by SAM 3.

    Supports the context manager protocol so all temporary directories
    are cleaned up automatically::

        with VideoCensorshipPipeline(checkpoint_path, device, profile) as p:
            audio, frames = p.extract_audio_and_frames(video)
            out_dir = p.process_video(frames, prompts)
            p.assemble_final_video(out_dir, audio, output_path, fps)
    """

    def __init__(
        self,
        sam3_checkpoint: Optional[str] = None,
        device: str = "cuda",
        hardware_profile: HardwareProfile = MID_RANGE_PROFILE,
    ) -> None:
        self.device = device
        self.checkpoint_path = sam3_checkpoint
        self.profile = hardware_profile
        self.predictor = None
        self._temp_dirs: list[str] = []
        self._load_model()

    def __enter__(self) -> "VideoCensorshipPipeline":
        return self

    def __exit__(self, *_: object) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Remove all managed temporary directories and release GPU memory."""
        for d in self._temp_dirs:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
        self._temp_dirs.clear()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

    # ── Model loading ──────────────────────────────────────────────────── #

    def _verify_checkpoint_integrity(self, path: str) -> None:
        """Compute SHA-256 of *path* and validate against KNOWN_CHECKPOINT_HASHES.

        Raises ValueError if the hash does not match any known fingerprint.
        No-ops when KNOWN_CHECKPOINT_HASHES is empty (development convenience).
        """
        if not KNOWN_CHECKPOINT_HASHES:
            _log.warning(
                "KNOWN_CHECKPOINT_HASHES is empty — checkpoint integrity not verified. "
                "Populate it in production to guard against supply-chain attacks."
            )
            return

        sha = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                sha.update(chunk)
        digest = sha.hexdigest()

        if digest not in KNOWN_CHECKPOINT_HASHES:
            raise ValueError(
                f"Checkpoint integrity check failed.\n"
                f"  File   : {path}\n"
                f"  SHA-256: {digest}\n"
                "Add this hash to KNOWN_CHECKPOINT_HASHES or replace the checkpoint file."
            )
        _log.info(
            "Checkpoint integrity OK — %s (%s…)",
            KNOWN_CHECKPOINT_HASHES[digest],
            digest[:16],
        )

    def _load_model(self) -> None:
        """Instantiate the SAM 3 video predictor after verifying checkpoint integrity."""
        from sam3.model_builder import build_sam3_video_predictor  # type: ignore[import]

        if self.checkpoint_path:
            self._verify_checkpoint_integrity(self.checkpoint_path)

        gpus = list(range(torch.cuda.device_count())) if self.device.startswith("cuda") else [0]
        self.predictor = build_sam3_video_predictor(
            checkpoint_path=self.checkpoint_path,
            gpus_to_use=gpus,
        )
        dtype_label = "float16" if self.profile.dtype == torch.float16 else "float32"
        _log.info(
            "SAM 3 loaded — device=%s dtype=%s max_res=%s aggressive_gc=%s",
            self.device,
            dtype_label,
            self.profile.max_resolution or "native",
            self.profile.aggressive_garbage_collection,
        )

    # ── FFmpeg helpers ─────────────────────────────────────────────────── #

    @staticmethod
    def _run_ffmpeg(args: list[str]) -> None:
        """Execute an FFmpeg command, raising RuntimeError on non-zero exit."""
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error:\n{result.stderr.strip()}")

    # ── Extraction ─────────────────────────────────────────────────────── #

    def extract_audio_and_frames(self, video_path: str) -> tuple[str, str]:
        """Decode *video_path* into a managed temp directory.

        Returns:
            (audio_path, frame_directory) — both inside a temp dir tracked for cleanup.
        """
        tmp_dir = tempfile.mkdtemp(prefix="sam3_censor_")
        self._temp_dirs.append(tmp_dir)

        frame_dir = os.path.join(tmp_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)
        audio_path = os.path.join(tmp_dir, "audio.aac")

        # Extract audio (stream copy to preserve quality without re-encoding)
        self._run_ffmpeg(["-i", video_path, "-vn", "-acodec", "copy", audio_path])

        if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
            # No audio track — synthesise silence of the correct duration.
            # Validate ffprobe output strictly before interpolating into a
            # lavfi filter argument; reject anything that is not a plain decimal.
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "csv=p=0",
                    video_path,
                ],
                capture_output=True,
                text=True,
            )
            raw_duration = probe.stdout.strip()
            duration = raw_duration if _DURATION_RE.match(raw_duration) else "10"
            self._run_ffmpeg([
                "-f", "lavfi",
                "-i", f"anullsrc=duration={duration}:sample_rate=44100",
                "-acodec", "aac",
                audio_path,
            ])

        # Build the optional scale filter.
        # max_resolution is always an int from the frozen HardwareProfile dataclass,
        # but we cast explicitly to prevent future code paths from injecting non-integers.
        frame_args: list[str] = ["-i", video_path, "-q:v", "2", "-start_number", "0"]
        if self.profile.max_resolution is not None:
            max_h = int(self.profile.max_resolution)
            frame_args += [
                "-vf",
                (
                    f"scale='min(iw,{max_h}*16/9)':'min(ih,{max_h})'"
                    f":force_original_aspect_ratio=decrease,"
                    f"pad={max_h}*16/9:{max_h}:(ow-iw)/2:(oh-ih)/2:black"
                ),
            ]
        frame_args.append(os.path.join(frame_dir, "%05d.jpg"))
        self._run_ffmpeg(frame_args)

        n_frames = len(glob.glob(os.path.join(frame_dir, "*.jpg")))
        if n_frames == 0:
            raise RuntimeError(f"No frames were extracted from {video_path!r}")

        res_note = f" (downscaled to {self.profile.max_resolution}p)" if self.profile.max_resolution else ""
        _log.info("Extracted %d frames%s + audio → %s", n_frames, res_note, tmp_dir)
        return audio_path, frame_dir

    # ── Censorship application ─────────────────────────────────────────── #

    def _apply_censorship_to_frame(
        self,
        frame: np.ndarray,
        combined_mask: np.ndarray,
        intensity: int,
        censorship_type: str = "gaussian_blur",
    ) -> np.ndarray:
        """Blend the selected effect over the masked pixels of *frame*."""
        if censorship_type not in _VALID_CENSORSHIP_TYPES:
            raise ValueError(
                f"Invalid censorship_type={censorship_type!r}. "
                f"Must be one of {sorted(_VALID_CENSORSHIP_TYPES)}."
            )
        if combined_mask.sum() == 0:
            return frame

        if censorship_type == "black_box":
            frame[combined_mask == 255] = 0
            return frame

        if censorship_type == "pixelate":
            pixel_size = max(4, intensity // 7)
            h, w = frame.shape[:2]
            small = cv2.resize(
                frame,
                (max(1, w // pixel_size), max(1, h // pixel_size)),
                interpolation=cv2.INTER_NEAREST,
            )
            processed = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:  # gaussian_blur
            kernel = intensity if intensity % 2 == 1 else intensity + 1
            processed = cv2.GaussianBlur(frame, (kernel, kernel), 0)

        alpha = np.stack([combined_mask.astype(np.float32) / 255.0] * 3, axis=-1)
        blended = (
            processed.astype(np.float32) * alpha
            + frame.astype(np.float32) * (1.0 - alpha)
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _collect_masks_from_outputs(
        self,
        outputs: dict,
        orig_h: int,
        orig_w: int,
    ) -> np.ndarray:
        """Merge all per-object masks from a SAM 3 propagate response into one mask."""
        combined = np.zeros((orig_h, orig_w), dtype=np.uint8)

        def _merge(m: np.ndarray) -> None:
            if m.ndim == 3:
                m = m.squeeze(0)
            if m.ndim == 3:
                m = m.squeeze(-1)
            if m.shape != (orig_h, orig_w):
                m = cv2.resize(m.astype(np.float32), (orig_w, orig_h))
            np.maximum(combined, (m > 0.5).astype(np.uint8) * 255, out=combined)

        for key in ("out_binary_masks", "masks"):
            data = outputs.get(key)
            if data is None:
                continue
            if isinstance(data, list):
                for obj in data:
                    if isinstance(obj, torch.Tensor):
                        _merge(obj.cpu().numpy())
                    elif isinstance(obj, np.ndarray):
                        _merge(obj)
            elif isinstance(data, torch.Tensor):
                arr = data.cpu().numpy()
                if arr.ndim == 4:
                    arr = arr.squeeze(0)
                if arr.ndim == 3:
                    for i in range(arr.shape[0]):
                        _merge(arr[i])
                else:
                    _merge(arr)
            if combined.any():
                break  # out_binary_masks takes priority over masks

        return combined

    def _cuda_cleanup(self, frame_idx: int) -> None:
        """Release GPU memory according to the active hardware profile."""
        if not self.device.startswith("cuda"):
            return
        if self.profile.aggressive_garbage_collection:
            torch.cuda.empty_cache()
            gc.collect()
        elif (
            self.profile.gc_every_n_frames > 0
            and (frame_idx + 1) % self.profile.gc_every_n_frames == 0
        ):
            torch.cuda.empty_cache()

    # ── SAM 3 propagation ──────────────────────────────────────────────── #

    def process_video(
        self,
        frame_dir: str,
        text_prompts: list[str],
        intensity: int = 25,
        censorship_type: str = "gaussian_blur",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """Run SAM 3 segmentation + tracking on all frames and apply censorship.

        Returns:
            Path to the managed temp directory containing censored JPEG frames.
        """
        if self.predictor is None:
            raise RuntimeError(
                "SAM 3 predictor is not loaded. "
                "Ensure _load_model() completed successfully."
            )
        if censorship_type not in _VALID_CENSORSHIP_TYPES:
            raise ValueError(
                f"Invalid censorship_type={censorship_type!r}. "
                f"Must be one of {sorted(_VALID_CENSORSHIP_TYPES)}."
            )

        frame_paths = _sorted_frame_paths(frame_dir)
        total_frames = len(frame_paths)
        if total_frames == 0:
            raise RuntimeError(f"No JPEG frames found in {frame_dir!r}")

        sample = cv2.imread(frame_paths[0])
        if sample is None:
            raise RuntimeError(f"Unable to read sample frame: {frame_paths[0]!r}")
        orig_h, orig_w = sample.shape[:2]

        output_dir = tempfile.mkdtemp(prefix="sam3_censored_")
        self._temp_dirs.append(output_dir)
        _log.info("Censored frames → %s", output_dir)

        session_id: Optional[str] = None
        try:
            response = self.predictor.handle_request(
                request={"type": "start_session", "resource_path": frame_dir}
            )
            session_id = response["session_id"]
            _log.info("SAM 3 session started: %s", session_id)

            for prompt in text_prompts:
                _log.debug("Adding text prompt: %r", prompt)
                self.predictor.handle_request(
                    request={
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "text": prompt,
                    }
                )

            _log.info("Propagating through %d frames…", total_frames)
            for response in self.predictor.handle_stream_request(
                request={"type": "propagate_in_video", "session_id": session_id}
            ):
                frame_idx: int = response["frame_index"]
                if not (0 <= frame_idx < total_frames):
                    _log.warning(
                        "frame_idx %d out of range [0, %d); skipping",
                        frame_idx,
                        total_frames,
                    )
                    continue

                mask = self._collect_masks_from_outputs(
                    response["outputs"], orig_h, orig_w
                )
                frame = cv2.imread(frame_paths[frame_idx])
                if frame is None:
                    _log.warning("Could not read frame %d; skipping", frame_idx)
                    continue

                censored = self._apply_censorship_to_frame(
                    frame, mask, intensity, censorship_type
                )
                cv2.imwrite(
                    os.path.join(output_dir, f"{frame_idx:05d}.jpg"), censored
                )

                self._cuda_cleanup(frame_idx)
                if progress_callback is not None:
                    progress_callback(frame_idx + 1, total_frames)

                if (frame_idx + 1) % 30 == 0 or frame_idx == total_frames - 1:
                    _log.debug(
                        "Frame %d/%d — mask pixels: %d",
                        frame_idx + 1,
                        total_frames,
                        int(mask.sum() / 255),
                    )

            _log.info("All %d frames processed.", total_frames)

        except Exception:
            _log.exception("Error during SAM 3 propagation")
            raise
        finally:
            if session_id is not None:
                try:
                    self.predictor.handle_request(
                        request={"type": "close_session", "session_id": session_id}
                    )
                    _log.info("SAM 3 session closed.")
                except Exception:  # noqa: BLE001
                    _log.warning("Could not close SAM 3 session cleanly.", exc_info=True)
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
                gc.collect()

        return output_dir

    # ── Assembly ───────────────────────────────────────────────────────── #

    def assemble_final_video(
        self,
        processed_frame_dir: str,
        audio_path: str,
        output_path: str,
        fps: float = 30.0,
    ) -> None:
        """Reassemble censored frames and original audio into the final video."""
        intermediate = output_path + ".no_audio.tmp.mp4"
        try:
            self._run_ffmpeg([
                "-framerate", str(fps),
                "-pattern_type", "glob",
                "-i", os.path.join(processed_frame_dir, "*.jpg"),
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                intermediate,
            ])
            self._run_ffmpeg([
                "-i", intermediate,
                "-i", audio_path,
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-map", "0:v:0",
                "-map", "1:a:0",
                output_path,
            ])
            _log.info("Final censored video saved: %s", output_path)
        finally:
            if os.path.exists(intermediate):
                os.remove(intermediate)


# ── Utilities ─────────────────────────────────────────────────────────────── #

def _sorted_frame_paths(frame_dir: str) -> list[str]:
    """Return frame JPEG paths sorted numerically by filename stem.

    Raises ValueError if any filename is not a zero-padded integer,
    which guards against symlink or temp-dir pollution attacks.
    """
    paths = glob.glob(os.path.join(frame_dir, "*.jpg"))
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        if not stem.isdigit():
            raise ValueError(
                f"Unexpected frame filename: {p!r}. "
                "Expected zero-padded integer (e.g. 00042.jpg)."
            )
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


def get_video_fps(video_path: str) -> float:
    """Return the frame rate of the first video stream of *video_path*."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "csv=p=0",
            video_path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")
    rate_str = result.stdout.strip()
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / float(den)
    return float(rate_str)


def detect_gpu_vram_gb() -> float:
    """Return total VRAM of the first CUDA device in GB, or 0.0 if unavailable."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)


def auto_select_profile() -> HardwareProfile:
    """Select a HardwareProfile automatically based on detected GPU VRAM."""
    vram = detect_gpu_vram_gb()
    if vram < 6.0:
        return LOW_END_PROFILE
    if vram <= 12.0:
        return MID_RANGE_PROFILE
    return HIGH_END_PROFILE


# ── CLI ───────────────────────────────────────────────────────────────────── #

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="censorship_pipeline",
        description="VRAM-Adaptive Video Censorship Pipeline using SAM 3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="Path to the input video file.")
    parser.add_argument(
        "prompts",
        nargs="?",
        default="face, license plate",
        help="Comma-separated text prompts describing what to censor.",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="censored_output.mp4",
        help="Output file path (must be within the current working directory).",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", "low", "mid", "high"],
        default="auto",
        help="Hardware profile.",
    )
    parser.add_argument(
        "--censorship-type",
        choices=sorted(_VALID_CENSORSHIP_TYPES),
        default="gaussian_blur",
        dest="censorship_type",
        help="Visual censorship effect.",
    )
    parser.add_argument(
        "--intensity",
        type=int,
        default=25,
        metavar="N",
        help="Effect intensity (kernel size for blur; pixel block size for pixelate).",
    )
    return parser


def _validate_output_path(path: str) -> str:
    """Resolve *path* and ensure it stays within the current working directory.

    This prevents CLI users from writing to arbitrary filesystem locations
    (e.g. /etc/cron.d/backdoor) by accident or malicious intent.
    """
    cwd = os.path.realpath(os.getcwd())
    resolved = os.path.realpath(os.path.abspath(path))
    if not (resolved == cwd or resolved.startswith(cwd + os.sep)):
        raise SystemExit(
            f"[ERROR] Output path must be within the current directory.\n"
            f"  Received : {path!r}\n"
            f"  Resolved : {resolved!r}\n"
            f"  Allowed  : {cwd!r}"
        )
    return resolved


def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    args = _build_arg_parser().parse_args(sys.argv[1:] if argv is None else argv)

    if not os.path.isfile(args.input):
        _log.error("Input video not found: %r", args.input)
        sys.exit(1)

    output_path = _validate_output_path(args.output)
    text_prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not text_prompts:
        _log.error("No valid prompts provided.")
        sys.exit(1)

    profile = auto_select_profile() if args.profile == "auto" else HARDWARE_PROFILES[args.profile]
    vram = detect_gpu_vram_gb()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _log.info("=" * 58)
    _log.info("  SAM 3 Video Censorship Pipeline (VRAM-Adaptive)")
    _log.info("=" * 58)
    _log.info("  Input   : %s", args.input)
    _log.info("  Prompts : %s", text_prompts)
    _log.info("  Output  : %s", output_path)
    _log.info("  Device  : %s  |  VRAM: %.1f GB  |  Profile: %s", device, vram, profile.label)
    _log.info("=" * 58)

    fps = get_video_fps(args.input)
    _log.info("Detected FPS: %.2f", fps)

    with VideoCensorshipPipeline(
        sam3_checkpoint=None,
        device=device,
        hardware_profile=profile,
    ) as pipeline:
        audio_path, frame_dir = pipeline.extract_audio_and_frames(args.input)
        processed_dir = pipeline.process_video(
            frame_dir=frame_dir,
            text_prompts=text_prompts,
            intensity=args.intensity,
            censorship_type=args.censorship_type,
        )
        pipeline.assemble_final_video(
            processed_frame_dir=processed_dir,
            audio_path=audio_path,
            output_path=output_path,
            fps=fps,
        )

    _log.info("DONE — censored video: %s", output_path)


if __name__ == "__main__":
    main()
