"""
censorship_pipeline.py — VRAM-Adaptive Video Censorship Pipeline using SAM 3 + OpenCV

Applies censorship masks (Gaussian blur, pixelation, black box) over objects
detected and tracked by SAM 3 via text prompts, with dynamic hardware profiles
that adapt precision, memory management, and resolution to the GPU capabilities.
"""

import gc
import glob
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch


# ====================================================================== #
#  Hardware Profiles
# ====================================================================== #

@dataclass(frozen=True)
class HardwareProfile:
    """Defines compute parameters for a given GPU tier."""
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


# ====================================================================== #
#  Pipeline
# ====================================================================== #

class VideoCensorshipPipeline:
    """Main pipeline class for SAM 3-based video censorship."""

    def __init__(
        self,
        sam3_checkpoint: Optional[str] = None,
        device: str = "cuda",
        hardware_profile: HardwareProfile = MID_RANGE_PROFILE,
    ) -> None:
        """
        Initialize the SAM 3 video predictor with hardware-aware settings.

        Args:
            sam3_checkpoint: Optional local path to the .pt checkpoint.
                             If None, downloads automatically from HuggingFace.
            device: Device string, e.g. "cuda", "cuda:0", or "cpu".
            hardware_profile: HardwareProfile controlling dtype, GC strategy,
                              and maximum frame resolution.
        """
        self.device = device
        self.checkpoint_path = sam3_checkpoint
        self.profile = hardware_profile
        self.predictor = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the SAM 3 video predictor model."""
        from sam3.model_builder import build_sam3_video_predictor

        gpus = range(torch.cuda.device_count()) if self.device.startswith("cuda") else [0]
        self.predictor = build_sam3_video_predictor(
            checkpoint_path=self.checkpoint_path,
            gpus_to_use=gpus,
        )
        dtype_name = "float16" if self.profile.dtype == torch.float16 else "float32"
        print(
            f"[Pipeline] SAM 3 loaded — device={self.device}, "
            f"dtype={dtype_name}, max_res={self.profile.max_resolution or 'native'}, "
            f"aggressive_gc={self.profile.aggressive_garbage_collection}"
        )

    # ------------------------------------------------------------------ #
    #  FFmpeg helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _run_ffmpeg(args: list[str]) -> None:
        """Run an FFmpeg command, raising on failure."""
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg failed:\n{result.stderr}")

    def extract_audio_and_frames(self, video_path: str) -> tuple[str, str]:
        """
        Extract audio track and decode all frames to a temporary directory,
        optionally downscaling to the profile's max_resolution.

        Args:
            video_path: Path to the input video file.

        Returns:
            Tuple of (audio_path, frame_directory).
        """
        tmp_dir = tempfile.mkdtemp(prefix="sam3_censor_")
        frame_dir = os.path.join(tmp_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)

        audio_path = os.path.join(tmp_dir, "audio.aac")

        # Extract audio (copy codec)
        self._run_ffmpeg([
            "-i", video_path,
            "-vn",
            "-acodec", "copy",
            audio_path,
        ])

        if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
            probe_cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                video_path,
            ]
            result = subprocess.run(probe_cmd, capture_output=True, text=True)
            duration = result.stdout.strip() if result.returncode == 0 else "10"
            self._run_ffmpeg([
                "-f", "lavfi",
                "-i", f"anullsrc=duration={duration}:sample_rate=44100",
                "-acodec", "aac",
                audio_path,
            ])

        # Build scale filter based on profile max_resolution
        scale_filter = ""
        if self.profile.max_resolution is not None:
            max_h = self.profile.max_resolution
            scale_filter = f"-vf", f"scale='min(iw,{max_h}*16/9)':'min(ih,{max_h})':force_original_aspect_ratio=decrease,pad={max_h}*16/9:{max_h}:(ow-iw)/2:(oh-ih)/2:black"

        frame_args: list[str] = [
            "-i", video_path,
            "-q:v", "2",
            "-start_number", "0",
        ]
        if scale_filter:
            frame_args.extend(scale_filter)
        frame_args.append(os.path.join(frame_dir, "%05d.jpg"))

        self._run_ffmpeg(frame_args)

        frame_count = len(glob.glob(os.path.join(frame_dir, "*.jpg")))
        if frame_count == 0:
            raise RuntimeError(f"No frames extracted from {video_path}")

        res_note = f" (downscaled to {self.profile.max_resolution}p)" if self.profile.max_resolution else ""
        print(f"[Pipeline] Extracted {frame_count} frames{res_note} and audio to {tmp_dir}")
        return audio_path, frame_dir

    # ------------------------------------------------------------------ #
    #  SAM 3 processing + censorship application
    # ------------------------------------------------------------------ #

    def _apply_censorship_to_frame(
        self,
        frame: np.ndarray,
        combined_mask: np.ndarray,
        intensity: int,
        censorship_type: str = "gaussian_blur",
    ) -> np.ndarray:
        """
        Apply censorship effect to regions indicated by the binary mask.

        Args:
            frame: HxWx3 uint8 BGR frame.
            combined_mask: HxW uint8 binary mask (255 = censor region).
            intensity: Effect intensity (kernel size for blur, pixel size proxy for pixelate).
            censorship_type: One of "gaussian_blur", "pixelate", "black_box".

        Returns:
            Censored HxWx3 uint8 BGR frame.
        """
        if combined_mask.sum() == 0:
            return frame

        if censorship_type == "black_box":
            frame[combined_mask == 255] = 0
            return frame

        if censorship_type == "pixelate":
            pixel_size = max(4, intensity // 7)
            h, w = frame.shape[:2]
            small_w = max(1, w // pixel_size)
            small_h = max(1, h // pixel_size)
            temp = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            processed = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            kernel = intensity if intensity % 2 == 1 else intensity + 1
            processed = cv2.GaussianBlur(frame, (kernel, kernel), 0)

        alpha = combined_mask.astype(np.float32) / 255.0
        alpha = np.stack([alpha] * 3, axis=-1)

        blended = (processed.astype(np.float32) * alpha +
                   frame.astype(np.float32) * (1.0 - alpha))
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _collect_masks_from_outputs(self, outputs: dict, orig_h: int, orig_w: int) -> np.ndarray:
        """
        Combine all object masks from a single frame's SAM 3 output into one binary mask.

        Args:
            outputs: The "outputs" dict from a SAM 3 propagate response.
            orig_h: Original frame height.
            orig_w: Original frame width.

        Returns:
            HxW uint8 binary mask (255 where any object is present).
        """
        combined = np.zeros((orig_h, orig_w), dtype=np.uint8)

        masks_data = outputs.get("out_binary_masks", None)

        if masks_data is not None:
            if isinstance(masks_data, list):
                for mask_obj in masks_data:
                    if isinstance(mask_obj, torch.Tensor):
                        m = mask_obj.cpu().numpy()
                    elif isinstance(mask_obj, np.ndarray):
                        m = mask_obj
                    else:
                        continue
                    if m.ndim == 3:
                        m = m.squeeze(0)
                    if m.ndim == 3:
                        m = m.squeeze(-1)
                    if m.shape != (orig_h, orig_w):
                        m = cv2.resize(m.astype(np.float32), (orig_w, orig_h))
                        m = (m > 0.5).astype(np.uint8) * 255
                    else:
                        m = (m > 0.5).astype(np.uint8) * 255
                    combined = np.maximum(combined, m)
            elif isinstance(masks_data, torch.Tensor):
                m = masks_data.cpu().numpy()
                if m.ndim == 4:
                    m = m.squeeze(0)
                if m.ndim == 3:
                    for i in range(m.shape[0]):
                        single = m[i]
                        if single.shape != (orig_h, orig_w):
                            single = cv2.resize(single.astype(np.float32), (orig_w, orig_h))
                            single = (single > 0.5).astype(np.uint8) * 255
                        else:
                            single = (single > 0.5).astype(np.uint8) * 255
                        combined = np.maximum(combined, single)
                elif m.ndim == 2:
                    if m.shape != (orig_h, orig_w):
                        m = cv2.resize(m.astype(np.float32), (orig_w, orig_h))
                        m = (m > 0.5).astype(np.uint8) * 255
                    else:
                        m = (m > 0.5).astype(np.uint8) * 255
                    combined = np.maximum(combined, m)

        if combined.sum() == 0:
            masks_data = outputs.get("masks", None)
            if masks_data is not None:
                if isinstance(masks_data, list):
                    for mask_obj in masks_data:
                        if isinstance(mask_obj, torch.Tensor):
                            m = mask_obj.cpu().numpy()
                        elif isinstance(mask_obj, np.ndarray):
                            m = mask_obj
                        else:
                            continue
                        if m.ndim == 3:
                            m = m.squeeze(0)
                        if m.ndim == 3:
                            m = m.squeeze(-1)
                        if m.shape != (orig_h, orig_w):
                            m = cv2.resize(m.astype(np.float32), (orig_w, orig_h))
                            m = (m > 0.5).astype(np.uint8) * 255
                        else:
                            m = (m > 0.5).astype(np.uint8) * 255
                        combined = np.maximum(combined, m)

        return combined

    def _cuda_cleanup(self, frame_idx: int) -> None:
        """Perform GPU memory cleanup according to the active hardware profile."""
        if not self.device.startswith("cuda"):
            return

        if self.profile.aggressive_garbage_collection:
            torch.cuda.empty_cache()
            gc.collect()
        elif self.profile.gc_every_n_frames > 0:
            if (frame_idx + 1) % self.profile.gc_every_n_frames == 0:
                torch.cuda.empty_cache()

    def process_video(
        self,
        frame_dir: str,
        text_prompts: list[str],
        intensity: int = 25,
        censorship_type: str = "gaussian_blur",
        progress_callback=None,
    ) -> str:
        """
        Run SAM 3 segmentation + tracking on all frames and apply censorship.

        Args:
            frame_dir: Directory containing sequentially numbered JPEG frames.
            text_prompts: List of text concept strings.
            intensity: Effect intensity parameter.
            censorship_type: One of "gaussian_blur", "pixelate", "black_box".
            progress_callback: Optional callable(current, total) for progress updates.

        Returns:
            Path to the directory containing processed (censored) frames.
        """
        assert self.predictor is not None, "Model not loaded"

        frame_paths = sorted(
            glob.glob(os.path.join(frame_dir, "*.jpg")),
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
        )
        total_frames = len(frame_paths)
        if total_frames == 0:
            raise RuntimeError(f"No JPEG frames found in {frame_dir}")

        sample_frame = cv2.imread(frame_paths[0])
        orig_h, orig_w = sample_frame.shape[:2]

        output_dir = tempfile.mkdtemp(prefix="sam3_censored_")
        print(f"[Pipeline] Output frames will be saved to {output_dir}")

        session_id = None
        try:
            response = self.predictor.handle_request(
                request=dict(
                    type="start_session",
                    resource_path=frame_dir,
                )
            )
            session_id = response["session_id"]
            print(f"[Pipeline] Session started: {session_id}")

            for prompt in text_prompts:
                print(f"[Pipeline] Adding text prompt: '{prompt}'")
                self.predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,
                        text=prompt,
                    )
                )

            print(f"[Pipeline] Propagating through {total_frames} frames...")

            for response in self.predictor.handle_stream_request(
                request=dict(
                    type="propagate_in_video",
                    session_id=session_id,
                )
            ):
                frame_idx = response["frame_index"]
                outputs = response["outputs"]

                mask = self._collect_masks_from_outputs(outputs, orig_h, orig_w)

                frame = cv2.imread(frame_paths[frame_idx])
                if frame is None:
                    print(f"[WARN] Could not read frame {frame_idx}, skipping")
                    continue

                censored_frame = self._apply_censorship_to_frame(
                    frame, mask, intensity, censorship_type
                )

                out_path = os.path.join(output_dir, f"{frame_idx:05d}.jpg")
                cv2.imwrite(out_path, censored_frame)

                self._cuda_cleanup(frame_idx)

                if progress_callback is not None:
                    progress_callback(frame_idx + 1, total_frames)

                if (frame_idx + 1) % 30 == 0 or frame_idx == total_frames - 1:
                    mask_pixels = int(mask.sum() / 255)
                    print(f"  Frame {frame_idx + 1}/{total_frames}  "
                          f"(mask pixels: {mask_pixels})")

            print(f"[Pipeline] All {total_frames} frames processed.")

        except Exception as exc:
            print(f"[ERROR] During video processing: {exc}")
            raise
        finally:
            if session_id is not None:
                try:
                    self.predictor.handle_request(
                        request=dict(
                            type="close_session",
                            session_id=session_id,
                        )
                    )
                    print("[Pipeline] Session closed, GPU resources released.")
                except Exception as e:
                    print(f"[WARN] Could not close session cleanly: {e}")

            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
                gc.collect()

        return output_dir

    # ------------------------------------------------------------------ #
    #  Reassemble final video
    # ------------------------------------------------------------------ #

    def assemble_final_video(
        self,
        processed_frame_dir: str,
        audio_path: str,
        output_path: str,
        fps: float = 30.0,
    ) -> None:
        """
        Reassemble processed frames into a video and re-inject the original audio.

        Args:
            processed_frame_dir: Directory with censored JPEG frames.
            audio_path: Path to the extracted audio file.
            output_path: Destination path for the final censored video.
            fps: Frames per second of the output video.
        """
        video_no_audio = output_path + ".no_audio.mp4"

        self._run_ffmpeg([
            "-framerate", str(fps),
            "-pattern_type", "glob",
            "-i", os.path.join(processed_frame_dir, "*.jpg"),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            video_no_audio,
        ])
        print(f"[Pipeline] Video without audio created: {video_no_audio}")

        self._run_ffmpeg([
            "-i", video_no_audio,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-map", "0:v:0",
            "-map", "1:a:0",
            output_path,
        ])
        print(f"[Pipeline] Final censored video saved: {output_path}")

        if os.path.exists(video_no_audio):
            os.remove(video_no_audio)


# ====================================================================== #
#  Utility
# ====================================================================== #

def get_video_fps(video_path: str) -> float:
    """Extract the FPS of a video file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "csv=p=0",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    rate_str = result.stdout.strip()
    if "/" in rate_str:
        num, den = rate_str.split("/")
        fps = float(num) / float(den)
    else:
        fps = float(rate_str)
    return fps


def detect_gpu_vram_gb() -> float:
    """Return the total VRAM of the first GPU in GB, or 0.0 if no GPU."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)


def auto_select_profile() -> HardwareProfile:
    """Automatically pick a HardwareProfile based on detected GPU VRAM."""
    vram = detect_gpu_vram_gb()
    if vram == 0.0:
        return LOW_END_PROFILE
    if vram < 6.0:
        return LOW_END_PROFILE
    if vram <= 12.0:
        return MID_RANGE_PROFILE
    return HIGH_END_PROFILE


# ====================================================================== #
#  MAIN — CLI entry point
# ====================================================================== #

if __name__ == "__main__":
    import sys

    INPUT_VIDEO = sys.argv[1] if len(sys.argv) > 1 else "test_video.mp4"
    TEXT_PROMPTS_RAW = sys.argv[2] if len(sys.argv) > 2 else "face, license plate"
    OUTPUT_VIDEO = sys.argv[3] if len(sys.argv) > 3 else "censored_output.mp4"
    PROFILE_KEY = sys.argv[4] if len(sys.argv) > 4 else "auto"

    text_prompts = [p.strip() for p in TEXT_PROMPTS_RAW.split(",") if p.strip()]

    if not os.path.isfile(INPUT_VIDEO):
        print(f"[ERROR] Input video not found: {INPUT_VIDEO}")
        sys.exit(1)

    if PROFILE_KEY == "auto":
        profile = auto_select_profile()
    else:
        profile = HARDWARE_PROFILES.get(PROFILE_KEY, MID_RANGE_PROFILE)

    vram = detect_gpu_vram_gb()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("  SAM 3 Video Censorship Pipeline (VRAM-Adaptive)")
    print("=" * 60)
    print(f"  Input video : {INPUT_VIDEO}")
    print(f"  Prompts     : {text_prompts}")
    print(f"  Device      : {device}")
    print(f"  VRAM        : {vram:.1f} GB")
    print(f"  Profile     : {profile.label}")
    print(f"  Dtype       : {profile.dtype}")
    print(f"  Max res     : {profile.max_resolution or 'native'}")
    print(f"  Aggressive GC: {profile.aggressive_garbage_collection}")
    print(f"  Output      : {OUTPUT_VIDEO}")
    print("=" * 60)

    fps = get_video_fps(INPUT_VIDEO)
    print(f"\n[Main] Detected FPS: {fps:.2f}")

    pipeline = VideoCensorshipPipeline(
        sam3_checkpoint=None,
        device=device,
        hardware_profile=profile,
    )

    tmp_dirs: list[str] = []

    try:
        audio_path, frame_dir = pipeline.extract_audio_and_frames(INPUT_VIDEO)
        tmp_dirs.append(os.path.dirname(audio_path))

        processed_dir = pipeline.process_video(
            frame_dir=frame_dir,
            text_prompts=text_prompts,
            intensity=25,
            censorship_type="gaussian_blur",
        )
        tmp_dirs.append(processed_dir)

        pipeline.assemble_final_video(
            processed_frame_dir=processed_dir,
            audio_path=audio_path,
            output_path=OUTPUT_VIDEO,
            fps=fps,
        )

        print(f"\n[Main] DONE — Censored video saved to: {OUTPUT_VIDEO}")

    except Exception as e:
        print(f"\n[Main] FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    finally:
        for d in tmp_dirs:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
                print(f"[Main] Cleaned up temp dir: {d}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            print("[Main] CUDA cache cleared.")
