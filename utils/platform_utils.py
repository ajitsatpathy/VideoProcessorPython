import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2

from utils.logger import logger


def get_project_root() -> Path:
    """Returns the absolute Path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def is_macos() -> bool:
    """Returns True if the current operating system is macOS (Darwin)."""
    return sys.platform == "darwin"


def is_windows() -> bool:
    """Returns True if the current operating system is Windows."""
    return sys.platform == "win32"


def get_os_name() -> str:
    """Returns a normalized OS identifier: 'macos', 'windows', or 'linux'."""
    if is_macos():
        return "macos"
    elif is_windows():
        return "windows"
    return "linux"


def get_torch_device(enable_gpu: bool = True) -> str:
    """
    Selects the optimal PyTorch compute device based on platform capabilities.
    - If enable_gpu is False: returns 'cpu'.
    - On Windows/Linux with NVIDIA GPU: returns 'cuda'.
    - On macOS with Apple Silicon: returns 'mps' (Metal Performance Shaders).
    - Otherwise falls back to 'cpu'.
    """
    if not enable_gpu:
        return "cpu"

    try:
        import torch

        # NVIDIA CUDA (Windows / Linux)
        if torch.cuda.is_available():
            return "cuda"

        # Apple Silicon Metal Performance Shaders (macOS)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            # Enable PyTorch MPS fallback to CPU for unsupported operators
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            return "mps"
    except Exception as e:
        logger.debug(f"Device detection encountered non-fatal error: {e}")

    return "cpu"


def get_opencv_dnn_backend_target(enable_gpu: bool = True) -> Tuple[int, int]:
    """
    Returns (backend_id, target_id) for OpenCV DNN.
    On CUDA-capable machines with enable_gpu=True, uses CUDA backend.
    On macOS (and other platforms without CUDA), uses the OpenCV backend with CPU target,
    leveraging Apple Accelerate / NEON SIMD optimizations.
    """
    if enable_gpu and hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
        return cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA
    return cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU


def get_preferred_video_codecs() -> List[str]:
    """
    Returns prioritized list of fourcc codec identifiers for .mp4 container creation.
    - On macOS: prefers 'avc1' (native H.264 for AVFoundation and QuickTime Player compatibility),
      followed by 'mp4v' and 'H264'.
    - On Windows / Linux: prefers 'mp4v' (universally built into OpenCV VideoWriter),
      followed by 'avc1' and 'XVID'.
    """
    if is_macos():
        return ["avc1", "mp4v", "H264"]
    return ["mp4v", "avc1", "XVID"]


def create_video_writer(
    output_path: Union[str, Path], fps: float, width: int, height: int
) -> Tuple[cv2.VideoWriter, str]:
    """
    Creates and validates an OpenCV VideoWriter with platform-optimized fourcc codecs.
    Tries preferred codecs sequentially until one successfully initializes.
    Raises RuntimeError if no codec succeeds.
    """
    codecs = get_preferred_video_codecs()
    output_str = str(output_path)
    safe_fps = float(fps) if fps and fps > 0 else 30.0

    for codec in codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(output_str, fourcc, safe_fps, (width, height))
            if writer.isOpened():
                logger.info(
                    f"VideoWriter initialized successfully with codec '{codec}' "
                    f"({width}x{height} @ {safe_fps:.1f} fps) -> {output_str}"
                )
                return writer, codec
            writer.release()
        except Exception as e:
            logger.debug(f"Codec '{codec}' failed for {output_str}: {e}")

    # Fallback to standard mp4v
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_str, fourcc, safe_fps, (width, height))
    if writer.isOpened():
        logger.info(f"VideoWriter initialized with fallback 'mp4v' codec -> {output_str}")
        return writer, "mp4v"

    raise RuntimeError(
        f"Failed to initialize VideoWriter for '{output_str}' with codecs {codecs}. "
        f"Ensure video dimensions ({width}x{height}) and fps ({safe_fps}) are valid."
    )


def find_ffmpeg_executable() -> str:
    """
    Locates the FFmpeg executable across macOS and Windows environments.
    Checks:
    1. imageio_ffmpeg bundled binary
    2. System PATH
    3. Standard macOS Homebrew (/opt/homebrew/bin/ffmpeg, /usr/local/bin/ffmpeg) and MacPorts
    4. Standard Windows install paths (Chocolatey, Scoop, manual)
    """
    # 1. imageio_ffmpeg bundled binary
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass

    # 2. System PATH
    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    # 3. macOS standard package manager directories
    if is_macos():
        mac_candidates = [
            "/opt/homebrew/bin/ffmpeg",  # Apple Silicon Homebrew
            "/usr/local/bin/ffmpeg",    # Intel Homebrew
            "/opt/local/bin/ffmpeg",    # MacPorts
            "/usr/bin/ffmpeg",
        ]
        for cand in mac_candidates:
            if os.path.exists(cand) and os.access(cand, os.X_OK):
                return cand

    # 4. Windows standard install directories
    if is_windows():
        win_candidates = [
            r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe"),
            os.path.expanduser(r"~\scoop\shims\ffmpeg.exe"),
        ]
        for cand in win_candidates:
            if os.path.exists(cand):
                return cand

    return "ffmpeg"


def resolve_project_path(path_input: Union[str, Path, None]) -> Optional[Path]:
    """
    Resolves a file or directory path safely across platforms:
    - Expands user home directories (e.g. ~/Videos)
    - Checks if the path exists directly
    - Checks if the path exists relative to the project root
    - Returns Path object or None if input is empty
    """
    if not path_input:
        return None

    path_obj = Path(os.path.expanduser(str(path_input)))
    if path_obj.exists():
        return path_obj.resolve()

    root_candidate = get_project_root() / path_input
    if root_candidate.exists():
        return root_candidate.resolve()

    return path_obj
