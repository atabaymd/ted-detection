"""Device detection with Apple Silicon MPS support."""

import torch


def get_device(preferred: str = "auto") -> str:
    """Get best available compute device.

    Priority: CUDA > MPS (Apple Silicon) > CPU
    """
    if preferred not in ("auto", "cuda", "mps", "cpu"):
        preferred = "auto"

    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    if preferred == "mps" and torch.backends.mps.is_available():
        return "mps"
    if preferred != "auto":
        return preferred

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
