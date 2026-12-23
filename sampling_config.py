"""Fixed scale profiles used by WaveFreqAnchor inference."""

from dataclasses import dataclass


IMAGE_SIZE = 256
SAMPLING_SEED = 1
ROUTER_THRESHOLD = 0.0650
ROUTER_BLUR_KERNEL = [3, 3]
ROUTER_BLUR_SIGMA = [0.5, 0.5]


@dataclass(frozen=True)
class SamplingProfile:
    """Scale-dependent settings shared by synthetic and real-world inference."""

    scale: int
    guidance_scale: float
    structure_weight: float
    start_step: int
    stop_guidance_step: int
    anchor_size: int
    wavelet_level: int
    mwfi_start: int
    mwfi_stop: int


# The real-world router directly reuses the 8x or 16x profile below.
SCALE_PROFILES = {
    4: SamplingProfile(4, 2.5, 2.0, 500, 0, 64, 2, 300, 200),
    8: SamplingProfile(8, 3.0, 2.5, 700, 25, 32, 3, 500, 300),
    16: SamplingProfile(16, 3.5, 3.0, 800, 50, 16, 4, 600, 400),
}


def get_scale_profile(scale: int) -> SamplingProfile:
    try:
        return SCALE_PROFILES[scale]
    except KeyError as exc:
        raise ValueError(f"Unsupported scale: {scale}") from exc


def select_real_world_scale(frequency_ratio: float) -> int:
    """Select one of the shared scale profiles for an unknown degradation."""
    return 8 if frequency_ratio >= ROUTER_THRESHOLD else 16
