"""Multimodal signal adapters for PulseGate."""

from pulsegate.adapters.audio import (
    MicrophoneAudioAdapter,
    extract_wav_energy_features,
    synthesize_wav_bytes,
)
from pulsegate.adapters.base import SignalAdapter
from pulsegate.adapters.device import (
    DEFAULT_METRIC_THRESHOLDS,
    ScreenSnapshotAdapter,
    SystemMetricAdapter,
    compute_phash,
    hamming_distance,
    synthesize_screen_frame,
)
from pulsegate.adapters.office import OfficeTextAdapter

__all__ = [
    "DEFAULT_METRIC_THRESHOLDS",
    "MicrophoneAudioAdapter",
    "OfficeTextAdapter",
    "ScreenSnapshotAdapter",
    "SignalAdapter",
    "SystemMetricAdapter",
    "compute_phash",
    "extract_wav_energy_features",
    "hamming_distance",
    "synthesize_screen_frame",
    "synthesize_wav_bytes",
]
