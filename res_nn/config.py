"""Centralized configuration dataclasses for NDP120 Dual-Path RES-NN."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class AudioDSPConfig:
    """STFT grid & front-end parameters (NN & UniversalResNNFeatureExtractor are geometry/AEC decoupled)."""

    sample_rate: int = 16000
    fft_size: int = 512
    hop_size: int = 256
    num_mics: int = 2
    mic_spacing_mm: float = 71.0
    target_az_deg: float = 90.0
    highpass_hz: float = 80.0
    kalman_partitions: int = 6
    max_delay_samples: int = 768
    causal_margin_samples: int = 16
    psd_tau_s: float = 0.064
    coherence_tau_s: float = 0.128
    q18_shift: int = 18
    cmn_tau_s: float = 1.6

    @property
    def num_freqs(self) -> int:
        return self.fft_size // 2 + 1

    @property
    def active_bins(self) -> int:
        return self.fft_size // 2


@dataclass(frozen=True)
class ModelConfig:
    """Dual-Path 32-ERB Subband + 48-Bin LF Harmonic + Fullband GRU (~51K INT8 weights)."""

    num_erb_bands: int = 32
    sb_in_features: int = 4
    sb_hidden: int = 16
    sb_groups: int = 4
    sb_proj_per_group: int = 16  # 4 * 16 = 64

    num_lf_bins: int = 48
    lf_in_features: int = 3
    lf_hidden: int = 24

    fb_hidden: int = 64
    vad_head_out: int = 4  # padded to multiple of 4 for HiFi3 SIMD; index 0 is p_speech

    # Fidelity-first dynamic comfort floor (-22 dB during speech, -35 dB during pure echo/silence)
    speech_floor_db: float = -22.0
    echo_floor_db: float = -35.0
    vad_attack_alpha: float = 0.20
    vad_release_alpha: float = 0.85

    # Fixed-point Q formats (shared between QAT and pure-integer emulator)
    input_q: int = 8
    act_q: int = 11
    state_q: int = 15
    lut_intervals: int = 64

    @property
    def sb_proj_dim(self) -> int:
        return self.sb_groups * self.sb_proj_per_group

    @property
    def fb_in_dim(self) -> int:
        return self.sb_proj_dim + self.lf_hidden

    @property
    def erb_head_in_dim(self) -> int:
        return self.fb_hidden + self.sb_proj_dim

    @property
    def lf_head_in_dim(self) -> int:
        return self.fb_hidden + self.lf_hidden

    @property
    def speech_floor_linear(self) -> float:
        return float(10.0 ** (self.speech_floor_db / 20.0))

    @property
    def echo_floor_linear(self) -> float:
        return float(10.0 ** (self.echo_floor_db / 20.0))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SynthConfig:
    """Geometry- & front-end-decoupled room simulation and nonlinear loudspeaker echo synthesis parameters."""

    clip_seconds: float = 4.0
    early_refl_ms: float = 40.0
    early_fade_ms: float = 5.0
    rt60_min_s: float = 0.12
    rt60_max_s: float = 0.60
    mic_spacing_min_mm: float = 35.0
    mic_spacing_max_mm: float = 120.0
    mic_spacing_mm: Optional[float] = None  # None = sample uniformly in [min, max] for array-geometry decoupling
    # Front-end diversity probabilities (decouples NN from 2-mic / Kalman-only assumptions)
    prob_single_mic: float = 0.15
    prob_aec_mismatch: float = 0.15
    # 4-regime scenario probabilities (must sum to 1.0)
    prob_double_talk: float = 0.40
    prob_far_only: float = 0.20
    prob_near_noise: float = 0.25
    prob_clean_near: float = 0.15
    # Signal level ranges
    ser_min_db: float = -10.0
    ser_max_db: float = 12.0
    snr_min_db: float = -5.0
    snr_max_db: float = 25.0
    clean_snr_min_db: float = 25.0
    clean_snr_max_db: float = 40.0
    delay_min_samples: int = 16
    delay_max_samples: int = 480
    prob_nonlinear_echo: float = 0.75
    mic_mismatch_max_db: float = 1.2


@dataclass(frozen=True)
class TrainConfig:
    """Two-stage FP32 -> HiFi3 INT8/INT16 QAT training hyperparameters (max-quality hardware-auto defaults)."""

    fp32_epochs: int = 35
    qat_epochs: int = 25
    batch_size: int = 0       # 0 = auto-probe largest safe batch size for actual GPU/CPU
    fp32_lr: float = 1.5e-3
    qat_lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    grad_clip_norm: float = 2.0
    ema_decay: float = 0.999  # Exponential Moving Average decay (<=0 disables EMA)
    aug_prob: float = 0.50    # On-GPU feature jitter & spatial dropout probability during training
    num_workers: int = -1     # -1 = auto-select based on CPU cores & storage mode
    cache_mode: str = "auto"  # "auto" | "vram_preload" | "ram_preload" | "nvme_mmap" | "local_ssd" | "stream"
    use_cuda_graph: bool = True  # Capture static-shape Phase 2 QAT training step in CUDAGraph on CUDA
    export_c: bool = True     # Set False (--skip-c-export) to skip C header generation during Python iteration
    seed: int = 20261211

    # Intelligibility-first hybrid loss weights
    compress_exp: float = 0.3
    speech_under_weight: float = 2.0
    silence_over_weight: float = 2.0
    l2_loss_weight: float = 0.25
    mod_loss_weight: float = 0.30
    smooth_loss_weight: float = 0.05
    lf_loss_weight: float = 0.40
    vad_loss_weight: float = 0.15


@dataclass(frozen=True)
class DrivePaths:
    """Standard Google Drive layout for persistent corpus, shards, checkpoints, and exports."""

    root: Path

    @property
    def raw_corpora(self) -> Path:
        return self.root / "raw_corpora"

    @property
    def shards_train(self) -> Path:
        return self.root / "shards" / "train"

    @property
    def shards_val(self) -> Path:
        return self.root / "shards" / "val"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def eval_audio(self) -> Path:
        return self.root / "eval_audio_samples"
