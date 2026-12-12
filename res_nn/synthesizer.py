"""Geometry-Decoupled 2-Mic ShoeBox RIR + Nonlinear Loudspeaker Echo + 40 ms Early-Reflection Target Synthesizer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyroomacoustics as pra
from scipy.signal import butter, fftconvolve, lfilter

from .audio_io import fit_length, read_audio
from .config import AudioDSPConfig, SynthConfig
from .dsp_frontend import _batch_stft_rfft, highpass_coeffs

SCENARIO_DOUBLE_TALK = 0
SCENARIO_FAR_ONLY = 1
SCENARIO_NEAR_NOISE = 2
SCENARIO_CLEAN_NEAR = 3


@dataclass
class SynthClip:
    """One synthesized 2-mic + far-end training clip with 40 ms early-reflection clean target."""

    far: np.ndarray          # (N,) float32
    mic_2ch: np.ndarray      # (N, 2) float32
    s_early_mag: np.ndarray  # (T, 257) float32 target magnitude spectrum
    vad_label: np.ndarray    # (T,) uint8 frame-level near-end speech activity
    scenario: int            # 0=DT, 1=FarOnly, 2=NearNoise, 3=CleanNear
    delay_samples: int
    mic_spacing_mm: float = 71.0


def _apply_loudspeaker_nonlinearity(x: np.ndarray, rng: np.random.Generator, enable_nl: bool) -> np.ndarray:
    """Simulate compact EVB/smart-speaker high-pass rolloff + asymmetric harmonic clipping."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(arr)))
    if peak < 1.0e-7:
        return arr.astype(np.float32)
    xn = arr / peak

    # Small loudspeaker low-end rolloff (90-180 Hz)
    fc = float(rng.uniform(90.0, 180.0))
    b, a = butter(2, fc / 8000.0, btype="highpass")
    y = lfilter(b, a, xn)

    if enable_nl:
        a2 = float(rng.uniform(-0.15, 0.15))
        a3 = float(rng.uniform(-0.20, 0.25))
        drive = float(rng.uniform(0.9, 2.8))
        poly = y + a2 * (y * y) + a3 * (y * y * y)
        y = np.tanh(drive * poly) / math.tanh(drive)
        # Subtle asymmetric hard-clipping in 30% of nonlinear cases
        if float(rng.random()) < 0.30:
            clip_hi = float(rng.uniform(0.65, 0.92))
            clip_lo = -float(rng.uniform(0.65, 0.92))
            y = np.clip(y, clip_lo, clip_hi)

    y_rms = float(np.sqrt(np.mean(y * y)) + 1.0e-9)
    x_rms = float(np.sqrt(np.mean(arr * arr)) + 1.0e-9)
    return (y * (x_rms / y_rms)).astype(np.float32)


def _truncate_early_rir(rir_2ch: np.ndarray, fs: int, early_ms: float = 40.0, fade_ms: float = 5.0) -> np.ndarray:
    """Keep direct path + ``early_ms`` early reflections with a smooth half-Hann tail."""
    r = np.asarray(rir_2ch, dtype=np.float64)
    peak_idx = int(np.argmax(np.abs(r[0])))
    end_idx = min(r.shape[1], peak_idx + int(round(early_ms * fs / 1000.0)))
    fade_len = max(1, int(round(fade_ms * fs / 1000.0)))
    out = np.zeros_like(r)
    out[:, :end_idx] = r[:, :end_idx]
    f0 = max(0, end_idx - fade_len)
    if end_idx > f0:
        n = end_idx - f0
        win = 0.5 * (1.0 + np.cos(np.pi * np.arange(n, dtype=np.float64) / float(n)))
        out[:, f0:end_idx] *= win[None, :]
    return out


def _place_in_room(
    center: np.ndarray,
    room_dim: np.ndarray,
    az_deg: float,
    dist_m: float,
    z_m: float,
    margin: float = 0.25,
) -> np.ndarray:
    rad = math.radians(az_deg)
    pos = np.array(
        [
            center[0] + dist_m * math.cos(rad),
            center[1] + dist_m * math.sin(rad),
            z_m,
        ],
        dtype=np.float64,
    )
    return np.clip(pos, margin, room_dim - margin)


def simulate_2mic_rirs(
    rng: np.random.Generator,
    fs: int = 16000,
    spacing_mm: float = 71.0,
    rt60_range: Tuple[float, float] = (0.12, 0.60),
    num_noise_sources: int = 1,
) -> Dict[str, np.ndarray]:
    """Simulate a randomized ShoeBox room with a 71 mm 2-mic array and near/far/noise RIRs."""
    room_dim = np.array(
        [
            float(rng.uniform(3.2, 7.5)),
            float(rng.uniform(3.0, 6.8)),
            float(rng.uniform(2.4, 3.4)),
        ],
        dtype=np.float64,
    )
    rt60 = float(rng.uniform(rt60_range[0], rt60_range[1]))
    try:
        e_abs, max_order = pra.inverse_sabine(rt60, room_dim)
        max_order = int(min(max_order, 14))
    except ValueError:
        e_abs, max_order = 0.35, 8

    # Place 71 mm 2-mic array along x-axis (broadside = 90 deg along +y)
    d_m = float(spacing_mm) / 1000.0
    center = np.array(
        [
            float(rng.uniform(0.9, room_dim[0] - 0.9)),
            float(rng.uniform(0.9, room_dim[1] - 0.9)),
            float(rng.uniform(0.8, 1.5)),
        ],
        dtype=np.float64,
    )
    mic_locs = np.array(
        [
            [center[0] - 0.5 * d_m, center[0] + 0.5 * d_m],
            [center[1], center[1]],
            [center[2], center[2]],
        ],
        dtype=np.float64,
    )

    room = pra.ShoeBox(room_dim, fs=fs, materials=pra.Material(e_abs), max_order=max_order)
    room.add_microphone_array(mic_locs)

    # Near-end target near broadside 90 deg (+/- 20 deg in 85% clips, +/- 35 deg in 15%)
    az_span = 20.0 if float(rng.random()) < 0.85 else 35.0
    near_az = 90.0 + float(rng.uniform(-az_span, az_span))
    near_pos = _place_in_room(center, room_dim, near_az, float(rng.uniform(0.35, 1.8)), float(rng.uniform(1.0, 1.75)))
    room.add_source(near_pos)

    # Far-end loudspeaker at arbitrary azimuth (0-360 deg, often close to EVB 0.15-2.0 m)
    far_az = float(rng.uniform(0.0, 360.0))
    far_pos = _place_in_room(center, room_dim, far_az, float(rng.uniform(0.15, 2.2)), float(rng.uniform(0.7, 1.6)))
    room.add_source(far_pos)

    for _ in range(num_noise_sources):
        n_az = float(rng.uniform(0.0, 360.0))
        n_pos = _place_in_room(center, room_dim, n_az, float(rng.uniform(0.5, 2.8)), float(rng.uniform(0.6, 2.0)))
        room.add_source(n_pos)

    room.compute_rir()

    def _pack_pair(src_idx: int) -> np.ndarray:
        r0 = np.asarray(room.rir[0][src_idx], dtype=np.float64)
        r1 = np.asarray(room.rir[1][src_idx], dtype=np.float64)
        L = max(len(r0), len(r1))
        out = np.zeros((2, L), dtype=np.float64)
        out[0, : len(r0)] = r0
        out[1, : len(r1)] = r1
        return out

    result: Dict[str, np.ndarray] = {
        "near": _pack_pair(0),
        "far": _pack_pair(1),
    }
    for i in range(num_noise_sources):
        result[f"noise{i}"] = _pack_pair(2 + i)
    return result


def _convolve_2ch(sig: np.ndarray, rir_2ch: np.ndarray, n_samples: int) -> np.ndarray:
    out = np.zeros((n_samples, 2), dtype=np.float64)
    for ch in range(2):
        y = fftconvolve(sig, rir_2ch[ch])[:n_samples]
        out[:, ch] = y
    return out


def _scale_to_rms(x: np.ndarray, target_rms: float) -> np.ndarray:
    cur = float(np.sqrt(np.mean(x * x)) + 1.0e-12)
    return x * (target_rms / cur)


def _compute_target_spec_and_vad(
    target_pcm: np.ndarray,
    dsp_cfg: AudioDSPConfig,
    level_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pass clean 40ms early-reflection DS target through exact 80 Hz HPF + 512/256 batched STFT."""
    hop = dsp_cfg.hop_size
    nfft = dsp_cfg.fft_size
    n_samples = len(target_pcm)
    n_chunks = (n_samples + hop - 1) // hop
    pad = np.zeros(n_chunks * hop, dtype=np.float64)
    pad[:n_samples] = target_pcm

    if dsp_cfg.highpass_hz > 0.0:
        b, a = highpass_coeffs(dsp_cfg.highpass_hz, float(dsp_cfg.sample_rate))
        hp_all = lfilter(b, a, pad)
    else:
        hp_all = pad

    idx = np.arange(nfft, dtype=np.float64)
    win = np.sqrt(0.5 * (1.0 - np.cos((2.0 * np.pi * idx) / float(nfft))))
    specs = _batch_stft_rfft(hp_all, win, hop, nfft)  # (n_chunks, 257)
    specs[:, 0] = 0.0
    specs[:, 1] = 0.0
    specs[:, -1] = 0.0
    mags = np.abs(specs).astype(np.float32)

    # Align VAD energy with the exact 512-sample windowed STFT frame and normalize out global level scaling
    if n_chunks > 0:
        hp_pad = np.zeros(n_chunks * hop + (nfft - hop), dtype=np.float64)
        hp_pad[nfft - hop : nfft - hop + n_chunks * hop] = hp_all
        s0 = hp_pad.strides[0]
        win_frames = np.lib.stride_tricks.as_strided(hp_pad, shape=(n_chunks, nfft), strides=(hop * s0, s0))
        win_sq = win * win
        frame_energy = (win_frames * win_frames) @ win_sq / float(np.sum(win_sq))
    else:
        frame_energy = np.zeros(0, dtype=np.float64)

    inv_scale_sq = 1.0 / max(float(level_scale) * float(level_scale), 1.0e-12)
    norm_energy = frame_energy * inv_scale_sq
    p95 = float(np.percentile(norm_energy, 95)) if n_chunks > 0 else 0.0
    abs_floor = 10.0 ** (-45.0 / 10.0)
    rel_floor = p95 * (10.0 ** (-35.0 / 10.0))
    thresh = max(abs_floor, rel_floor)
    vad = (norm_energy > thresh).astype(np.uint8)
    return mags, vad


def synthesize_clip_from_waveforms(
    near_dry: np.ndarray,
    far_dry: np.ndarray,
    noise_dry: np.ndarray,
    rng: np.random.Generator,
    dsp_cfg: Optional[AudioDSPConfig] = None,
    synth_cfg: Optional[SynthConfig] = None,
    scenario: Optional[int] = None,
    single_mic: bool = False,
) -> SynthClip:
    """Synthesize one 2-mic (or 1-mic target) + far-end clip with 40 ms early-reflection clean target."""
    dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    scfg = SynthConfig() if synth_cfg is None else synth_cfg
    fs = dcfg.sample_rate
    n_samples = int(round(scfg.clip_seconds * fs))

    if scenario is None:
        probs = np.array(
            [scfg.prob_double_talk, scfg.prob_far_only, scfg.prob_near_noise, scfg.prob_clean_near],
            dtype=np.float64,
        )
        probs /= np.sum(probs)
        scenario = int(rng.choice(4, p=probs))

    spacing_mm = (
        float(scfg.mic_spacing_mm)
        if scfg.mic_spacing_mm is not None
        else float(rng.uniform(scfg.mic_spacing_min_mm, scfg.mic_spacing_max_mm))
    )
    rirs = simulate_2mic_rirs(
        rng=rng,
        fs=fs,
        spacing_mm=spacing_mm,
        rt60_range=(scfg.rt60_min_s, scfg.rt60_max_s),
        num_noise_sources=1,
    )
    near_rir = rirs["near"]
    near_rir_early = _truncate_early_rir(near_rir, fs, scfg.early_refl_ms, scfg.early_fade_ms)
    far_rir = rirs["far"]
    noise_rir = rirs["noise0"]

    near_sig = fit_length(near_dry, n_samples, rng).astype(np.float64)
    far_sig = fit_length(far_dry, n_samples, rng).astype(np.float64)
    noise_sig = fit_length(noise_dry, n_samples, rng).astype(np.float64)

    # Normalize dry sources to consistent RMS before mixing
    near_rms = 0.08
    near_2ch = np.zeros((n_samples, 2), dtype=np.float64)
    near_early_scaled = np.zeros((n_samples, 2), dtype=np.float64)
    if scenario != SCENARIO_FAR_ONLY:
        near_full = _convolve_2ch(near_sig, near_rir, n_samples)
        near_early_2ch = _convolve_2ch(near_sig, near_rir_early, n_samples)
        cur_rms = float(np.sqrt(np.mean(near_full * near_full)) + 1.0e-12)
        gain = near_rms / cur_rms
        near_2ch = near_full * gain
        near_early_scaled = near_early_2ch * gain

    # Far-end reference & nonlinear delayed echo
    far_ref = np.zeros(n_samples, dtype=np.float64)
    echo_2ch = np.zeros((n_samples, 2), dtype=np.float64)
    delay_samples = 0
    if scenario in (SCENARIO_DOUBLE_TALK, SCENARIO_FAR_ONLY):
        delay_samples = int(rng.integers(scfg.delay_min_samples, scfg.delay_max_samples + 1))
        far_ref = _scale_to_rms(far_sig, 0.12)
        enable_nl = bool(float(rng.random()) < scfg.prob_nonlinear_echo)
        far_spkr = _apply_loudspeaker_nonlinearity(far_ref, rng, enable_nl=enable_nl).astype(np.float64)
        echo_raw = _convolve_2ch(far_spkr, far_rir, n_samples)
        if delay_samples > 0:
            echo_delayed = np.zeros_like(echo_raw)
            echo_delayed[delay_samples:] = echo_raw[:-delay_samples]
            echo_raw = echo_delayed
        if scenario == SCENARIO_DOUBLE_TALK:
            ser_db = float(rng.uniform(scfg.ser_min_db, scfg.ser_max_db))
            echo_rms = near_rms * (10.0 ** (-ser_db / 20.0))
        else:
            echo_rms = float(10.0 ** (rng.uniform(-24.0, -10.0) / 20.0))
        echo_2ch = _scale_to_rms(echo_raw, echo_rms)

    # Point-source noise + MEMS self-noise
    noise_2ch = _convolve_2ch(noise_sig, noise_rir, n_samples)
    if scenario == SCENARIO_CLEAN_NEAR:
        snr_db = float(rng.uniform(scfg.clean_snr_min_db, scfg.clean_snr_max_db))
        noise_2ch = _scale_to_rms(noise_2ch, near_rms * (10.0 ** (-snr_db / 20.0)))
    elif scenario == SCENARIO_FAR_ONLY:
        n_rms = float(10.0 ** (rng.uniform(-48.0, -28.0) / 20.0))
        noise_2ch = _scale_to_rms(noise_2ch, n_rms)
    else:
        snr_db = float(rng.uniform(scfg.snr_min_db, scfg.snr_max_db))
        noise_2ch = _scale_to_rms(noise_2ch, near_rms * (10.0 ** (-snr_db / 20.0)))

    self_noise_rms = float(10.0 ** (rng.uniform(-68.0, -44.0) / 20.0))
    mic_2ch = near_2ch + echo_2ch + noise_2ch + rng.normal(0.0, self_noise_rms, size=(n_samples, 2))

    # Realistic slight EVB mic gain mismatch (+/- 1.2 dB on mic1), mirrored into 2-mic DS target
    mm_db = float(rng.uniform(-scfg.mic_mismatch_max_db, scfg.mic_mismatch_max_db))
    mm_gain = 10.0 ** (mm_db / 20.0)
    mic_2ch[:, 1] *= mm_gain
    if scenario == SCENARIO_FAR_ONLY:
        target_ds = np.zeros(n_samples, dtype=np.float64)
    elif single_mic:
        target_ds = near_early_scaled[:, 0]
    else:
        target_ds = 0.5 * (near_early_scaled[:, 0] + mm_gain * near_early_scaled[:, 1])

    # Global level randomization & peak anti-clipping
    target_lvl = float(10.0 ** (rng.uniform(-24.0, -6.0) / 20.0))
    cur_peak = max(float(np.max(np.abs(mic_2ch))), float(np.max(np.abs(target_ds))), 1.0e-6)
    scale = min(target_lvl / cur_peak, 0.95 / cur_peak)
    mic_2ch *= scale
    target_ds *= scale

    s_early_mag, vad_label = _compute_target_spec_and_vad(target_ds, dcfg, level_scale=scale)
    if scenario == SCENARIO_FAR_ONLY:
        s_early_mag.fill(0.0)
        vad_label.fill(0)

    return SynthClip(
        far=far_ref.astype(np.float32),
        mic_2ch=mic_2ch.astype(np.float32),
        s_early_mag=s_early_mag,
        vad_label=vad_label,
        scenario=scenario,
        delay_samples=delay_samples,
        mic_spacing_mm=spacing_mm,
    )


def synthesize_clip_from_manifest(
    manifest: Dict[str, Sequence[str]],
    rng: np.random.Generator,
    dsp_cfg: Optional[AudioDSPConfig] = None,
    synth_cfg: Optional[SynthConfig] = None,
    single_mic: bool = False,
) -> SynthClip:
    """Sample bilingual speech / noise / music from a manifest and synthesize one 2-mic clip."""
    dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    zh_list = manifest.get("speech_zh", [])
    en_list = manifest.get("speech_en", [])
    noise_list = manifest.get("noise", [])
    music_list = manifest.get("music", [])
    farend_extra = manifest.get("farend_extra", [])

    # 50/50 Mandarin & English when both are available
    if zh_list and en_list:
        speech_pool = zh_list if float(rng.random()) < 0.50 else en_list
    else:
        speech_pool = zh_list if zh_list else en_list
    if not speech_pool:
        raise ValueError("Manifest contains no speech files")

    near_path = speech_pool[int(rng.integers(0, len(speech_pool)))]
    near_dry, _ = read_audio(near_path, target_sr=dcfg.sample_rate, mono=True)

    # Far-end: 50% music, 35% speech (prevents far-end voice leakage), 15% AEC-Challenge extra
    r_fe = float(rng.random())
    if farend_extra and r_fe < 0.15:
        far_pool = farend_extra
    elif music_list and r_fe < 0.65:
        far_pool = music_list
    else:
        far_pool = speech_pool
    far_path = far_pool[int(rng.integers(0, len(far_pool)))]
    far_dry, _ = read_audio(far_path, target_sr=dcfg.sample_rate, mono=True)

    if noise_list:
        noise_path = noise_list[int(rng.integers(0, len(noise_list)))]
        noise_dry, _ = read_audio(noise_path, target_sr=dcfg.sample_rate, mono=True)
    else:
        noise_dry = rng.normal(0.0, 0.1, size=int(dcfg.sample_rate * 4.0)).astype(np.float32)

    return synthesize_clip_from_waveforms(
        near_dry, far_dry, noise_dry, rng, dsp_cfg=dcfg, synth_cfg=synth_cfg, single_mic=single_mic
    )
