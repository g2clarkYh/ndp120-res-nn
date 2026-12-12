"""End-to-end A/B evaluation CLI on real EVB 2-mic + far WAV recordings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from .audio_io import read_audio, write_wav_pcm16
from .config import AudioDSPConfig, ModelConfig
from .dsp_frontend import DspFrontEnd, synthesize_from_spectra
from .int_infer import PureIntResNNEmulator, extract_exported_weights
from .metrics import evaluate_pair
from .model import ResNNDualPathGru
from .quant import Q15_UNIT


def evaluate_wav_recording(
    mic2ch_path: Path | str,
    out_dir: Path | str,
    far_path: Optional[Path | str] = None,
    ckpt_path: Optional[Path | str] = None,
    clean_ref_path: Optional[Path | str] = None,
    tdc_mode: str = "online",
    bypass_aec: bool = False,
) -> Dict[str, Any]:
    """Process real 2-mic (+ optional far) WAV through Linear AFE, FP32 NN, and INT8 Pure-Integer NN."""
    dcfg = AudioDSPConfig()
    mcfg = ModelConfig()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    mic_raw, _ = read_audio(mic2ch_path, target_sr=dcfg.sample_rate, mono=False)
    if mic_raw.ndim == 1:
        mic_2ch = mic_raw[:, None]
        num_mics = 1
    else:
        mic_2ch = mic_raw[:, :2]
        num_mics = mic_2ch.shape[1]
    n_samples = len(mic_2ch)

    if far_path is not None:
        far, _ = read_audio(far_path, target_sr=dcfg.sample_rate, mono=True)
    else:
        far = np.zeros(n_samples, dtype=np.float32)

    clean_ref: Optional[np.ndarray] = None
    if clean_ref_path is not None:
        clean_ref, _ = read_audio(clean_ref_path, target_sr=dcfg.sample_rate, mono=True)

    fe = DspFrontEnd(dsp_cfg=dcfg, tdc_mode=tdc_mode, num_mics=num_mics)
    clip = fe.process_clip(far, mic_2ch, compensate_latency=True, bypass_aec=bypass_aec)

    state: Optional[Dict[str, Any]] = None
    if ckpt_path is not None:
        try:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(state.get("model_cfg"), dict):
            mcfg = ModelConfig(**state["model_cfg"])

    model = ResNNDualPathGru(model_cfg=mcfg, dsp_cfg=dcfg)
    if state is not None:
        model.load_state_dict(state["model_state_dict"])
    model.eval()

    # FP32 inference
    model.set_qat(False)
    erb_t = torch.from_numpy(clip.erb_q8.astype(np.float32)).unsqueeze(0)
    lf_t = torch.from_numpy(clip.lf_q8.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        out_fp32, _ = model(erb_t, lf_t)
    g_fp32 = out_fp32.g_final[0].numpy()
    pcm_fp32 = synthesize_from_spectra(clip.e_sp, g_fp32, dsp_cfg=dcfg, n_samples=n_samples)

    # Pure-integer HiFi3 INT8/INT16 inference (calibrate w_q when loading a non-QAT FP32 checkpoint)
    is_qat_ckpt = bool(state.get("qat_enabled", False)) if state is not None else False
    if is_qat_ckpt:
        model.set_qat(True, freeze_scales=True)
    else:
        model.set_qat(True, freeze_scales=False)
        model.set_qat(True, freeze_scales=True)
    exported = extract_exported_weights(model)
    emu = PureIntResNNEmulator(exported)
    g_q15, p_sp_q15 = emu.process_sequence(clip.erb_q8, clip.lf_q8)
    g_int8 = g_q15.astype(np.float32) / float(Q15_UNIT)
    pcm_int8 = synthesize_from_spectra(clip.e_sp, g_int8, dsp_cfg=dcfg, n_samples=n_samples)

    stem = Path(mic2ch_path).stem
    p_mic0 = write_wav_pcm16(out_root / f"{stem}_mic0.wav", mic_2ch[:, 0], dcfg.sample_rate)
    p_lin = write_wav_pcm16(out_root / f"{stem}_linear.wav", clip.linear_pcm, dcfg.sample_rate)
    p_fp32 = write_wav_pcm16(out_root / f"{stem}_nn_fp32.wav", pcm_fp32, dcfg.sample_rate)
    p_int8 = write_wav_pcm16(out_root / f"{stem}_nn_int8.wav", pcm_int8, dcfg.sample_rate)

    report: Dict[str, Any] = {
        "input_mic": str(mic2ch_path),
        "input_far": str(far_path) if far_path is not None else None,
        "checkpoint": str(ckpt_path) if ckpt_path is not None else "untrained_init",
        "num_samples": n_samples,
        "num_frames": int(clip.erb_q8.shape[0]),
        "tdc_delay_samples": clip.tdc_delay_samples,
        "tdc_locked": clip.tdc_locked,
        "mean_p_speech_int8": float(np.mean(p_sp_q15.astype(np.float64) / float(Q15_UNIT))) if p_sp_q15.size else 0.0,
        "outputs": {
            "mic0": str(p_mic0),
            "linear": str(p_lin),
            "nn_fp32": str(p_fp32),
            "nn_int8": str(p_int8),
        },
        "metrics": {
            "linear": evaluate_pair(mic_2ch[:, 0], clip.linear_pcm, clean_ref, dcfg.sample_rate),
            "nn_fp32": evaluate_pair(mic_2ch[:, 0], pcm_fp32, clean_ref, dcfg.sample_rate),
            "nn_int8": evaluate_pair(mic_2ch[:, 0], pcm_int8, clean_ref, dcfg.sample_rate),
        },
    }
    (out_root / f"{stem}_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate trained RES-NN on real 2-mic + far WAV recordings.")
    ap.add_argument("--mic2ch", type=Path, required=True)
    ap.add_argument("--far", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--clean-ref", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tdc-mode", choices=("online", "fixed"), default="online")
    ap.add_argument("--bypass-aec", action="store_true", help="Bypass linear AEC (evaluate NN directly on input WAV)")
    args = ap.parse_args()

    rep = evaluate_wav_recording(
        mic2ch_path=args.mic2ch,
        out_dir=args.out_dir,
        far_path=args.far,
        ckpt_path=args.ckpt,
        clean_ref_path=args.clean_ref,
        tdc_mode=args.tdc_mode,
        bypass_aec=args.bypass_aec,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
