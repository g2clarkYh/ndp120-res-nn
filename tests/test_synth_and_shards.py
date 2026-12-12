"""Unit tests for geometry-decoupled 2-mic/1-mic nonlinear-echo synthesis and compressed .shd.zst shards."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from res_nn.audio_io import write_wav_pcm16
from res_nn.config import AudioDSPConfig, SynthConfig
from res_nn.preprocess import ShardDataset, ShardWindowBatchSampler, benchmark_cpu_throughput, build_shards
from res_nn.synthesizer import (
    SCENARIO_DOUBLE_TALK,
    SCENARIO_FAR_ONLY,
    _compute_target_spec_and_vad,
    synthesize_clip_from_waveforms,
)


class TestSynthAndShards(unittest.TestCase):
    def test_vad_scale_invariant_for_quiet_low_ser_target(self) -> None:
        fs = 16000
        t = np.arange(fs, dtype=np.float64) / fs
        sig = 0.08 * np.sin(2.0 * math.pi * 440.0 * t) * ((t > 0.2) & (t < 0.8))
        dcfg = AudioDSPConfig()
        _, vad_ref = _compute_target_spec_and_vad(sig, dcfg, level_scale=1.0)
        # Simulate global scale=0.05 (e.g., SER=-10 dB & target_lvl=-24 dBFS -> RMS ~ -48 dBFS)
        _, vad_quiet = _compute_target_spec_and_vad(sig * 0.05, dcfg, level_scale=0.05)
        self.assertGreater(int(np.sum(vad_ref)), 20)
        np.testing.assert_array_equal(vad_quiet, vad_ref)

    def test_synthesizer_double_talk_and_far_only(self) -> None:
        rng = np.random.default_rng(123)
        fs = 16000
        t = np.arange(fs * 2, dtype=np.float32) / fs
        near = (0.25 * np.sin(2.0 * math.pi * 440.0 * t) + 0.12 * np.sin(2.0 * math.pi * 880.0 * t)).astype(np.float32)
        far = rng.normal(0.0, 0.2, size=fs * 2).astype(np.float32)
        noise = rng.normal(0.0, 0.1, size=fs * 2).astype(np.float32)

        scfg = SynthConfig(clip_seconds=1.5)
        clip_dt = synthesize_clip_from_waveforms(near, far, noise, rng, synth_cfg=scfg, scenario=SCENARIO_DOUBLE_TALK)
        self.assertEqual(clip_dt.mic_2ch.shape, (int(1.5 * fs), 2))
        self.assertEqual(clip_dt.far.shape, (int(1.5 * fs),))
        self.assertGreater(int(np.sum(clip_dt.vad_label)), 10)
        self.assertGreater(clip_dt.delay_samples, 0)
        self.assertTrue(np.all(np.isfinite(clip_dt.mic_2ch)))

        clip_fo = synthesize_clip_from_waveforms(near, far, noise, rng, synth_cfg=scfg, scenario=SCENARIO_FAR_ONLY)
        self.assertEqual(int(np.sum(clip_fo.vad_label)), 0)
        self.assertEqual(float(np.max(clip_fo.s_early_mag)), 0.0)

        # Verify randomized mic spacing within [35, 120] mm and single_mic target mode
        spacings = set()
        for _ in range(4):
            c_rand = synthesize_clip_from_waveforms(
                near, far, noise, rng, synth_cfg=scfg, scenario=SCENARIO_DOUBLE_TALK, single_mic=True
            )
            self.assertGreaterEqual(c_rand.mic_spacing_mm, scfg.mic_spacing_min_mm)
            self.assertLessEqual(c_rand.mic_spacing_mm, scfg.mic_spacing_max_mm)
            self.assertGreater(int(np.sum(c_rand.vad_label)), 10)
            spacings.add(round(c_rand.mic_spacing_mm, 3))
        self.assertGreater(len(spacings), 1)

    def test_shard_build_resume_and_dataset_loader(self) -> None:
        rng = np.random.default_rng(7)
        fs = 16000
        t = np.arange(fs * 2, dtype=np.float32) / fs
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sp_wav = write_wav_pcm16(root / "sp.wav", 0.3 * np.sin(2.0 * math.pi * 320.0 * t), fs)
            mu_wav = write_wav_pcm16(root / "mu.wav", rng.normal(0.0, 0.2, size=fs * 2), fs)
            ns_wav = write_wav_pcm16(root / "ns.wav", rng.normal(0.0, 0.1, size=fs * 2), fs)
            manifest = {
                "speech_zh": [str(sp_wav)],
                "speech_en": [str(sp_wav)],
                "noise": [str(ns_wav)],
                "music": [str(mu_wav)],
                "farend_extra": [],
            }
            m_path = root / "manifest.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")
            shard_dir = root / "shards"
            scfg = SynthConfig(clip_seconds=1.0)

            s1 = build_shards(m_path, shard_dir, num_shards=2, clips_per_shard=2, workers=1, synth_cfg=scfg)
            self.assertEqual(s1, {"built": 2, "skipped": 0, "total": 2})

            # Second call must skip both existing valid shards
            s2 = build_shards(m_path, shard_dir, num_shards=2, clips_per_shard=2, workers=1, synth_cfg=scfg)
            self.assertEqual(s2, {"built": 0, "skipped": 2, "total": 2})

            ds = ShardDataset(shard_dir)
            self.assertEqual(len(ds), 4)
            sampler = ShardWindowBatchSampler(ds, batch_size=2, window_shards=1, shuffle=True, seed=1)
            batches = list(sampler)
            self.assertEqual(sorted(i for b in batches for i in b), [0, 1, 2, 3])
            rep = benchmark_cpu_throughput(num_clips=2, workers=1)
            self.assertGreater(rep["single_core_clips_per_sec"], 0.0)
            item = ds[0]
            self.assertEqual(tuple(item["erb_q8"].shape), (63, 32, 4))
            self.assertEqual(tuple(item["lf_q8"].shape), (63, 48, 3))
            self.assertEqual(tuple(item["e_c"].shape), (63, 254))
            self.assertEqual(tuple(item["s_c"].shape), (63, 254))
            self.assertEqual(tuple(item["vad"].shape), (63,))


if __name__ == "__main__":
    unittest.main()
