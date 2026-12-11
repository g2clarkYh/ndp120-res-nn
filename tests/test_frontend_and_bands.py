"""Unit tests for 32-ERB band layout, integer log2, and 2-mic DSP front-end parity."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from res_nn.band_layout import Q15_ONE, build_erb_layout
from res_nn.config import AudioDSPConfig
from res_nn.dsp_frontend import (
    DspFrontEnd,
    UniversalResNNFeatureExtractor,
    log2_u32_q8,
    synthesize_from_spectra,
)
from res_nn.int_infer import PureIntResNNEmulator, extract_exported_weights
from res_nn.model import ResNNDualPathGru


class TestFrontendAndBands(unittest.TestCase):
    def test_erb_layout_unity_and_zero_dc_nyquist(self) -> None:
        layout = build_erb_layout(16000, 512, num_bands=32, num_lf_bins=48)
        self.assertEqual(layout.center_bins.shape, (32,))
        self.assertTrue(np.all(np.diff(layout.center_bins) > 0))
        # Every pooling row sums to exact 32767 (Q15_ONE) and stays non-negative in int16
        self.assertTrue(np.all(layout.pool_w_q15 >= 0))
        self.assertTrue(np.all(np.sum(layout.pool_w_q15.astype(np.int64), axis=1) == Q15_ONE))
        # Constant gain == 1.0 (32767) reconstructs to 32767 on bins 2..255 and 0 on 0, 1, 256
        ones = np.full((32,), Q15_ONE, dtype=np.int16)
        g_out = layout.interpolate_gain_q15(ones)
        self.assertEqual(int(g_out[0]), 0)
        self.assertEqual(int(g_out[1]), 0)
        self.assertEqual(int(g_out[256]), 0)
        self.assertTrue(np.all(np.abs(g_out[2:256].astype(np.int32) - Q15_ONE) <= 1))

    def test_log2_u32_q8_monotonic_and_accurate(self) -> None:
        vals = np.array([0, 1, 2, 16, 1 << 18, 1 << 20, 1 << 28], dtype=np.uint32)
        out = log2_u32_q8(vals, q_frac_bits=18)
        self.assertEqual(int(out[0]), -18 * 256)
        self.assertEqual(int(out[1]), -18 * 256)
        self.assertEqual(int(out[4]), 0)          # 1.0 in Q18 -> log2 == 0
        self.assertEqual(int(out[5]), 2 * 256)    # 4.0 in Q18 -> log2 == +2
        self.assertTrue(np.all(np.diff(out[1:]) > 0))

    def test_frontend_parity_against_bf_afe_ds(self) -> None:
        rng = np.random.default_rng(42)
        fs = 16000
        n = fs * 2
        far = rng.normal(0.0, 0.15, size=n).astype(np.float64)
        # Delayed echo (64 samples) + 90-deg near speech-like sine burst
        t = np.arange(n, dtype=np.float64) / fs
        near = 0.08 * np.sin(2.0 * math.pi * 650.0 * t) * (t > 0.8)
        echo0 = np.zeros(n, dtype=np.float64)
        echo1 = np.zeros(n, dtype=np.float64)
        echo0[64:] = 0.45 * far[:-64]
        echo1[66:] = 0.40 * far[:-66]
        mic_2ch = np.stack([near + echo0, near + echo1], axis=1)

        fe = DspFrontEnd(AudioDSPConfig(), tdc_mode="online", num_mics=2)
        out = fe.process_clip(far, mic_2ch, compensate_latency=True)
        self.assertEqual(out.erb_q8.shape[1:], (32, 4))
        self.assertEqual(out.lf_q8.shape[1:], (48, 3))
        self.assertTrue(out.tdc_locked)
        self.assertAlmostEqual(out.tdc_delay_samples, 64, delta=3)

        # Unity gain synthesis reproduces linear_pcm
        unity = np.ones((out.e_sp.shape[0], 257), dtype=np.float32)
        rec = synthesize_from_spectra(out.e_sp, unity, n_samples=n)
        corr_rec = float(np.corrcoef(out.linear_pcm[512:-512], rec[512:-512])[0, 1])
        self.assertGreater(corr_rec, 0.9999)

        # Optional parity check against parent BF repo StreamingAudioFrontEnd when running locally inside BF
        bf_root = PKG_ROOT.parent
        if (bf_root / "bf" / "afe.py").exists():
            if str(bf_root) not in sys.path:
                sys.path.insert(0, str(bf_root))
            from bf.afe import AFEConfig, StreamingAudioFrontEnd
            from bf.config import BFConfig

            bf_cfg = BFConfig(sample_rate=16000, fft_size=512, hop_size=256)
            afe_cfg = AFEConfig(
                bf_cfg=bf_cfg,
                bf_method="ds",
                topology="aec_bf_nlp",
                num_partitions=6,
                highpass_hz=80.0,
                enable_nlp=False,
                tdc_mode="online",
                max_ref_delay_samples=768,
            )
            ref_afe = StreamingAudioFrontEnd(afe_cfg, num_mics=2)
            # Compare distortionless linear residual E_sp (bf/afe.py applies posterior g_post when enable_nlp=False)
            hop = 256
            ref_stft = ref_afe.mic_stft
            from res_nn.dsp_frontend import StreamingSTFT as _STFT

            ref_ola = _STFT(16000, 512, 256, num_mics=1)
            ref_blocks = []
            n_chunks = (n + hop - 1) // hop
            for c in range(n_chunks + 1):
                f_blk = far[c * hop : (c + 1) * hop] if c < n_chunks else np.zeros(hop)
                m_blk = mic_2ch[c * hop : (c + 1) * hop] if c < n_chunks else np.zeros((hop, 2))
                ref_afe.process_frame(f_blk, m_blk, flush=(c == n_chunks))
                # Reconstruct exact E_sp from ref_afe's internal D_mic and y_hat_mch
                y_hat_mch = ref_afe.last_shadow_snapshot["y_hat_mch"]
                d_mic_cur = np.fft.rfft(ref_stft._in_buf * ref_stft.window[:, None], axis=0)
                e_sp_ref = 0.5 * ((d_mic_cur[:, 0] - y_hat_mch[:, 0]) + (d_mic_cur[:, 1] - y_hat_mch[:, 1]))
                e_sp_ref[0] = 0.0
                e_sp_ref[1] = 0.0
                e_sp_ref[-1] = 0.0
                ref_blocks.append(ref_ola.synthesize(e_sp_ref))
            y_ref = np.concatenate(ref_blocks)[hop : hop + n]
            corr = float(np.corrcoef(out.linear_pcm[512:-512], y_ref[512:-512])[0, 1])
            self.assertGreater(corr, 0.9999)

    def test_universal_feature_extractor_decoupled_and_scale_invariant(self) -> None:
        rng = np.random.default_rng(314)
        ext_a = UniversalResNNFeatureExtractor()
        ext_b = UniversalResNNFeatureExtractor()
        ext_uncorr = UniversalResNNFeatureExtractor()

        # 1. Exact gain-scale invariance of gamma^2_EX (erb_q8[:, 2]) when X_far is scaled by 100x
        #    and high coherence when E_sp contains correlated echo vs low when uncorrelated
        for _ in range(25):
            x_far = (rng.normal(0.0, 0.2, 257) + 1j * rng.normal(0.0, 0.2, 257)).astype(np.complex128)
            e_corr = 0.3 * x_far + 0.01 * (rng.normal(0.0, 1.0, 257) + 1j * rng.normal(0.0, 1.0, 257))
            e_uncorr = (rng.normal(0.0, 0.2, 257) + 1j * rng.normal(0.0, 0.2, 257)).astype(np.complex128)
            erb_a, lf_a = ext_a.extract_frame(e_corr, Y_hat=None, X_far=x_far, eta_spatial=None)
            erb_b, lf_b = ext_b.extract_frame(e_corr, Y_hat=None, X_far=100.0 * x_far, eta_spatial=None)
            erb_u, _ = ext_uncorr.extract_frame(e_uncorr, Y_hat=None, X_far=x_far, eta_spatial=None)

        np.testing.assert_array_equal(erb_a[:, 2], erb_b[:, 2])
        self.assertGreater(float(np.mean(erb_a[:, 2])), 200.0)
        self.assertLess(float(np.mean(erb_u[:, 2])), 80.0)

        # 2. Black-box / 1-mic / no-AEC mode: Y_hat=None, X_far=None, eta_spatial=None
        ext_bb = UniversalResNNFeatureExtractor()
        e_only = (rng.normal(0.0, 0.1, 257) + 1j * rng.normal(0.0, 0.1, 257)).astype(np.complex128)
        erb_bb, lf_bb = ext_bb.extract_frame(e_only, Y_hat=None, X_far=None, eta_spatial=None)
        self.assertTrue(np.all(erb_bb[:, 2] == 0))
        self.assertTrue(np.all(erb_bb[:, 3] == 128))
        self.assertTrue(np.all(lf_bb[:, 2] == 128))

        # Feeds cleanly into ResNNDualPathGru and PureIntResNNEmulator
        model = ResNNDualPathGru()
        model.eval()
        model.set_qat(True, freeze_scales=True)
        emu = PureIntResNNEmulator(extract_exported_weights(model))
        g_q15, p_q15 = emu.step_frame(erb_bb, lf_bb)
        self.assertEqual(g_q15.shape, (257,))
        self.assertTrue(0 <= p_q15 <= 32767)

    def test_no_parent_bf_imports_in_package(self) -> None:
        pkg_dir = PKG_ROOT / "res_nn"
        for py in pkg_dir.glob("*.py"):
            src = py.read_text(encoding="utf-8")
            self.assertNotIn("from bf", src, f"Forbidden parent import in {py.name}")
            self.assertNotIn("import bf", src, f"Forbidden parent import in {py.name}")


if __name__ == "__main__":
    unittest.main()
