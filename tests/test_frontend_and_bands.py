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

    def test_vectorized_extractor_and_process_clip_match_streaming(self) -> None:
        rng = np.random.default_rng(1234)
        T = 80
        e_seq = (rng.normal(0.0, 0.15, (T, 257)) + 1j * rng.normal(0.0, 0.15, (T, 257))).astype(np.complex128)
        y_seq = (rng.normal(0.0, 0.08, (T, 257)) + 1j * rng.normal(0.0, 0.08, (T, 257))).astype(np.complex128)
        x_seq = (rng.normal(0.0, 0.20, (T, 257)) + 1j * rng.normal(0.0, 0.20, (T, 257))).astype(np.complex128)
        eta_seq = rng.uniform(0.0, 1.0, (T, 256))

        ext_stream = UniversalResNNFeatureExtractor()
        erbs_s, lfs_s = [], []
        for t in range(T):
            e_q8, l_q8 = ext_stream.extract_frame(e_seq[t], Y_hat=y_seq[t], X_far=x_seq[t], eta_spatial=eta_seq[t])
            erbs_s.append(e_q8)
            lfs_s.append(l_q8)
        erb_stream = np.stack(erbs_s, axis=0)
        lf_stream = np.stack(lfs_s, axis=0)

        ext_vec = UniversalResNNFeatureExtractor()
        erb_vec, lf_vec = ext_vec.extract_sequence(e_seq, Y_hat_seq=y_seq, X_far_seq=x_seq, eta_spatial_seq=eta_seq)
        np.testing.assert_array_equal(erb_vec, erb_stream)
        np.testing.assert_array_equal(lf_vec, lf_stream)

        # Verify vectorized DspFrontEnd.process_clip matches frame-by-frame process_frame
        fs = 16000
        n = fs
        far = rng.normal(0.0, 0.15, size=n).astype(np.float64)
        echo0 = np.zeros(n, dtype=np.float64)
        echo1 = np.zeros(n, dtype=np.float64)
        echo0[48:] = 0.4 * far[:-48]
        echo1[50:] = 0.35 * far[:-50]
        t_ax = np.arange(n, dtype=np.float64) / fs
        near = 0.1 * np.sin(2.0 * math.pi * 520.0 * t_ax)
        mic_2ch = np.stack([near + echo0, near + echo1], axis=1)

        fe_vec = DspFrontEnd(AudioDSPConfig(), tdc_mode="online", num_mics=2)
        out_vec = fe_vec.process_clip(far, mic_2ch, compensate_latency=True, synthesize_pcm=True)
        out_nopcm = fe_vec.process_clip(far, mic_2ch, compensate_latency=True, synthesize_pcm=False)
        np.testing.assert_array_equal(out_vec.erb_q8, out_nopcm.erb_q8)
        np.testing.assert_array_equal(out_vec.lf_q8, out_nopcm.lf_q8)
        self.assertEqual(out_nopcm.linear_pcm.size, 0)

        fe_frm = DspFrontEnd(AudioDSPConfig(), tdc_mode="online", num_mics=2)
        hop = 256
        n_chunks = (n + hop - 1) // hop
        f_pad = np.zeros((n_chunks + 1) * hop, dtype=np.float64)
        m_pad = np.zeros(((n_chunks + 1) * hop, 2), dtype=np.float64)
        f_pad[:n] = far
        m_pad[:n] = mic_2ch
        erbs_f, lfs_f, specs_f = [], [], []
        for c in range(n_chunks + 1):
            eq, lq, sp, _ = fe_frm.process_frame(
                f_pad[c * hop : (c + 1) * hop],
                m_pad[c * hop : (c + 1) * hop],
                flush=(c == n_chunks),
            )
            if c < n_chunks:
                erbs_f.append(eq)
                lfs_f.append(lq)
                specs_f.append(sp)
        self.assertLessEqual(int(np.max(np.abs(out_vec.erb_q8.astype(np.int32) - np.stack(erbs_f).astype(np.int32)))), 1)
        self.assertLessEqual(int(np.max(np.abs(out_vec.lf_q8.astype(np.int32) - np.stack(lfs_f).astype(np.int32)))), 1)
        corr_spec = float(
            np.corrcoef(np.abs(out_vec.e_sp).ravel(), np.abs(np.stack(specs_f)).ravel())[0, 1]
        )
        self.assertGreater(corr_spec, 0.99999)

    def test_dc_zeroed_in_lf_features_and_tdc_raw_stft_tracks_while_locked(self) -> None:
        from res_nn.dsp_frontend import CausalReferenceAligner, FEAT_Q8_MIN

        # 1. Even with HPF disabled and strong DC offset, bins 0 & 1 are zeroed before lf_q8 extraction
        cfg_nohpf = AudioDSPConfig(highpass_hz=0.0)
        fe = DspFrontEnd(cfg_nohpf, tdc_mode="fixed", num_mics=1)
        n = 4096
        t = np.arange(n, dtype=np.float64) / 16000.0
        mic = (0.5 + 0.1 * np.sin(2.0 * math.pi * 600.0 * t))[:, None]
        far = np.zeros(n, dtype=np.float64)
        out = fe.process_clip(far, mic, compensate_latency=True, bypass_aec=True)
        # Bins 0 and 1 have 0 power -> log2 floor (-18*256) minus cmn_mu -> strictly negative & <= bin at 600 Hz
        self.assertTrue(np.all(out.lf_q8[2:, 0, 0] < out.lf_q8[2:, 19, 0]))
        self.assertTrue(np.all(out.lf_q8[2:, 1, 0] < out.lf_q8[2:, 19, 0]))
        self.assertTrue(np.all(out.lf_q8[:, 0, 0] >= FEAT_Q8_MIN))

        # 2. CausalReferenceAligner keeps _raw_far_stft synchronized even while TDC is locked
        al = CausalReferenceAligner(tdc_mode="online")
        assert al.tdc is not None
        al.tdc.locked = True
        al.est_delay_samples = 200
        hop = np.linspace(-0.2, 0.2, 256, dtype=np.float64)
        _, x_raw, _, _ = al.ingest_far_and_analyze(hop)
        self.assertGreater(float(np.sum(np.abs(x_raw))), 0.0)
        np.testing.assert_allclose(al._raw_far_stft._in_buf[256:, 0], hop)

    def test_no_parent_bf_imports_in_package(self) -> None:
        pkg_dir = PKG_ROOT / "res_nn"
        for py in pkg_dir.glob("*.py"):
            src = py.read_text(encoding="utf-8")
            self.assertNotIn("from bf", src, f"Forbidden parent import in {py.name}")
            self.assertNotIn("import bf", src, f"Forbidden parent import in {py.name}")


if __name__ == "__main__":
    unittest.main()
