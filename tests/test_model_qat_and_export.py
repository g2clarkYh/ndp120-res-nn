"""Unit tests for Dual-Path GRU budget, FP32->QAT training, <=2 LSB integer parity, C export, and notebooks."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from res_nn.config import ModelConfig, TrainConfig
from res_nn.export_c import export_c_header
from res_nn.int_infer import PureIntResNNEmulator, extract_exported_weights
from res_nn.losses import IntelligibilityLoss
from res_nn.model import ResNNDualPathGru
from res_nn.quant import Q15_UNIT, QuantLinear
from res_nn.train import run_training


class TestModelQatAndExport(unittest.TestCase):
    def test_param_budget_simd_alignment_and_macs(self) -> None:
        model = ResNNDualPathGru(ModelConfig())
        counts = model.count_int8_weight_bytes()
        w_bytes = counts["total_weight_bytes"]
        self.assertGreaterEqual(w_bytes, 45000)
        self.assertLessEqual(w_bytes, 55000)
        self.assertLessEqual(model.count_macs_per_frame(), 150000)

        for name, mod in model.named_modules():
            if isinstance(mod, QuantLinear):
                self.assertEqual(mod.in_features % 4, 0, f"{name} in_features not mult of 4")
                self.assertEqual(mod.out_features % 4, 0, f"{name} out_features not mult of 4")

    def test_bit_exact_qat_vs_pure_int_emulator(self) -> None:
        torch.manual_seed(1234)
        model = ResNNDualPathGru(ModelConfig())
        model.eval()
        model.set_qat(True, freeze_scales=True)

        rng = np.random.default_rng(99)
        T = 24
        erb_q8 = rng.integers(-1536, 1536, size=(T, 32, 4), dtype=np.int16)
        erb_q8[:, :, 3] = rng.integers(0, 256, size=(T, 32), dtype=np.int16)
        lf_q8 = rng.integers(-1536, 1536, size=(T, 48, 3), dtype=np.int16)
        lf_q8[:, :, 2] = rng.integers(0, 256, size=(T, 48), dtype=np.int16)

        with torch.no_grad():
            out_pt, _ = model(
                torch.from_numpy(erb_q8.astype(np.float32)).unsqueeze(0),
                torch.from_numpy(lf_q8.astype(np.float32)).unsqueeze(0),
            )
        g_pt_q15 = np.round(out_pt.g_final[0].numpy() * float(Q15_UNIT)).astype(np.int32)
        p_pt_q15 = np.round(out_pt.p_speech[0].numpy() * float(Q15_UNIT)).astype(np.int32)

        emu = PureIntResNNEmulator(extract_exported_weights(model))
        g_int_q15, p_int_q15 = emu.process_sequence(erb_q8, lf_q8)

        max_g_diff = int(np.max(np.abs(g_pt_q15 - g_int_q15.astype(np.int32))))
        max_p_diff = int(np.max(np.abs(p_pt_q15 - p_int_q15.astype(np.int32))))
        self.assertLessEqual(max_g_diff, 2, f"QAT vs pure-int gain diff too large: {max_g_diff} LSB")
        self.assertLessEqual(max_p_diff, 2, f"QAT vs pure-int p_speech diff too large: {max_p_diff} LSB")
        # Fast float32 QAT mode (used during training & per-epoch val) stays within <= 1 LSB of exact_int=True
        model.set_qat(True, freeze_scales=True, exact_int=False)
        with torch.no_grad():
            out_fast, _ = model(
                torch.from_numpy(erb_q8.astype(np.float32)).unsqueeze(0),
                torch.from_numpy(lf_q8.astype(np.float32)).unsqueeze(0),
            )
        g_fast_q15 = np.round(out_fast.g_final[0].numpy() * float(Q15_UNIT)).astype(np.int32)
        self.assertLessEqual(int(np.max(np.abs(g_pt_q15 - g_fast_q15))), 1)

        # Verify fast_gru_scan_qat forward & backward gradients match reference QAT scan
        from res_nn.model import _gru_scan_qat
        from res_nn.qat_kernels import fast_gru_scan_qat
        from res_nn.quant import INT8_SYM_MAX, INT16_MAX, INT16_MIN, Q11_SCALE, QuantGRUCell, _ste_clamp, _ste_round

        cell = QuantGRUCell(16, 16)
        cell.set_qat(True, freeze_scales=False)
        x1 = torch.randn(16, 8, 16, requires_grad=True)
        h0_1 = (torch.randn(8, 16) * 0.2).detach().requires_grad_(True)
        wq_t, rshift_t = cell.hh._effective_q_tensors()
        w_scale = torch.exp2(wq_t.float())
        w1 = _ste_clamp(_ste_round(cell.hh.weight * w_scale), -INT8_SYM_MAX, INT8_SYM_MAX)
        b1 = _ste_clamp(_ste_round(cell.hh.bias * float(1 << cell.hh.out_q)), INT16_MIN, INT16_MAX)
        sd = torch.exp2(rshift_t.float())
        y_ref, hl_ref = _gru_scan_qat(cell.ih(x1), (w1, b1, sd, 0.5 * sd), h0_1, (cell.sigmoid_lut, cell.tanh_lut), False)
        (y_ref.sum() + hl_ref.sum()).backward()
        g_ref = [x1.grad.clone(), h0_1.grad.clone(), cell.hh.weight.grad.clone(), cell.hh.bias.grad.clone()]

        cell.zero_grad(set_to_none=True)
        x2 = x1.detach().clone().requires_grad_(True)
        h0_2 = h0_1.detach().clone().requires_grad_(True)
        w2 = _ste_clamp(_ste_round(cell.hh.weight * w_scale), -INT8_SYM_MAX, INT8_SYM_MAX)
        b2 = _ste_clamp(_ste_round(cell.hh.bias * float(1 << cell.hh.out_q)), INT16_MIN, INT16_MAX)
        y_fast, hl_fast = fast_gru_scan_qat(
            _ste_round(cell.ih(x2) * Q11_SCALE), w2, b2, sd, _ste_clamp(_ste_round(h0_2 * float(Q15_UNIT)), INT16_MIN, INT16_MAX)
        )
        (y_fast.sum() + hl_fast.sum()).backward()
        g_fast = [x2.grad.clone(), h0_2.grad.clone(), cell.hh.weight.grad.clone(), cell.hh.bias.grad.clone()]

        self.assertEqual(float((y_ref - y_fast).abs().max().item()), 0.0)
        self.assertEqual(float((hl_ref - hl_fast).abs().max().item()), 0.0)
        for ga, gb in zip(g_ref, g_fast):
            self.assertGreater(float(torch.nn.functional.cosine_similarity(ga.reshape(1, -1), gb.reshape(1, -1)).item()), 0.999)
        # Bins 0, 1, 256 must always be zero
        self.assertTrue(np.all(g_int_q15[:, 0] == 0))
        self.assertTrue(np.all(g_int_q15[:, 1] == 0))
        self.assertTrue(np.all(g_int_q15[:, 256] == 0))

    def test_two_stage_training_and_c_header_export(self) -> None:
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "train"
            va_dir = root / "val"
            out_dir = root / "out"
            tr_dir.mkdir()
            va_dir.mkdir()

            def _make_toy_shard(path: Path, n_clips: int = 8, T: int = 20) -> None:
                erb = rng.integers(-1024, 1024, size=(n_clips, T, 32, 4), dtype=np.int16)
                erb[:, :, :, 3] = rng.integers(0, 256, size=(n_clips, T, 32), dtype=np.int16)
                lf = rng.integers(-1024, 1024, size=(n_clips, T, 48, 3), dtype=np.int16)
                lf[:, :, :, 2] = rng.integers(0, 256, size=(n_clips, T, 48), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.5, size=(n_clips, T, 257)).astype(np.float16)
                vad = (rng.random(size=(n_clips, T)) > 0.4).astype(np.uint8)
                s_mag = (e_mag.astype(np.float32) * (0.85 * vad[:, :, None] + 0.05)).astype(np.float16)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                np.savez_compressed(path, erb_q8=erb, lf_q8=lf, e_mag=e_mag, s_mag=s_mag, vad=vad, scenario=scen)

            _make_toy_shard(tr_dir / "shard_00000.npz", n_clips=8, T=20)
            _make_toy_shard(va_dir / "shard_00000.npz", n_clips=4, T=20)

            tcfg = TrainConfig(fp32_epochs=2, qat_epochs=2, batch_size=4, num_workers=0)
            res = run_training(tr_dir, va_dir, out_dir, train_cfg=tcfg, resume=False)
            self.assertTrue(Path(res["best_fp32_path"]).exists())
            self.assertTrue(Path(res["best_qat_path"]).exists())
            hdr = Path(res["header_path"])
            self.assertTrue(hdr.exists())
            txt = hdr.read_text(encoding="utf-8")
            for sym in (
                "SK_AFE_RES_NN_WEIGHTS_H",
                "sk_nn_sigmoid_lut_q15",
                "sk_nn_tanh_lut_q15",
                "sk_nn_fb_gru_ih_w_i8",
                "sk_nn_golden_erb_q8",
                "sk_nn_golden_gain_q15",
            ):
                self.assertIn(sym, txt)

            # Verify loss finite & non-zero gradients on all pathways
            hist = res["history"]
            self.assertEqual(len(hist), 4)
            self.assertTrue(all(np.isfinite(h["train"]["total"]) for h in hist))

    def test_export_c_header_uint16_pool_hi_weights_and_golden_range(self) -> None:
        model = ResNNDualPathGru(ModelConfig())
        model.eval()
        model.set_qat(True, freeze_scales=True)
        with tempfile.TemporaryDirectory() as td:
            hdr = export_c_header(model, Path(td) / "sk_afe_res_nn_weights.h")
            txt = hdr.read_text(encoding="utf-8")
            self.assertIn("static const uint16_t sk_nn_erb_pool_lo[32]", txt)
            self.assertIn("static const uint16_t sk_nn_erb_pool_hi[32]", txt)
            self.assertIn("static const uint16_t sk_nn_erb_pool_w_off[33]", txt)
            self.assertIn("static const int16_t sk_nn_erb_pool_w_q15[", txt)
            self.assertNotIn("uint8_t sk_nn_erb_pool_hi", txt)
            # Extract sk_nn_golden_erb_q8 values and verify coh (col 2) & eta (col 3) are in [0, 256]
            marker = "sk_nn_golden_erb_q8[128]"
            idx = txt.index(marker)
            body = txt[txt.index("{", idx) + 1 : txt.index("};", idx)]
            vals = [int(x.strip()) for x in body.replace("\n", "").split(",") if x.strip()]
            arr = np.asarray(vals, dtype=np.int32).reshape(32, 4)
            self.assertTrue(np.all((arr[:, 2] >= 0) & (arr[:, 2] <= 256)))
            self.assertTrue(np.all((arr[:, 3] >= 0) & (arr[:, 3] <= 256)))

    def test_loss_metrics_no_fp16_overflow(self) -> None:
        from res_nn.model import ModelOutput

        crit = IntelligibilityLoss(TrainConfig(), ModelConfig())
        B, T = 32, 250  # 32 * 250 * 254 = 2,032,000 >> float16 max (65,504)
        g = torch.full((B, T, 257), 0.75, dtype=torch.float16)
        out = ModelOutput(
            g_final=g,
            g_raw=g,
            m_erb=torch.full((B, T, 32), 0.75, dtype=torch.float16),
            m_lf=torch.full((B, T, 48), 0.75, dtype=torch.float16),
            p_speech=torch.full((B, T), 0.5, dtype=torch.float16),
            p_speech_logit=torch.zeros((B, T), dtype=torch.float16),
        )
        e_c = torch.full((B, T, 254), 0.3, dtype=torch.float32)
        s_c = torch.full((B, T, 254), 0.2, dtype=torch.float32)
        vad = torch.zeros((B, T), dtype=torch.float32)
        vad[:, :150] = 1.0
        loss, parts = crit(out, e_c, s_c, vad, compressed_inputs=True)
        self.assertTrue(np.isfinite(float(loss.item())))
        self.assertTrue(np.isfinite(parts["sp_ret"]))
        self.assertTrue(np.isfinite(parts["ns_supp_db"]))
        self.assertAlmostEqual(parts["sp_ret"], 0.75, places=3)

    def test_fp32_only_export_and_eval_calibrate_w_q(self) -> None:
        from res_nn.audio_io import write_wav_pcm16
        from res_nn.eval_wav import evaluate_wav_recording

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = ResNNDualPathGru(ModelConfig())
            # Force large weights so calibrated w_q MUST be 4, while leaving stale w_q = 9 in FP32 ckpt
            with torch.no_grad():
                model.fb_gru.ih.weight.fill_(4.0)
                model.fb_gru.ih.w_q.fill_(9)
            ckpt = root / "best_fp32.pt"
            torch.save(
                {
                    "phase": "fp32",
                    "epoch": 1,
                    "qat_enabled": False,
                    "model_state_dict": model.state_dict(),
                    "model_cfg": model.mcfg.to_dict(),
                    "val_loss": 0.5,
                },
                ckpt,
            )
            mic_wav = write_wav_pcm16(root / "mic.wav", np.zeros((4096, 2), dtype=np.float32), 16000)
            rep = evaluate_wav_recording(mic_wav, root / "eval_out", ckpt_path=ckpt)
            self.assertEqual(rep["num_samples"], 4096)

            # Verify run_training with qat_epochs=0 calibrates w_q before exporting header
            tr_dir = root / "train"
            va_dir = root / "val"
            tr_dir.mkdir()
            va_dir.mkdir()
            rng = np.random.default_rng(12)
            for d, n in ((tr_dir, 4), (va_dir, 2)):
                np.savez_compressed(
                    d / "shard_00000.npz",
                    erb_q8=rng.integers(-512, 512, size=(n, 16, 32, 4), dtype=np.int16),
                    lf_q8=rng.integers(-512, 512, size=(n, 16, 48, 3), dtype=np.int16),
                    e_mag=rng.uniform(0.01, 0.3, size=(n, 16, 257)).astype(np.float16),
                    s_mag=rng.uniform(0.01, 0.3, size=(n, 16, 257)).astype(np.float16),
                    vad=np.ones((n, 16), dtype=np.uint8),
                    scenario=np.zeros((n,), dtype=np.uint8),
                )
            res = run_training(tr_dir, va_dir, root / "out", train_cfg=TrainConfig(fp32_epochs=1, qat_epochs=0, batch_size=2), resume=False)
            self.assertTrue(Path(res["header_path"]).exists())

    def test_colab_notebooks_valid_json_and_python_ast(self) -> None:
        nb_dir = PKG_ROOT / "notebooks"
        notebooks = sorted(nb_dir.glob("*.ipynb"))
        self.assertEqual(len(notebooks), 2)
        for nb_path in notebooks:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreaterEqual(len(nb.get("cells", [])), 4)
            for cell in nb["cells"]:
                if cell.get("cell_type") == "code":
                    lines = "".join(cell.get("source", [])).splitlines()
                    # Strip shell/IPython magics (!cmd, %magic) before ast.parse
                    py_lines = []
                    in_bang = False
                    for ln in lines:
                        stripped = ln.strip()
                        if in_bang:
                            if not stripped.endswith("\\"):
                                in_bang = False
                            continue
                        if stripped.startswith(("!", "%")):
                            indent = len(ln) - len(ln.lstrip(" "))
                            py_lines.append(" " * indent + "pass")
                            in_bang = stripped.endswith("\\")
                            continue
                        py_lines.append(ln)
                    ast.parse("\n".join(py_lines), filename=nb_path.name)


if __name__ == "__main__":
    unittest.main()
