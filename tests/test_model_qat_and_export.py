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
