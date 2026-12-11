"""Unit tests for .shd.zst shard codec, .pack.zip FLAC packing, InMemoryShardDataset, and hardware auto-tuning."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from res_nn.audio_io import close_zip_cache, read_audio, write_wav_pcm16
from res_nn.config import ModelConfig, TrainConfig
from res_nn.datasets_download import _collect_from_pack_zip, pack_directory_to_flac_zip
from res_nn.hw_profile import (
    HardwareProfile,
    detect_hardware,
    probe_max_batch_size,
    scale_lr_for_batch_size,
    select_storage_mode,
)
from res_nn.int_infer import PureIntResNNEmulator, extract_exported_weights
from res_nn.losses import IntelligibilityLoss
from res_nn.model import ResNNDualPathGru, _gru_scan_fp32
from res_nn.preprocess import (
    InMemoryShardDataset,
    ShardDataset,
    estimate_shard_dataset_sizes,
    stage_manifest_audio_to_local,
)
from res_nn.quant import Q15_UNIT
from res_nn.shard_codec import (
    encode_mag_q13,
    is_valid_shard_file,
    load_compressed_shard,
    save_compressed_shard,
)
from res_nn.train import run_training


class TestCompressionAndAutotune(unittest.TestCase):
    def test_shd_zst_lossless_roundtrip_and_compression_ratio(self) -> None:
        rng = np.random.default_rng(42)
        n_clips, n_frames = 8, 128

        # Realistic temporally smooth speech-like trajectories (AR(1) random walk)
        erb_f = np.cumsum(rng.normal(0.0, 12.0, size=(n_clips, n_frames, 32, 4)), axis=1)
        erb_q8 = np.clip(np.round(erb_f), -2048, 2048).astype(np.int16)
        erb_q8[:, :, :, 3] = np.clip(np.round(128 + 0.1 * erb_q8[:, :, :, 3]), 0, 256).astype(np.int16)

        lf_f = np.cumsum(rng.normal(0.0, 12.0, size=(n_clips, n_frames, 48, 3)), axis=1)
        lf_q8 = np.clip(np.round(lf_f), -2048, 2048).astype(np.int16)
        lf_q8[:, :, :, 2] = np.clip(np.round(128 + 0.1 * lf_q8[:, :, :, 2]), 0, 256).astype(np.int16)

        # Smooth spectral envelope + sparse speech target
        t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)[None, :, None]
        f = np.linspace(0.1, 1.0, 257, dtype=np.float32)[None, None, :]
        e_mag = (0.05 + 0.20 * np.exp(-3.0 * f) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 3.0 * t))).astype(np.float32)
        e_mag = np.broadcast_to(e_mag, (n_clips, n_frames, 257)).copy()
        e_mag += rng.uniform(0.0, 0.005, size=e_mag.shape).astype(np.float32)

        vad = (np.sin(2.0 * math.pi * 2.0 * t[:, :, 0]) > 0.0).astype(np.uint8)
        vad = np.broadcast_to(vad, (n_clips, n_frames)).copy()
        s_mag = (e_mag * vad[:, :, None] * 0.8).astype(np.float32)
        scen = np.arange(n_clips, dtype=np.uint8) % 5

        e_c_ref = encode_mag_q13(e_mag)
        s_c_ref = encode_mag_q13(s_mag)

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "shard_00000.shd.zst"
            save_compressed_shard(sp, erb_q8, lf_q8, e_mag, s_mag, vad, scen, level=6)
            self.assertTrue(is_valid_shard_file(sp))

            raw_uncompressed_bytes = (
                erb_q8.nbytes + lf_q8.nbytes + e_c_ref.nbytes + s_c_ref.nbytes + vad.nbytes + scen.nbytes
            )
            ratio = sp.stat().st_size / float(raw_uncompressed_bytes)
            self.assertLess(ratio, 0.48, f"Expected <48% compressed ratio, got {ratio:.3f}")

            dec = load_compressed_shard(sp)
            np.testing.assert_array_equal(dec["erb_q8"], erb_q8)
            np.testing.assert_array_equal(dec["lf_q8"], lf_q8)
            np.testing.assert_array_equal(dec["e_c_q13"], e_c_ref)
            np.testing.assert_array_equal(dec["s_c_q13"], s_c_ref)
            np.testing.assert_array_equal(dec["vad"], vad)
            np.testing.assert_array_equal(dec["scenario"], scen)

    def test_flac_pack_zip_and_local_staging(self) -> None:
        fs = 16000
        t = np.arange(fs, dtype=np.float32) / fs
        sig = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "raw_src"
            src_dir.mkdir()
            write_wav_pcm16(src_dir / "utt_01.wav", sig, fs)
            write_wav_pcm16(src_dir / "utt_02.wav", -0.5 * sig, fs)

            pack_zip = root / "packs" / "toy.pack.zip"
            pack_directory_to_flac_zip(src_dir, pack_zip, sample_rate=fs)
            vpaths = _collect_from_pack_zip(pack_zip)
            self.assertEqual(len(vpaths), 2)
            self.assertTrue(all("::" in vp for vp in vpaths))

            y, sr = read_audio(vpaths[0], target_sr=fs, mono=True)
            self.assertEqual(sr, fs)
            self.assertEqual(y.shape, sig.shape)
            self.assertLess(float(np.max(np.abs(y - sig))), 2.0e-4)

            # Test manifest local staging with virtual .pack.zip::member paths
            manifest = {
                "speech_zh": vpaths,
                "speech_en": [],
                "noise": [],
                "music": [],
                "farend_extra": [],
            }
            m_path = root / "manifest_train.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")
            staged_m = stage_manifest_audio_to_local(m_path, root / "local_raw")
            staged_data = json.loads(staged_m.read_text(encoding="utf-8"))
            self.assertEqual(len(staged_data["speech_zh"]), 2)
            self.assertIn("local_raw", staged_data["speech_zh"][0])
            y2, _ = read_audio(staged_data["speech_zh"][0], target_sr=fs, mono=True)
            np.testing.assert_allclose(y2, y, atol=1e-6)
            close_zip_cache()

    def test_in_memory_vs_shard_dataset_and_autotune_training(self) -> None:
        rng = np.random.default_rng(101)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "train"
            va_dir = root / "val"
            out_dir = root / "out"
            tr_dir.mkdir()
            va_dir.mkdir()

            def _write_shd(path: Path, n_clips: int = 8, n_frames: int = 24) -> None:
                erb = rng.integers(-1024, 1024, size=(n_clips, n_frames, 32, 4), dtype=np.int16)
                erb[:, :, :, 3] = rng.integers(0, 256, size=(n_clips, n_frames, 32), dtype=np.int16)
                lf = rng.integers(-1024, 1024, size=(n_clips, n_frames, 48, 3), dtype=np.int16)
                lf[:, :, :, 2] = rng.integers(0, 256, size=(n_clips, n_frames, 48), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.4, size=(n_clips, n_frames, 257)).astype(np.float32)
                vad = (rng.random(size=(n_clips, n_frames)) > 0.4).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                save_compressed_shard(path, erb, lf, e_mag, s_mag, vad, scen, level=3)

            _write_shd(tr_dir / "shard_00000.shd.zst", n_clips=6, n_frames=24)
            _write_shd(tr_dir / "shard_00001.shd.zst", n_clips=6, n_frames=24)
            _write_shd(va_dir / "shard_00000.shd.zst", n_clips=4, n_frames=24)

            ds_disk = ShardDataset(tr_dir)
            ds_ram = InMemoryShardDataset(tr_dir, decode_threads=2)
            self.assertEqual(len(ds_disk), len(ds_ram))
            for idx in (0, 5, 6, 11):
                a = ds_disk[idx]
                b = ds_ram[idx]
                for key in ("erb_q8", "lf_q8", "e_c", "s_c", "vad"):
                    self.assertTrue(torch.equal(a[key], b[key]), f"Mismatch on {key} idx={idx}")
                self.assertEqual(a["scenario"], b["scenario"])

            hw = detect_hardware(root)
            self.assertGreaterEqual(hw.cpu_logical, 1)
            self.assertGreater(hw.ram_total_bytes, 0)
            stats = estimate_shard_dataset_sizes(tr_dir)
            self.assertEqual(stats["num_clips"], 12)
            self.assertEqual(select_storage_mode(stats["compressed_bytes"], stats["ram_bytes"], hw, "auto"), "ram_preload")
            self.assertAlmostEqual(scale_lr_for_batch_size(1.0e-3, 256), 2.0e-3, places=6)

            model = ResNNDualPathGru(ModelConfig())
            crit = IntelligibilityLoss(TrainConfig(), ModelConfig())
            probed_bs = probe_max_batch_size(model, crit, seq_len=24, num_train_clips=12, hw=hw)
            self.assertGreaterEqual(probed_bs, 1)

            # Full auto-tuned training run (batch_size=0, num_workers=-1, cache_mode="auto", EMA + GPU aug)
            tcfg = TrainConfig(
                fp32_epochs=1, qat_epochs=1, batch_size=0, num_workers=-1, cache_mode="auto", ema_decay=0.99, aug_prob=0.5
            )
            res = run_training(tr_dir, va_dir, out_dir, train_cfg=tcfg, resume=False)
            self.assertEqual(res["storage_mode"], "ram_preload")
            self.assertGreaterEqual(res["batch_size"], 1)
            self.assertTrue(Path(res["header_path"]).exists())
            self.assertIn("sp_ret", res["history"][-1]["val"])
            self.assertIn("ns_supp_db", res["history"][-1]["val"])

            # Verify High-RAM A100 75% preload policy fits 150h (~52.7 GB) into 78 GB available RAM
            a100_hw = HardwareProfile(
                cpu_logical=12, cpu_physical=6, ram_total_bytes=83 * (1024 ** 3),
                ram_avail_bytes=78 * (1024 ** 3), local_disk_free_bytes=200 * (1024 ** 3),
                device_type="cuda", gpu_name="A100", cc_major=8, cc_minor=0,
                vram_total_bytes=40 * (1024 ** 3), amp_dtype="bf16", supports_tf32=True, supports_fused_adamw=True,
            )
            self.assertEqual(select_storage_mode(20 * (1024 ** 3), 53 * (1024 ** 3), a100_hw, "auto"), "ram_preload")

    def test_cudnn_vf_gru_matches_fp32_scan_forward_and_backward(self) -> None:
        torch.manual_seed(42)
        model = ResNNDualPathGru(ModelConfig())
        model.train(True)
        model.set_qat(False)
        cell = model.fb_gru
        T, N, I, H = 16, 4, cell.input_size, cell.hidden_size
        x1 = torch.randn(T, N, I, requires_grad=True)
        h0_1 = torch.randn(N, H, requires_grad=True)
        y_vf, h_vf = model._run_gru_sequence(cell, x1, h0_1)
        (y_vf.sum() + h_vf.sum()).backward()
        g_vf = [p.grad.clone() for p in cell.parameters()]

        cell.zero_grad(set_to_none=True)
        x2 = x1.detach().clone().requires_grad_(True)
        h0_2 = h0_1.detach().clone().requires_grad_(True)
        gx = cell.ih(x2)
        y_ref, h_ref = _gru_scan_fp32(gx, cell.hh.weight, cell.hh.bias, h0_2)
        (y_ref.sum() + h_ref.sum()).backward()
        g_ref = [p.grad.clone() for p in cell.parameters()]

        self.assertLess(float((y_vf - y_ref).abs().max().item()), 1.0e-5)
        self.assertLess(float((h_vf - h_ref).abs().max().item()), 1.0e-5)
        for ga, gb in zip(g_vf, g_ref):
            self.assertLess(float((ga - gb).abs().max().item()), 1.0e-4)

    def test_torchscript_vectorized_model_qat_parity_30_frames(self) -> None:
        torch.manual_seed(777)
        model = ResNNDualPathGru(ModelConfig())
        model.eval()
        model.set_qat(True, freeze_scales=True)

        rng = np.random.default_rng(2027)
        T = 30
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
        emu = PureIntResNNEmulator(extract_exported_weights(model))
        g_int_q15, _ = emu.process_sequence(erb_q8, lf_q8)
        max_diff = int(np.max(np.abs(g_pt_q15 - g_int_q15.astype(np.int32))))
        self.assertLessEqual(max_diff, 2, f"TorchScript QAT vs PureInt max diff={max_diff} LSB")


if __name__ == "__main__":
    unittest.main()
