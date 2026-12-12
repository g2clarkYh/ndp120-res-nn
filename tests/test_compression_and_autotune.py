"""Unit tests for .shd.zst shard codec, .pack.zip FLAC packing, InMemoryShardDataset, and hardware auto-tuning."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from unittest import mock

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
    SHARD_INDEX_FILENAME,
    SHARDS_TAR_FILENAME,
    ChunkedMmapBatchLoader,
    InMemoryShardDataset,
    MmapShardDataset,
    ShardDataset,
    ShardRingBatchLoader,
    estimate_shard_dataset_sizes,
    list_shard_files,
    load_first_shard_sample,
    pack_shards_to_tar,
    stage_manifest_audio_to_local,
    sync_shards_to_local_ssd,
)
from res_nn.quant import Q15_UNIT
from res_nn.shard_codec import (
    encode_mag_q13,
    is_valid_shard_file,
    load_compressed_shard,
    read_shard_header,
    save_compressed_shard,
)
from res_nn.train import _augment_batch_gpu, run_training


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
            self.assertIn(res["storage_mode"], ("ram_preload", "vram_preload"))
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

    def test_freeze_scales_preserves_w_q_and_train_eval_vf_gru(self) -> None:
        torch.manual_seed(11)
        model = ResNNDualPathGru(ModelConfig())
        # Verify _VF.gru forward+backward in train mode and forward in eval mode
        erb = torch.randn(2, 12, 32, 4)
        lf = torch.randn(2, 12, 48, 3)
        model.train(True)
        model.set_qat(False)
        out_tr, _ = model(erb, lf)
        out_tr.g_final.sum().backward()
        self.assertIsNotNone(model.fb_gru.hh.weight.grad)
        self.assertGreater(float(model.fb_gru.hh.weight.grad.abs().sum().item()), 0.0)

        model.eval()
        with torch.no_grad():
            out_ev, _ = model(erb, lf)
        self.assertTrue(torch.all(torch.isfinite(out_ev.g_final)))

        # Verify freeze_scales=True NEVER overwrites custom w_q buffers (including on export)
        custom_wq = 5
        model.fb_gru.hh.w_q.fill_(custom_wq)
        model.set_qat(True, freeze_scales=True)
        self.assertEqual(int(model.fb_gru.hh.w_q.item()), custom_wq)
        exported = extract_exported_weights(model)
        self.assertEqual(exported.fb_gru_hh.w_q, custom_wq)

    def test_shard_index_cold_warm_invalidation_and_nvme_sync(self) -> None:
        rng = np.random.default_rng(303)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "drive_train"
            nvme_dir = root / "nvme_train"
            src_dir.mkdir()

            def _write_shd(path: Path, n_clips: int, n_frames: int = 16) -> None:
                erb = rng.integers(-512, 512, size=(n_clips, n_frames, 32, 4), dtype=np.int16)
                lf = rng.integers(-512, 512, size=(n_clips, n_frames, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(n_clips, n_frames, 257)).astype(np.float32)
                vad = (rng.random(size=(n_clips, n_frames)) > 0.5).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                save_compressed_shard(path, erb, lf, e_mag, s_mag, vad, scen, level=1)

            # 18 shards (> COLD_EXACT_SCAN_LIMIT=16) with smaller tail shard: 17*4 + 3 = 71 clips
            for idx in range(17):
                _write_shd(src_dir / f"shard_{idx:05d}.shd.zst", n_clips=4)
            _write_shd(src_dir / "shard_00017.shd.zst", n_clips=3)

            # Cold estimate samples first & last shard only
            cold = estimate_shard_dataset_sizes(src_dir)
            self.assertEqual(cold["exact"], 0)
            self.assertEqual(cold["num_clips"], 71)

            # Sync to local NVMe builds shard_index.json on both local and source
            sync_shards_to_local_ssd(src_dir, nvme_dir)
            self.assertTrue((nvme_dir / SHARD_INDEX_FILENAME).is_file())
            self.assertTrue((src_dir / SHARD_INDEX_FILENAME).is_file())

            # Warm estimate MUST perform ZERO read_shard_header calls
            with mock.patch("res_nn.preprocess.read_shard_header", side_effect=AssertionError("Should not open shards")):
                warm = estimate_shard_dataset_sizes(src_dir)
                ds_ram = InMemoryShardDataset(nvme_dir, decode_threads=2)
                ds_disk = ShardDataset(nvme_dir)
            self.assertEqual(warm["exact"], 1)
            self.assertEqual(warm["num_clips"], 71)
            self.assertEqual(len(ds_ram), 71)
            self.assertEqual(len(ds_disk), 71)
            for check_idx in (0, 67, 68, 70):
                self.assertTrue(torch.equal(ds_ram[check_idx]["erb_q8"], ds_disk[check_idx]["erb_q8"]))

            # Adding a new shard invalidates index and refreshes cleanly
            _write_shd(nvme_dir / "shard_00018.shd.zst", n_clips=2)
            ds_updated = ShardDataset(nvme_dir)
            self.assertEqual(len(ds_updated), 73)

    def test_full_resume_restores_optimizer_ema_and_frozen_qat(self) -> None:
        rng = np.random.default_rng(404)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "train"
            va_dir = root / "val"
            out_dir = root / "out"
            tr_dir.mkdir()
            va_dir.mkdir()

            def _write_shd(path: Path, n_clips: int) -> None:
                erb = rng.integers(-512, 512, size=(n_clips, 16, 32, 4), dtype=np.int16)
                lf = rng.integers(-512, 512, size=(n_clips, 16, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(n_clips, 16, 257)).astype(np.float32)
                vad = (rng.random(size=(n_clips, 16)) > 0.5).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                save_compressed_shard(path, erb, lf, e_mag, s_mag, vad, scen, level=1)

            _write_shd(tr_dir / "shard_00000.shd.zst", n_clips=8)
            _write_shd(va_dir / "shard_00000.shd.zst", n_clips=4)

            tcfg1 = TrainConfig(fp32_epochs=1, qat_epochs=2, batch_size=4, num_workers=0, ema_decay=0.99)
            res1 = run_training(tr_dir, va_dir, out_dir, train_cfg=tcfg1, resume=False)
            self.assertEqual(len(res1["history"]), 3)

            last_ckpt = torch.load(out_dir / "checkpoints" / "last_ckpt.pt", map_location="cpu", weights_only=False)
            self.assertIsNotNone(last_ckpt.get("ema_state_dict"))
            self.assertGreater(int(last_ckpt.get("ema_num_updates", 0)), 0)
            self.assertIsNotNone(last_ckpt.get("optimizer_state_dict"))
            best_ckpt = torch.load(out_dir / "checkpoints" / "best_int8_qat.pt", map_location="cpu", weights_only=False)
            self.assertNotIn("optimizer_state_dict", best_ckpt)

            # Resume for 1 additional frozen-scale QAT epoch
            tcfg2 = TrainConfig(fp32_epochs=1, qat_epochs=3, batch_size=4, num_workers=0, ema_decay=0.99)
            res2 = run_training(tr_dir, va_dir, out_dir, train_cfg=tcfg2, resume=True)
            self.assertEqual(len(res2["history"]), 4)
            self.assertEqual(res2["history"][-1]["phase"], "qat")
            self.assertEqual(res2["history"][-1]["epoch"], 3)

            # Deferred workflow: Run 1 = FP32-only (skip C export), Run 2 = QAT-only (--fp32-epochs 0)
            out_deferred = root / "out_deferred"
            res_fp32 = run_training(
                tr_dir, va_dir, out_deferred,
                train_cfg=TrainConfig(fp32_epochs=1, qat_epochs=0, batch_size=4, num_workers=0, export_c=False),
                resume=False,
            )
            self.assertIsNone(res_fp32["header_path"])
            self.assertTrue((out_deferred / "checkpoints" / "best_fp32.pt").is_file())
            self.assertFalse((out_deferred / "checkpoints" / "best_int8_qat.pt").exists())
            self.assertFalse((out_deferred / "exports" / "sk_afe_res_nn_weights.h").exists())

            res_qat = run_training(
                tr_dir, va_dir, out_deferred,
                train_cfg=TrainConfig(fp32_epochs=0, qat_epochs=2, batch_size=4, num_workers=0, export_c=False),
                resume=True,
            )
            self.assertIsNone(res_qat["header_path"])
            self.assertTrue((out_deferred / "checkpoints" / "best_int8_qat.pt").is_file())
            self.assertEqual(len(res_qat["history"]), 3)
            self.assertEqual([h["phase"] for h in res_qat["history"]], ["fp32", "qat", "qat"])
            self.assertEqual([h["epoch"] for h in res_qat["history"]], [1, 1, 2])

    def test_low_ram_selects_nvme_mmap_and_matches_in_memory(self) -> None:
        # Simulate <50 GB Colab T4/L4 instances with varying local NVMe free space
        t4_nvme = HardwareProfile(
            cpu_logical=2, cpu_physical=1, ram_total_bytes=13 * (1024 ** 3),
            ram_avail_bytes=12 * (1024 ** 3), local_disk_free_bytes=100 * (1024 ** 3),
            device_type="cuda", gpu_name="T4", cc_major=7, cc_minor=5,
            vram_total_bytes=15 * (1024 ** 3), amp_dtype="fp16", supports_tf32=False, supports_fused_adamw=True,
        )
        t4_tight = HardwareProfile(
            cpu_logical=2, cpu_physical=1, ram_total_bytes=13 * (1024 ** 3),
            ram_avail_bytes=12 * (1024 ** 3), local_disk_free_bytes=45 * (1024 ** 3),
            device_type="cuda", gpu_name="T4", cc_major=7, cc_minor=5,
            vram_total_bytes=15 * (1024 ** 3), amp_dtype="fp16", supports_tf32=False, supports_fused_adamw=True,
        )
        t4_tiny = HardwareProfile(
            cpu_logical=2, cpu_physical=1, ram_total_bytes=13 * (1024 ** 3),
            ram_avail_bytes=12 * (1024 ** 3), local_disk_free_bytes=20 * (1024 ** 3),
            device_type="cuda", gpu_name="T4", cc_major=7, cc_minor=5,
            vram_total_bytes=15 * (1024 ** 3), amp_dtype="fp16", supports_tf32=False, supports_fused_adamw=True,
        )
        comp_b = 34 * (1024 ** 3)
        ram_b = 55 * (1024 ** 3)
        self.assertEqual(select_storage_mode(comp_b, ram_b, t4_nvme, "auto", Path("/tmp/local")), "nvme_mmap")
        self.assertEqual(select_storage_mode(comp_b, ram_b, t4_tight, "auto", Path("/tmp/local")), "local_ssd")
        self.assertEqual(select_storage_mode(comp_b, ram_b, t4_tiny, "auto", Path("/tmp/local")), "stream")

        rng = np.random.default_rng(505)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "train"
            va_dir = root / "val"
            cache_dir = root / "local_cache"
            out_dir = root / "out"
            tr_dir.mkdir()
            va_dir.mkdir()

            def _write_shd(path: Path, n_clips: int, tag_offset: int) -> None:
                erb = rng.integers(-512, 512, size=(n_clips, 16, 32, 4), dtype=np.int16)
                for i in range(n_clips):
                    erb[i, 0, 0, 0] = np.int16(tag_offset + i)
                lf = rng.integers(-512, 512, size=(n_clips, 16, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(n_clips, 16, 257)).astype(np.float32)
                vad = (rng.random(size=(n_clips, 16)) > 0.5).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                save_compressed_shard(path, erb, lf, e_mag, s_mag, vad, scen, level=1)

            _write_shd(tr_dir / "shard_00000.shd.zst", n_clips=8, tag_offset=0)
            _write_shd(tr_dir / "shard_00001.shd.zst", n_clips=8, tag_offset=8)
            _write_shd(tr_dir / "shard_00002.shd.zst", n_clips=4, tag_offset=16)
            _write_shd(va_dir / "shard_00000.shd.zst", n_clips=4, tag_offset=100)

            ds_ram = InMemoryShardDataset(tr_dir, decode_threads=2)
            ds_mm = MmapShardDataset(tr_dir, cache_dir / "mmap_train", decode_threads=2)
            self.assertEqual(len(ds_ram), len(ds_mm))
            for idx in (0, 7, 8, 15, 16, 19):
                for key in ("erb_q8", "lf_q8", "e_c", "s_c", "vad"):
                    self.assertTrue(torch.equal(ds_ram[idx][key], ds_mm[idx][key]))

            # Second open must reuse existing mmap files with ZERO shard decompressions
            with mock.patch("res_nn.preprocess.load_compressed_shard", side_effect=AssertionError("Should reuse mmap")):
                ds_mm2 = MmapShardDataset(tr_dir, cache_dir / "mmap_train", decode_threads=2)
            self.assertEqual(len(ds_mm2), 20)

            loader = ChunkedMmapBatchLoader(ds_mm2, batch_size=6, shuffle=True, seed=7, chunk_clips=4)
            sizes, seen = [], []
            for batch in loader:
                sizes.append(int(batch["erb_q8"].shape[0]))
                seen.extend(int(v) for v in batch["erb_q8"][:, 0, 0, 0].tolist())
            self.assertEqual(sizes, [6, 6, 6, 2])
            self.assertEqual(sorted(seen), list(range(20)))

            # End-to-end training in nvme_mmap mode
            tcfg = TrainConfig(fp32_epochs=1, qat_epochs=1, batch_size=4, cache_mode="nvme_mmap")
            res = run_training(tr_dir, va_dir, out_dir, train_cfg=tcfg, resume=False, local_cache_dir=cache_dir)
            self.assertEqual(res["storage_mode"], "nvme_mmap")

    def test_shard_ring_batch_loader_decodes_each_shard_once(self) -> None:
        rng = np.random.default_rng(606)
        with tempfile.TemporaryDirectory() as td:
            tr_dir = Path(td) / "train"
            tr_dir.mkdir()
            for s_idx in range(4):
                erb = rng.integers(-512, 512, size=(6, 16, 32, 4), dtype=np.int16)
                for i in range(6):
                    erb[i, 0, 0, 0] = np.int16(s_idx * 6 + i)
                lf = rng.integers(-512, 512, size=(6, 16, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(6, 16, 257)).astype(np.float32)
                vad = (rng.random(size=(6, 16)) > 0.5).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((6,), dtype=np.uint8)
                save_compressed_shard(tr_dir / f"shard_{s_idx:05d}.shd.zst", erb, lf, e_mag, s_mag, vad, scen, level=1)

            loader = ShardRingBatchLoader(tr_dir, batch_size=5, shuffle=True, seed=9, decode_threads=2, window_shards=2)
            with mock.patch("res_nn.preprocess.load_compressed_shard", wraps=load_compressed_shard) as spy_load:
                sizes, seen = [], []
                for batch in loader:
                    sizes.append(int(batch["erb_q8"].shape[0]))
                    seen.extend(int(v) for v in batch["erb_q8"][:, 0, 0, 0].tolist())
            self.assertEqual(spy_load.call_count, 4)
            self.assertEqual(sizes, [5, 5, 5, 5, 4])
            self.assertEqual(sorted(seen), list(range(24)))

    def test_sync_free_gpu_augmentation_static_shapes(self) -> None:
        torch.manual_seed(17)
        erb = torch.randn(8, 20, 32, 4) * 512.0
        lf = torch.randn(8, 20, 48, 3) * 512.0
        e0, l0 = _augment_batch_gpu(erb, lf, 0.0)
        self.assertTrue(torch.equal(e0, erb))
        self.assertTrue(torch.equal(l0, lf))
        e1, l1 = _augment_batch_gpu(erb, lf, 1.0)
        self.assertEqual(e1.shape, erb.shape)
        self.assertEqual(l1.shape, lf.shape)
        self.assertGreaterEqual(float(e1[:, :, :, 0].min().item()), -4096.0)
        self.assertLessEqual(float(e1[:, :, :, 0].max().item()), 4095.0)

    def test_cold_mmap_and_ram_single_pass_no_full_header_scan(self) -> None:
        rng = np.random.default_rng(707)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "cold_train"
            src_dir.mkdir()

            def _write_shd(path: Path, n_clips: int) -> None:
                erb = rng.integers(-512, 512, size=(n_clips, 12, 32, 4), dtype=np.int16)
                lf = rng.integers(-512, 512, size=(n_clips, 12, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(n_clips, 12, 257)).astype(np.float32)
                vad = (rng.random(size=(n_clips, 12)) > 0.5).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                save_compressed_shard(path, erb, lf, e_mag, s_mag, vad, scen, level=1)

            # 20 loose shards (>16) with smaller tail shard -> 19*4 + 3 = 79 clips, NO shard_index.json
            for idx in range(19):
                _write_shd(src_dir / f"shard_{idx:05d}.shd.zst", n_clips=4)
            _write_shd(src_dir / "shard_00019.shd.zst", n_clips=3)
            idx_file = src_dir / SHARD_INDEX_FILENAME
            self.assertFalse(idx_file.exists())

            # 1. MmapShardDataset must read <=2 headers (NEVER 20!) and auto-write shard_index.json
            with mock.patch("res_nn.preprocess.read_shard_header", wraps=read_shard_header) as spy_hdr:
                ds_mm = MmapShardDataset(src_dir, root / "mmap_out", decode_threads=2)
            self.assertLessEqual(spy_hdr.call_count, 2)
            self.assertEqual(len(ds_mm), 79)
            self.assertTrue(idx_file.is_file())

            # 2. Repeat cold check on InMemoryShardDataset
            idx_file.unlink()
            with mock.patch("res_nn.preprocess.read_shard_header", wraps=read_shard_header) as spy_hdr:
                ds_ram = InMemoryShardDataset(src_dir, decode_threads=2)
            self.assertLessEqual(spy_hdr.call_count, 2)
            self.assertEqual(len(ds_ram), 79)
            self.assertTrue(idx_file.is_file())
            self.assertTrue(torch.equal(ds_mm[78]["erb_q8"], ds_ram[78]["erb_q8"]))

            # 3. Repeat cold check on ShardRingBatchLoader
            idx_file.unlink()
            with mock.patch("res_nn.preprocess.read_shard_header", wraps=read_shard_header) as spy_hdr:
                ring = ShardRingBatchLoader(src_dir, batch_size=8, shuffle=False, decode_threads=2)
                total_yielded = sum(int(b["erb_q8"].shape[0]) for b in ring)
            self.assertLessEqual(spy_hdr.call_count, 2)
            self.assertEqual(total_yielded, 79)
            self.assertTrue(idx_file.is_file())

    def test_shards_tar_consolidation_and_single_stream_loading(self) -> None:
        rng = np.random.default_rng(808)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "train"
            tr_dir.mkdir()
            counts = (6, 6, 6, 3)
            tag = 0
            for s_idx, nc in enumerate(counts):
                erb = rng.integers(-512, 512, size=(nc, 16, 32, 4), dtype=np.int16)
                for i in range(nc):
                    erb[i, 0, 0, 0] = np.int16(tag + i)
                tag += nc
                lf = rng.integers(-512, 512, size=(nc, 16, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(nc, 16, 257)).astype(np.float32)
                vad = (rng.random(size=(nc, 16)) > 0.5).astype(np.uint8)
                s_mag = (e_mag * (0.8 * vad[:, :, None] + 0.05)).astype(np.float32)
                scen = np.zeros((nc,), dtype=np.uint8)
                save_compressed_shard(tr_dir / f"shard_{s_idx:05d}.shd.zst", erb, lf, e_mag, s_mag, vad, scen, level=1)

            ds_ref = InMemoryShardDataset(tr_dir, decode_threads=2)
            stats = pack_shards_to_tar(tr_dir, delete_loose=True)
            self.assertEqual(stats["packed"], 4)
            self.assertEqual(stats["deleted_loose"], 4)
            self.assertTrue((tr_dir / SHARDS_TAR_FILENAME).is_file())
            self.assertEqual(list_shard_files(tr_dir), [])

            sz_info = estimate_shard_dataset_sizes(tr_dir)
            self.assertEqual(sz_info["num_clips"], 21)
            self.assertEqual(sz_info["exact"], 1)
            first_d = load_first_shard_sample(tr_dir)
            self.assertEqual(int(first_d["erb_q8"].shape[0]), 6)

            ds_tar_ram = InMemoryShardDataset(tr_dir, decode_threads=2)
            ds_tar_mm = MmapShardDataset(tr_dir, root / "mmap_tar", decode_threads=2)
            self.assertEqual(len(ds_tar_ram), 21)
            self.assertEqual(len(ds_tar_mm), 21)
            for idx in (0, 5, 6, 17, 18, 20):
                for k in ("erb_q8", "lf_q8", "e_c", "s_c", "vad"):
                    self.assertTrue(torch.equal(ds_ref[idx][k], ds_tar_ram[idx][k]))
                    self.assertTrue(torch.equal(ds_ref[idx][k], ds_tar_mm[idx][k]))

            ring = ShardRingBatchLoader(tr_dir, batch_size=5, shuffle=True, seed=3, decode_threads=2, window_shards=2)
            seen = []
            for batch in ring:
                seen.extend(int(v) for v in batch["erb_q8"][:, 0, 0, 0].tolist())
            self.assertEqual(sorted(seen), list(range(21)))

    def test_build_manifests_filters_rirs_and_splits_thchs30_speakers(self) -> None:
        import zipfile
        from res_nn.datasets_download import build_manifests

        with tempfile.TemporaryDirectory() as td:
            raw_root = Path(td)
            packs = raw_root / "packs"
            packs.mkdir()

            # Simulate existing slr28_rirs_noises.pack.zip containing both simulated RIRs and pointsource noises
            with zipfile.ZipFile(packs / "slr28_rirs_noises.pack.zip", "w") as zf:
                zf.writestr("RIRS_NOISES/simulated_rirs/smallroom/Room001/rir_001.flac", b"fake")
                zf.writestr("RIRS_NOISES/real_rirs_isotropic_noises/rir_real_001.flac", b"fake")
                zf.writestr("RIRS_NOISES/pointsource_noises/noise-free-sound-0001.flac", b"fake")
                zf.writestr("RIRS_NOISES/pointsource_noises/noise-free-sound-0002.flac", b"fake")

            # Simulate thchs30.pack.zip containing data/ + duplicate train/ entries across multiple speakers
            with zipfile.ZipFile(packs / "thchs30.pack.zip", "w") as zf:
                for spk in ("A11", "A12", "B2", "B4", "C31", "D8", "D11", "D21", "A2", "A4"):
                    for utt in range(2):
                        zf.writestr(f"data_thchs30/data/{spk}_{utt}.flac", b"fake")
                zf.writestr("data_thchs30/train/A11_0.flac", b"fake")

            tr_p, va_p = build_manifests(raw_root, val_ratio=0.2, seed=42)
            tr = json.loads(tr_p.read_text(encoding="utf-8"))
            va = json.loads(va_p.read_text(encoding="utf-8"))

            all_noise = sorted(set(tr["noise"] + va["noise"]))
            self.assertEqual(len(all_noise), 2)
            self.assertTrue(all("pointsource_noises/" in p for p in all_noise))
            self.assertFalse(any("simulated_rirs" in p for p in all_noise))
            self.assertFalse(any("real_rirs" in p for p in all_noise))

            self.assertGreater(len(tr["speech_zh"]), 0)
            self.assertGreater(len(va["speech_zh"]), 0)
            self.assertEqual(len(tr["speech_zh"]) + len(va["speech_zh"]), 20)
            self.assertFalse(any("/train/" in p for p in tr["speech_zh"] + va["speech_zh"]))
            tr_spks = {Path(p.split("::", 1)[1]).stem.split("_")[0] for p in tr["speech_zh"]}
            va_spks = {Path(p.split("::", 1)[1]).stem.split("_")[0] for p in va["speech_zh"]}
            self.assertTrue(tr_spks.isdisjoint(va_spks))

    def test_shard_truncation_index_replace_and_middle_overflow(self) -> None:
        rng = np.random.default_rng(909)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_dir = root / "train"
            tr_dir.mkdir()

            def _write_shd(path: Path, n_clips: int) -> None:
                erb = rng.integers(-512, 512, size=(n_clips, 12, 32, 4), dtype=np.int16)
                lf = rng.integers(-512, 512, size=(n_clips, 12, 48, 3), dtype=np.int16)
                e_mag = rng.uniform(0.01, 0.3, size=(n_clips, 12, 257)).astype(np.float32)
                vad = np.ones((n_clips, 12), dtype=np.uint8)
                s_mag = (e_mag * 0.8).astype(np.float32)
                scen = np.zeros((n_clips,), dtype=np.uint8)
                save_compressed_shard(path, erb, lf, e_mag, s_mag, vad, scen, level=1)

            # 1. Truncated shard file must fail is_valid_shard_file
            trunc = root / "trunc.shd.zst"
            _write_shd(trunc, n_clips=2)
            raw_bytes = trunc.read_bytes()
            trunc.write_bytes(raw_bytes[:-16])
            self.assertFalse(is_valid_shard_file(trunc))

            # 2. Unindexed middle shard larger than first shard must load cleanly without broadcast crash
            _write_shd(tr_dir / "shard_00000.shd.zst", n_clips=2)
            _write_shd(tr_dir / "shard_00001.shd.zst", n_clips=6)
            _write_shd(tr_dir / "shard_00002.shd.zst", n_clips=3)
            ds = InMemoryShardDataset(tr_dir, decode_threads=2)
            self.assertEqual(len(ds), 11)

            # 3. Same-dir sync short-circuits cleanly
            self.assertEqual(sync_shards_to_local_ssd(tr_dir, tr_dir), tr_dir)

            # 4. Re-packing fewer shards into shards.tar replaces stale shard_index.json entries
            (tr_dir / "shard_00002.shd.zst").unlink()
            pack_shards_to_tar(tr_dir, delete_loose=True)
            info = estimate_shard_dataset_sizes(tr_dir)
            self.assertEqual(info["num_shards"], 2)
            self.assertEqual(info["num_clips"], 8)


if __name__ == "__main__":
    unittest.main()
