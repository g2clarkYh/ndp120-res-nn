"""Two-stage (FP32 -> HiFi3 INT8/INT16 QAT) hardware-auto trainer with Drive checkpointing and C header export."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import AudioDSPConfig, ModelConfig, TrainConfig
from .export_c import export_c_header
from .hw_profile import (
    HardwareProfile,
    can_preload_to_vram,
    configure_hardware_backends,
    detect_hardware,
    probe_batch_and_vram,
    recommend_dataloader_workers,
    scale_lr_for_batch_size,
    select_storage_mode,
    should_stage_to_local_ssd,
)
from .losses import IntelligibilityLoss
from .model import ResNNDualPathGru
from .preprocess import (
    ChunkedMmapBatchLoader,
    InMemoryShardDataset,
    MmapShardDataset,
    ShardRingBatchLoader,
    estimate_shard_dataset_sizes,
    sync_shards_to_local_ssd,
)

# On-GPU Q8 augmentation & CUDA Graph constants with rationale
AUG_LEVEL_JITTER_Q8 = 128.0       # +/- 0.5 log2 power (~1.5 dB) simulates CMN transient offset
AUG_ECHO_JITTER_Q8 = 64.0         # +/- 0.25 log2 ratio (~0.75 dB) echo-ratio jitter
AUG_SPATIAL_DROP_PROB = 0.05      # 5% neutral spatial coherence dropout for 1-mic/unknown-array robustness
NEUTRAL_COH_Q8 = 128.0            # 0.5 in Q8 = neutral spatial coherence
FEAT_Q8_LO = -4096.0              # -16.0 in Q8
FEAT_Q8_HI = 4095.0               # +15.996 in Q8
CUDA_GRAPH_WARMUP_STEPS = 3       # warms up cuBLAS handles, caching allocator, and lazy AdamW state buffers
METRIC_KEYS = ("total", "mag", "lf", "mod", "vad", "sp_ret", "ns_supp_db")

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_adamw(
    params: Any,
    lr: float,
    weight_decay: float,
    use_fused: bool,
    is_cuda: bool = False,
) -> torch.optim.Optimizer:
    if use_fused and is_cuda:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    if is_cuda:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, capturable=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    start_epoch: int = 0,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    tot = max(1, int(total_epochs))
    warm = min(max(0, int(warmup_epochs)), max(0, tot - 1))

    def _lr_lambda(ep: int) -> float:
        if warm > 0 and ep < warm:
            return float(ep + 1) / float(warm + 1)
        denom = max(1, tot - warm)
        progress = min(1.0, max(0.0, float(ep - warm) / float(denom)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    if start_epoch > 0:
        for pg in optimizer.param_groups:
            pg.setdefault("initial_lr", pg["lr"])
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda, last_epoch=int(start_epoch) - 1)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _load_ckpt_file(path: Path, map_location: Any) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother speech quality and QAT stability."""

    def __init__(self, model: ResNNDualPathGru, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema_model: ResNNDualPathGru = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: ResNNDualPathGru) -> None:
        self.num_updates += 1
        d = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        for p_ema, p in zip(self.ema_model.parameters(), model.parameters()):
            if p_ema.dtype.is_floating_point:
                p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
            else:
                p_ema.copy_(p.detach())
        for b_ema, b in zip(self.ema_model.buffers(), model.buffers()):
            b_ema.copy_(b.detach())

    def sync_qat_mode(self, qat_enabled: bool, freeze_scales: bool, exact_int: bool = True) -> None:
        self.ema_model.set_qat(qat_enabled, freeze_scales=freeze_scales, exact_int=exact_int)
        self.ema_model.eval()


def _augment_batch_gpu(
    erb_q8: torch.Tensor,
    lf_q8: torch.Tensor,
    aug_prob: float,
) -> tuple:
    """Zero-sync, static-shape on-GPU Q8 feature augmentation (CUDA Graph compatible)."""
    if aug_prob <= 0.0:
        return erb_q8, lf_q8
    bsz = erb_q8.shape[0]
    device = erb_q8.device
    dtype = erb_q8.dtype

    erb = erb_q8.clone()
    lf = lf_q8.clone()

    lvl_mask = (torch.rand(bsz, device=device) < aug_prob).to(dtype)
    lvl_shift = (torch.rand(bsz, device=device, dtype=dtype) * (2.0 * AUG_LEVEL_JITTER_Q8) - AUG_LEVEL_JITTER_Q8) * lvl_mask
    erb[:, :, :, 0] = torch.clamp(erb[:, :, :, 0] + lvl_shift[:, None, None], FEAT_Q8_LO, FEAT_Q8_HI)
    lf[:, :, :, 0] = torch.clamp(lf[:, :, :, 0] + lvl_shift[:, None, None], FEAT_Q8_LO, FEAT_Q8_HI)

    er_mask = (torch.rand(bsz, device=device) < aug_prob).to(dtype)
    er_shift = (torch.rand(bsz, device=device, dtype=dtype) * (2.0 * AUG_ECHO_JITTER_Q8) - AUG_ECHO_JITTER_Q8) * er_mask
    erb[:, :, :, 1] = torch.clamp(erb[:, :, :, 1] + er_shift[:, None, None], FEAT_Q8_LO, FEAT_Q8_HI)
    lf[:, :, :, 1] = torch.clamp(lf[:, :, :, 1] + er_shift[:, None, None], FEAT_Q8_LO, FEAT_Q8_HI)

    # Static torch.where avoids GPU->CPU sync & dynamic indexing during CUDA Graph capture
    sp_drop = torch.rand((bsz, 1, 1), device=device) < AUG_SPATIAL_DROP_PROB
    neutral = erb.new_full((), NEUTRAL_COH_Q8)
    erb[:, :, :, 3] = torch.where(sp_drop, neutral, erb[:, :, :, 3])
    lf[:, :, :, 2] = torch.where(sp_drop, neutral, lf[:, :, :, 2])
    return erb, lf


class FastTensorBatchLoader:
    """Zero-overhead vectorized batch loader for RAM- or VRAM-preloaded contiguous tensors.

    Avoids per-batch ``pin_memory()`` ``cudaHostAlloc`` driver stalls; when tensors are
    VRAM-resident, indexing happens directly in GPU HBM with zero PCIe H2D traffic.
    """

    def __init__(
        self,
        dataset: InMemoryShardDataset,
        batch_size: int,
        shuffle: bool = True,
    ) -> None:
        self.ds = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)

    def __len__(self) -> int:
        return (len(self.ds) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Any:
        n = len(self.ds)
        ds_device = self.ds.erb_q8.device
        order = torch.randperm(n, device=ds_device) if self.shuffle else torch.arange(n, device=ds_device)
        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            yield {
                "erb_q8": self.ds.erb_q8.index_select(0, idx),
                "lf_q8": self.ds.lf_q8.index_select(0, idx),
                "e_c": self.ds.e_c.index_select(0, idx),
                "s_c": self.ds.s_c.index_select(0, idx),
                "vad": self.ds.vad.index_select(0, idx),
            }


def _to_device_f32(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Transfer compact int16/float16/uint8 tensor to ``device`` FIRST, then cast to float32 on-device."""
    if t.device != device:
        t = t.to(device, non_blocking=True)
    return t if t.dtype == torch.float32 else t.to(dtype=torch.float32)


class CudaStreamPrefetcher:
    """Double-buffered async CUDA Stream prefetcher with 2 reusable pinned CPU staging slots."""

    def __init__(self, loader: Any, device: torch.device) -> None:
        self.loader = loader
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self._pin_slots: List[Dict[str, torch.Tensor]] = [{}, {}]
        self._slot_consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self._batch_ready = [torch.cuda.Event(), torch.cuda.Event()]
        self._slot_used = [False, False]

    def __len__(self) -> int:
        return len(self.loader)

    def _enqueue(self, slot: int, raw_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self._slot_used[slot]:
            self._slot_consumed[slot].synchronize()
        pin_map = self._pin_slots[slot]
        staged: Dict[str, torch.Tensor] = {}
        for k, v in raw_batch.items():
            if v.device.type != "cpu":
                staged[k] = v
                continue
            buf = pin_map.get(k)
            if buf is None or buf.shape[0] < v.shape[0] or buf.shape[1:] != v.shape[1:] or buf.dtype != v.dtype:
                buf = torch.empty(v.shape, dtype=v.dtype, pin_memory=True)
                pin_map[k] = buf
            view = buf[: v.shape[0]]
            view.copy_(v)
            staged[k] = view

        with torch.cuda.stream(self.stream):
            h2d = {k: (t.to(self.device, non_blocking=True) if t.device != self.device else t) for k, t in staged.items()}
            self._slot_consumed[slot].record(self.stream)
            self._slot_used[slot] = True
            gpu_batch = {k: (t if t.dtype == torch.float32 else t.to(dtype=torch.float32)) for k, t in h2d.items()}
            self._batch_ready[slot].record(self.stream)
        return gpu_batch

    def __iter__(self) -> Any:
        it = iter(self.loader)
        try:
            first_raw = next(it)
        except StopIteration:
            return
        cur_slot = 0
        cur_gpu = self._enqueue(cur_slot, first_raw)
        while True:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_event(self._batch_ready[cur_slot])
            for t in cur_gpu.values():
                t.record_stream(cur_stream)
            next_slot = 1 - cur_slot
            try:
                next_raw = next(it)
                next_gpu: Optional[Dict[str, torch.Tensor]] = self._enqueue(next_slot, next_raw)
            except StopIteration:
                next_gpu = None
            yield cur_gpu
            if next_gpu is None:
                break
            cur_slot = next_slot
            cur_gpu = next_gpu


class QatCudaGraphStep:
    """Captures full-size static-shape Phase 2 QAT forward+backward into a single CUDAGraph replay."""

    def __init__(
        self,
        model: ResNNDualPathGru,
        criterion: IntelligibilityLoss,
        optimizer: torch.optim.Optimizer,
        grad_clip: float,
        target_bs: int,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.grad_clip = float(grad_clip)
        self.target_bs = int(target_bs)
        self._key: Optional[tuple] = None
        self._eager_count: int = 0
        self._disabled: bool = False
        self._graph: Optional[Any] = None
        self._capture_stream: Optional[Any] = None
        self._static_in: Optional[tuple] = None
        self._static_parts: Optional[Dict[str, object]] = None

    def _reset(self, key: tuple) -> None:
        self._key = key
        self._eager_count = 0
        self._graph = None
        self._static_in = None
        self._static_parts = None

    def _forward_backward_static(self, aug_prob: float) -> Dict[str, object]:
        assert self._static_in is not None
        s_erb, s_lf, s_ec, s_sc, s_vad = self._static_in
        if aug_prob > 0.0:
            s_erb, s_lf = _augment_batch_gpu(s_erb, s_lf, aug_prob)
        self.optimizer.zero_grad(set_to_none=False)
        out, _ = self.model(s_erb, s_lf)
        loss, parts = self.criterion(out, s_ec, s_sc, s_vad, compressed_inputs=True, return_tensors=True)
        loss.backward()
        return parts

    def _finish_opt_step(self, ema: Optional[ModelEMA]) -> None:
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if ema is not None:
            ema.update(self.model)

    def _eager_step(self, tensors: tuple, aug_prob: float) -> Dict[str, object]:
        erb_q8, lf_q8, e_c, s_c, vad = tensors
        if aug_prob > 0.0:
            erb_q8, lf_q8 = _augment_batch_gpu(erb_q8, lf_q8, aug_prob)
        self.optimizer.zero_grad(set_to_none=False)
        out, _ = self.model(erb_q8, lf_q8)
        loss, parts = self.criterion(out, e_c, s_c, vad, compressed_inputs=True, return_tensors=True)
        loss.backward()
        return parts

    def run_step(self, tensors: tuple, aug_prob: float, ema: Optional[ModelEMA]) -> Dict[str, object]:
        from . import model as _model_mod

        bsz, seq_len = int(tensors[0].shape[0]), int(tensors[0].shape[1])
        if self._disabled or bsz != self.target_bs:
            parts = self._eager_step(tensors, aug_prob)
            self._finish_opt_step(ema)
            return parts

        _model_mod._DISABLE_SINGLE_STEP_COMPILE = True
        dev = tensors[0].device
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=dev)

        key = (bsz, seq_len, bool(self.model.fb_gru.hh.scale_frozen), round(float(aug_prob), 4))
        if key != self._key:
            self._reset(key)

        if self._static_in is None:
            self._static_in = tuple(t.clone() for t in tensors)
        else:
            for dst, src in zip(self._static_in, tensors):
                dst.copy_(src)

        cur_stream = torch.cuda.current_stream(dev)
        if self._graph is None and self._eager_count < CUDA_GRAPH_WARMUP_STEPS:
            self._eager_count += 1
            self._capture_stream.wait_stream(cur_stream)
            with torch.cuda.stream(self._capture_stream):
                parts = self._forward_backward_static(aug_prob)
            cur_stream.wait_stream(self._capture_stream)
            self._finish_opt_step(ema)
            return parts

        if self._graph is None:
            try:
                self._capture_stream.wait_stream(cur_stream)
                torch.cuda.synchronize(dev)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self._capture_stream):
                    parts = self._forward_backward_static(aug_prob)
                cur_stream.wait_stream(self._capture_stream)
                self._graph = graph
                self._static_parts = parts
                print(
                    f"[cuda-graph] captured 250-step QAT forward+backward graph (bs={bsz}, T={seq_len}, frozen={key[2]})",
                    flush=True,
                )
            except Exception as exc:
                self._disabled = True
                _model_mod._DISABLE_SINGLE_STEP_COMPILE = False
                print(f"[cuda-graph] disabled (fallback to eager): {exc}", flush=True)
                parts = self._eager_step(tensors, aug_prob)
                self._finish_opt_step(ema)
                return parts

        assert self._static_parts is not None
        self._graph.replay()
        self._finish_opt_step(ema)
        return self._static_parts


def _run_epoch(
    model: ResNNDualPathGru,
    loader: Any,
    criterion: IntelligibilityLoss,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 2.0,
    amp_dtype_str: str = "none",
    scaler: Optional[Any] = None,
    ema: Optional[ModelEMA] = None,
    aug_prob: float = 0.0,
    desc: str = "",
    qat_graph: Optional[QatCudaGraphStep] = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals_t: Dict[str, torch.Tensor] = {
        k: torch.zeros((), device=device, dtype=torch.float32) for k in METRIC_KEYS
    }
    steps = 0

    use_amp = device.type == "cuda" and amp_dtype_str in ("bf16", "fp16")
    torch_amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16

    it = tqdm(loader, desc=desc, leave=False) if (tqdm is not None and len(loader) > 2) else loader
    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    data_s = 0.0
    step_s = 0.0
    t_wait = time.perf_counter()
    with grad_ctx:
        for batch in it:
            t_step = time.perf_counter()
            data_s += t_step - t_wait
            erb_q8 = _to_device_f32(batch["erb_q8"], device)
            lf_q8 = _to_device_f32(batch["lf_q8"], device)
            e_c = _to_device_f32(batch["e_c"], device)
            s_c = _to_device_f32(batch["s_c"], device)
            vad = _to_device_f32(batch["vad"], device)

            if is_train and qat_graph is not None and not use_amp:
                parts = qat_graph.run_step((erb_q8, lf_q8, e_c, s_c, vad), aug_prob, ema)
            else:
                if is_train and aug_prob > 0.0:
                    erb_q8, lf_q8 = _augment_batch_gpu(erb_q8, lf_q8, aug_prob)

                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch_amp_dtype)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    out, _ = model(erb_q8, lf_q8)
                    loss, parts = criterion(out, e_c, s_c, vad, compressed_inputs=True, return_tensors=True)

                if is_train and optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        optimizer.step()
                    if ema is not None:
                        ema.update(model)

            # Accumulate on device with ZERO .item() GPU-CPU sync stalls per batch
            for k in METRIC_KEYS:
                totals_t[k] += parts[k]  # type: ignore[operator]
            steps += 1
            t_wait = time.perf_counter()
            step_s += t_wait - t_step

    denom = float(max(1, steps))
    res = {k: float(totals_t[k].item()) / denom for k in METRIC_KEYS}
    res["data_s"] = round(data_s, 2)
    res["step_s"] = round(step_s, 2)
    return res


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _save_best_ckpt(
    path: Path,
    eval_model: ResNNDualPathGru,
    phase: str,
    epoch: int,
    val_loss: float,
) -> None:
    """Save lean inference/export checkpoint without redundant optimizer state."""
    _atomic_torch_save(
        {
            "phase": phase,
            "epoch": epoch,
            "qat_enabled": eval_model.qat_enabled,
            "model_state_dict": eval_model.state_dict(),
            "model_cfg": eval_model.mcfg.to_dict(),
            "val_loss": float(val_loss),
        },
        path,
    )


def _save_resume_ckpt(
    path: Path,
    model: ResNNDualPathGru,
    optimizer: torch.optim.Optimizer,
    ema: Optional[ModelEMA],
    meta: Dict[str, Any],
) -> None:
    """Save complete resumable training state (model + optimizer + EMA + history)."""
    payload: Dict[str, Any] = {
        "qat_enabled": model.qat_enabled,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "ema_state_dict": ema.ema_model.state_dict() if ema is not None else None,
        "ema_num_updates": int(ema.num_updates) if ema is not None else 0,
        "model_cfg": model.mcfg.to_dict(),
    }
    payload.update(meta)
    _atomic_torch_save(payload, path)


def _restore_phase_state(
    resume_state: Optional[Dict[str, Any]],
    active_phase: str,
    optimizer: torch.optim.Optimizer,
    ema: Optional[ModelEMA],
) -> None:
    """Restore optimizer and EMA states when resuming mid-phase."""
    if resume_state is None or str(resume_state.get("phase", "")) != active_phase:
        return
    opt_sd = resume_state.get("optimizer_state_dict")
    if opt_sd is not None:
        try:
            optimizer.load_state_dict(opt_sd)
        except Exception as exc:
            print(f"[resume warn] skipped optimizer_state_dict: {exc}", flush=True)
    ema_sd = resume_state.get("ema_state_dict")
    if ema is not None and ema_sd is not None:
        ema.ema_model.load_state_dict(ema_sd)
        ema.num_updates = int(resume_state.get("ema_num_updates", 0))


def _resolve_effective_dirs(
    dirs: tuple[Path, Path],
    limits: tuple[Optional[int], Optional[int]],
    local_cache_root: Optional[Path],
    stage_nvme: bool,
) -> tuple[Path, Path]:
    train_dir, val_dir = dirs
    max_tr, max_va = limits
    if not stage_nvme or local_cache_root is None:
        return train_dir, val_dir
    print(f"[stage] mirroring compressed shards to local NVMe ({local_cache_root})...", flush=True)
    eff_tr = sync_shards_to_local_ssd(train_dir, local_cache_root / "train", max_shards=max_tr)
    eff_va = sync_shards_to_local_ssd(val_dir, local_cache_root / "val", max_shards=max_va)
    return eff_tr, eff_va


def _wrap_prefetch(loader: Any, device: torch.device, is_vram: bool) -> Any:
    if device.type == "cuda" and not is_vram:
        return CudaStreamPrefetcher(loader, device)
    return loader


def _build_in_memory_loaders(
    dirs: tuple[Path, Path],
    limits: tuple[Optional[int], Optional[int]],
    batch_size: int,
    device: torch.device,
    vram_ctx: tuple[int, int, str, int],
) -> tuple:
    eff_train_dir, eff_val_dir = dirs
    max_tr, max_va = limits
    total_ram_bytes, peak_vram_bytes, requested_mode, cpu_logical = vram_ctx
    decode_threads = min(8, max(1, cpu_logical))
    train_ds = InMemoryShardDataset(eff_train_dir, max_shards=max_tr, decode_threads=decode_threads)
    val_ds = InMemoryShardDataset(eff_val_dir, max_shards=max_va, decode_threads=decode_threads)
    active_mode = "ram_preload"
    if device.type == "cuda" and can_preload_to_vram(total_ram_bytes, peak_vram_bytes, requested_mode):
        print("[stage] moving compact int16/fp16 dataset tensors to GPU VRAM (zero PCIe H2D)...", flush=True)
        train_ds.to_device(device)
        val_ds.to_device(device)
        active_mode = "vram_preload"
    is_vram = active_mode == "vram_preload"
    val_bs = min(batch_size, 128)
    tr_loader = _wrap_prefetch(FastTensorBatchLoader(train_ds, batch_size=batch_size, shuffle=True), device, is_vram)
    va_loader = _wrap_prefetch(FastTensorBatchLoader(val_ds, batch_size=val_bs, shuffle=False), device, is_vram)
    return len(train_ds), len(val_ds), tr_loader, va_loader, active_mode


def _build_mmap_loaders(
    dirs: tuple[Path, Path],
    limits: tuple[Optional[int], Optional[int]],
    mmap_root: Path,
    loader_cfg: tuple[int, int, int],
    device: torch.device,
) -> tuple:
    train_dir, val_dir = dirs
    max_tr, max_va = limits
    batch_size, seed, cpu_logical = loader_cfg
    decode_threads = min(8, max(1, cpu_logical))
    print(f"[stage] building/opening flat NVMe mmap cache ({mmap_root})...", flush=True)
    train_ds = MmapShardDataset(train_dir, mmap_root / "mmap_train", max_shards=max_tr, decode_threads=decode_threads)
    val_ds = MmapShardDataset(val_dir, mmap_root / "mmap_val", max_shards=max_va, decode_threads=decode_threads)
    val_bs = min(batch_size, 128)
    tr_loader = _wrap_prefetch(
        ChunkedMmapBatchLoader(train_ds, batch_size=batch_size, shuffle=True, seed=seed), device, False
    )
    va_loader = _wrap_prefetch(
        ChunkedMmapBatchLoader(val_ds, batch_size=val_bs, shuffle=False, seed=seed), device, False
    )
    return len(train_ds), len(val_ds), tr_loader, va_loader, "nvme_mmap"


def _build_ring_loaders(
    dirs: tuple[Path, Path],
    limits: tuple[Optional[int], Optional[int]],
    loader_cfg: tuple[int, int, int],
    device: torch.device,
    storage_mode: str,
) -> tuple:
    eff_train_dir, eff_val_dir = dirs
    max_tr, max_va = limits
    batch_size, num_workers, seed = loader_cfg
    decode_threads = max(1, num_workers)
    val_bs = min(batch_size, 128)
    tr_raw = ShardRingBatchLoader(
        eff_train_dir, batch_size=batch_size, shuffle=True, seed=seed, decode_threads=decode_threads, max_shards=max_tr
    )
    va_raw = ShardRingBatchLoader(
        eff_val_dir, batch_size=val_bs, shuffle=False, seed=seed, decode_threads=decode_threads, max_shards=max_va
    )
    tr_loader = _wrap_prefetch(tr_raw, device, False)
    va_loader = _wrap_prefetch(va_raw, device, False)
    return tr_raw.total_clips, va_raw.total_clips, tr_loader, va_loader, storage_mode


def run_training(
    train_dir: Path | str,
    val_dir: Path | str,
    out_dir: Path | str,
    train_cfg: Optional[TrainConfig] = None,
    model_cfg: Optional[ModelConfig] = None,
    dsp_cfg: Optional[AudioDSPConfig] = None,
    resume: bool = True,
    max_train_shards: Optional[int] = None,
    max_val_shards: Optional[int] = None,
    local_cache_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run hardware-auto Phase 1 (FP32) -> Phase 2 (HiFi3 INT8/INT16 QAT) training and export C weights."""
    tcfg = TrainConfig() if train_cfg is None else train_cfg
    mcfg = ModelConfig() if model_cfg is None else model_cfg
    dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    _seed_all(tcfg.seed)

    local_cache_root: Optional[Path] = (
        Path(local_cache_dir)
        if local_cache_dir is not None
        else (Path("/content/local_shards") if Path("/content").is_dir() else None)
    )
    hw = detect_hardware(local_scratch_path=local_cache_root)
    configure_hardware_backends(hw)
    device = torch.device(hw.device_type)
    print(f"[hw-auto] {hw.summary()}", flush=True)

    out_root = Path(out_dir)
    ckpt_dir = out_root / "checkpoints"
    export_dir = out_root / "exports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    train_stats = estimate_shard_dataset_sizes(train_dir, max_shards=max_train_shards)
    val_stats = estimate_shard_dataset_sizes(val_dir, max_shards=max_val_shards)
    if train_stats["num_clips"] <= 0:
        raise FileNotFoundError(
            f"No valid training shards found in {train_dir} (check --train-dir; avoid pointing at an empty cache folder)"
        )
    if val_stats["num_clips"] <= 0:
        raise FileNotFoundError(
            f"No valid validation shards found in {val_dir} (check --val-dir; avoid pointing at an empty cache folder)"
        )
    total_comp_bytes = train_stats["compressed_bytes"] + val_stats["compressed_bytes"]
    total_ram_bytes = train_stats["ram_bytes"] + val_stats["ram_bytes"]

    base_storage_mode = select_storage_mode(
        compressed_bytes=total_comp_bytes,
        estimated_ram_bytes=total_ram_bytes,
        hw=hw,
        requested_mode=tcfg.cache_mode,
        local_cache_dir=local_cache_root,
    )
    idx_tag = "exact" if train_stats.get("exact", 1) else "sampled"
    print(
        f"[data]    train~{train_stats['num_clips']} val~{val_stats['num_clips']} clips ({idx_tag}) | "
        f"disk={total_comp_bytes/1e6:.1f} MB ram_est={total_ram_bytes/1e6:.1f} MB | plan={base_storage_mode}",
        flush=True,
    )

    model = ResNNDualPathGru(model_cfg=mcfg, dsp_cfg=dcfg).to(device)
    criterion = IntelligibilityLoss(train_cfg=tcfg, model_cfg=mcfg).to(device)

    # Fail-fast operator + VRAM probe BEFORE loading shards (skips QAT probe when qat_epochs == 0)
    probe_qat = tcfg.qat_epochs > 0
    if tcfg.batch_size <= 0:
        batch_size, peak_vram_bytes = probe_batch_and_vram(
            model=model,
            criterion=criterion,
            seq_len=int(train_stats["seq_len"]),
            num_train_clips=int(train_stats["num_clips"]),
            hw=hw,
            probe_qat=probe_qat,
        )
    else:
        batch_size = max(1, int(tcfg.batch_size))
        _, peak_vram_bytes = probe_batch_and_vram(
            model=model,
            criterion=criterion,
            seq_len=int(train_stats["seq_len"]),
            num_train_clips=max(batch_size * 4, int(train_stats["num_clips"])),
            hw=hw,
            min_bs=batch_size,
            max_bs=batch_size,
            probe_qat=probe_qat,
        )

    eff_fp32_lr = scale_lr_for_batch_size(tcfg.fp32_lr, batch_size)
    eff_qat_lr = scale_lr_for_batch_size(tcfg.qat_lr, batch_size)
    warmup_epochs = 2 if batch_size > 64 else 0
    print(
        f"[probe]   ok | batch_size={batch_size} peak_vram={peak_vram_bytes/1e6:.1f} MB | "
        f"fp32_lr={eff_fp32_lr:.5f} (amp={hw.amp_dtype}) qat_lr={eff_qat_lr:.5f} (amp=fp32_exact) warmup={warmup_epochs}",
        flush=True,
    )

    num_workers = recommend_dataloader_workers(hw, base_storage_mode, requested_workers=tcfg.num_workers)
    if base_storage_mode == "nvme_mmap" and local_cache_root is not None:
        # Stream-decode directly from source shards into flat NVMe mmap (no duplicate local .shd.zst)
        n_train_clips, n_val_clips, train_loader, val_loader, storage_mode = _build_mmap_loaders(
            (Path(train_dir), Path(val_dir)),
            (max_train_shards, max_val_shards),
            local_cache_root,
            (batch_size, tcfg.seed, hw.cpu_logical),
            device,
        )
    else:
        stage_nvme = local_cache_root is not None and (
            base_storage_mode == "local_ssd"
            or should_stage_to_local_ssd(Path(train_dir), local_cache_root, total_comp_bytes, hw)
        )
        eff_dirs = _resolve_effective_dirs(
            (Path(train_dir), Path(val_dir)),
            (max_train_shards, max_val_shards),
            local_cache_root,
            stage_nvme,
        )
        if base_storage_mode in ("ram_preload", "vram_preload"):
            n_train_clips, n_val_clips, train_loader, val_loader, storage_mode = _build_in_memory_loaders(
                eff_dirs,
                (max_train_shards, max_val_shards),
                batch_size,
                device,
                (total_ram_bytes, peak_vram_bytes, tcfg.cache_mode, hw.cpu_logical),
            )
        else:
            n_train_clips, n_val_clips, train_loader, val_loader, storage_mode = _build_ring_loaders(
                eff_dirs,
                (max_train_shards, max_val_shards),
                (batch_size, num_workers, tcfg.seed),
                device,
                base_storage_mode,
            )
    eff_workers = 0 if storage_mode in ("ram_preload", "vram_preload", "nvme_mmap") else num_workers

    counts = model.count_int8_weight_bytes()
    print(
        f"[ready]   storage={storage_mode} workers={eff_workers} | "
        f"INT8 weights={counts['total_weight_bytes']} B (rodata={counts['total_rodata_bytes']} B) "
        f"MACs/frame={model.count_macs_per_frame()} train_clips={n_train_clips} val_clips={n_val_clips}",
        flush=True,
    )

    best_fp32_val = float("inf")
    best_qat_val = float("inf")
    history: List[Dict[str, Any]] = []
    start_phase = "fp32"
    start_epoch = 0
    resume_state: Optional[Dict[str, Any]] = None

    last_ckpt = ckpt_dir / "last_ckpt.pt"
    best_fp32_path = ckpt_dir / "best_fp32.pt"
    best_qat_path = ckpt_dir / "best_int8_qat.pt"

    if resume and last_ckpt.exists():
        resume_state = _load_ckpt_file(last_ckpt, map_location=device)
        model.load_state_dict(resume_state["model_state_dict"])
        best_fp32_val = float(resume_state.get("best_fp32_val", float("inf")))
        best_qat_val = float(resume_state.get("best_qat_val", float("inf")))
        history = list(resume_state.get("history", []))
        start_phase = str(resume_state.get("phase", "fp32"))
        start_epoch = int(resume_state.get("epoch", 0))
        print(
            f"[resume]  phase={start_phase} epoch={start_epoch} "
            f"best_fp32={best_fp32_val:.4f} best_qat={best_qat_val:.4f}",
            flush=True,
        )

    # Phase 1: FP32 convergence (cuDNN fused GRU + AMP on CUDA + ModelEMA)
    if start_phase == "fp32" and tcfg.fp32_epochs > 0:
        model.set_qat(False)
        ema_fp32 = ModelEMA(model, decay=tcfg.ema_decay) if tcfg.ema_decay > 0.0 else None
        opt = _make_adamw(
            model.parameters(),
            lr=eff_fp32_lr,
            weight_decay=tcfg.weight_decay,
            use_fused=hw.supports_fused_adamw,
            is_cuda=(device.type == "cuda"),
        )
        if start_epoch > 0 and start_epoch < tcfg.fp32_epochs:
            _restore_phase_state(resume_state, "fp32", opt, ema_fp32)
        sched = _make_scheduler(opt, total_epochs=tcfg.fp32_epochs, warmup_epochs=warmup_epochs, start_epoch=start_epoch)
        use_fp16_scaler = device.type == "cuda" and hw.amp_dtype == "fp16"
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if hasattr(torch, "amp") else None

        for ep in range(start_epoch, tcfg.fp32_epochs):
            t0 = time.time()
            tr = _run_epoch(
                model, train_loader, criterion, device, opt, tcfg.grad_clip_norm,
                amp_dtype_str=hw.amp_dtype, scaler=scaler, ema=ema_fp32, aug_prob=tcfg.aug_prob,
                desc=f"FP32 {ep+1}/{tcfg.fp32_epochs}",
            )
            eval_model = ema_fp32.ema_model if ema_fp32 is not None else model
            if ema_fp32 is not None:
                ema_fp32.sync_qat_mode(False, False)
            va = _run_epoch(
                eval_model, val_loader, criterion, device, None, tcfg.grad_clip_norm,
                amp_dtype_str=hw.amp_dtype, scaler=None, desc=f"Val {ep+1}",
            )
            sched.step()
            rec = {"phase": "fp32", "epoch": ep + 1, "train": tr, "val": va, "sec": round(time.time() - t0, 2)}
            history.append(rec)
            print(
                f"[FP32 ep {ep+1:02d}/{tcfg.fp32_epochs}] train={tr['total']:.4f} val={va['total']:.4f} "
                f"sp_ret={va['sp_ret']:.3f} ns_supp={va['ns_supp_db']:.1f}dB "
                f"({rec['sec']}s | data={tr['data_s']:.1f}s step={tr['step_s']:.1f}s)",
                flush=True,
            )
            if va["total"] < best_fp32_val:
                best_fp32_val = va["total"]
                _save_best_ckpt(best_fp32_path, eval_model, "fp32", ep + 1, best_fp32_val)
            _save_resume_ckpt(
                last_ckpt,
                model,
                opt,
                ema_fp32,
                {
                    "phase": "fp32",
                    "epoch": ep + 1,
                    "scales_frozen": False,
                    "best_fp32_val": best_fp32_val,
                    "best_qat_val": best_qat_val,
                    "history": history,
                },
            )
        start_phase = "qat"
        start_epoch = 0
        resume_state = None

    # If FP32 is skipped (e.g. deferred QAT run with --fp32-epochs 0 after verifying best_fp32.pt),
    # transition cleanly from a finished FP32 resume checkpoint into QAT epoch 0.
    if start_phase == "fp32" and tcfg.fp32_epochs <= 0:
        start_phase = "qat"
        start_epoch = 0
        resume_state = None

    # Phase 2: HiFi3 INT8/INT16 QAT fine-tuning (STRICT float32 — no bf16/fp16 AMP so Q15 STE is bit-exact)
    if tcfg.qat_epochs > 0:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        freeze_at = max(1, int(round(tcfg.qat_epochs * 0.70)))
        resuming_qat = resume_state is not None and str(resume_state.get("phase", "")) == "qat" and start_epoch > 0
        if start_epoch == 0 and best_fp32_path.exists():
            fp32_state = _load_ckpt_file(best_fp32_path, map_location=device)
            model.load_state_dict(fp32_state["model_state_dict"])
            print(f"[QAT init] loaded best FP32 checkpoint (val={best_fp32_val:.4f})", flush=True)

        init_frozen = resuming_qat and (start_epoch >= freeze_at or bool(resume_state.get("scales_frozen", False)))
        model.set_qat(True, freeze_scales=init_frozen, exact_int=False)
        ema_qat = ModelEMA(model, decay=tcfg.ema_decay) if tcfg.ema_decay > 0.0 else None
        opt_q = _make_adamw(
            model.parameters(),
            lr=eff_qat_lr,
            weight_decay=tcfg.weight_decay,
            use_fused=hw.supports_fused_adamw,
            is_cuda=(device.type == "cuda"),
        )
        if resuming_qat and start_epoch < tcfg.qat_epochs:
            _restore_phase_state(resume_state, "qat", opt_q, ema_qat)
        sched_q = _make_scheduler(
            opt_q,
            total_epochs=tcfg.qat_epochs,
            warmup_epochs=min(1, warmup_epochs),
            start_epoch=start_epoch,
        )
        qat_graph = (
            QatCudaGraphStep(model, criterion, opt_q, tcfg.grad_clip_norm, batch_size)
            if (device.type == "cuda" and tcfg.use_cuda_graph)
            else None
        )

        from . import model as _model_mod

        prev_disable_compile = _model_mod._DISABLE_SINGLE_STEP_COMPILE
        try:
            for ep in range(start_epoch, tcfg.qat_epochs):
                is_frozen = ep >= freeze_at
                if is_frozen:
                    model.set_qat(True, freeze_scales=True, exact_int=False)
                t0 = time.time()
                tr = _run_epoch(
                    model, train_loader, criterion, device, opt_q, tcfg.grad_clip_norm,
                    amp_dtype_str="none", scaler=None, ema=ema_qat,
                    aug_prob=(0.0 if is_frozen else tcfg.aug_prob),
                    desc=f"QAT {ep+1}/{tcfg.qat_epochs}",
                    qat_graph=qat_graph,
                )
                eval_model = ema_qat.ema_model if ema_qat is not None else model
                if ema_qat is not None:
                    ema_qat.sync_qat_mode(True, freeze_scales=is_frozen, exact_int=False)
                else:
                    eval_model.set_qat(True, freeze_scales=is_frozen, exact_int=False)
                va = _run_epoch(
                    eval_model, val_loader, criterion, device, None, tcfg.grad_clip_norm,
                    amp_dtype_str="none", scaler=None, desc=f"QAT Val {ep+1}",
                )
                sched_q.step()
                rec = {"phase": "qat", "epoch": ep + 1, "train": tr, "val": va, "sec": round(time.time() - t0, 2)}
                history.append(rec)
                print(
                    f"[QAT  ep {ep+1:02d}/{tcfg.qat_epochs}] train={tr['total']:.4f} val={va['total']:.4f} "
                    f"sp_ret={va['sp_ret']:.3f} ns_supp={va['ns_supp_db']:.1f}dB "
                    f"({rec['sec']}s | data={tr['data_s']:.1f}s step={tr['step_s']:.1f}s)",
                    flush=True,
                )
                if va["total"] < best_qat_val:
                    best_qat_val = va["total"]
                    _save_best_ckpt(best_qat_path, eval_model, "qat", ep + 1, best_qat_val)
                _save_resume_ckpt(
                    last_ckpt,
                    model,
                    opt_q,
                    ema_qat,
                    {
                        "phase": "qat",
                        "epoch": ep + 1,
                        "scales_frozen": is_frozen,
                        "best_fp32_val": best_fp32_val,
                        "best_qat_val": best_qat_val,
                        "history": history,
                    },
                )
        finally:
            _model_mod._DISABLE_SINGLE_STEP_COMPILE = prev_disable_compile

    header_path: Optional[Path] = None
    if tcfg.export_c:
        # Export C header from best QAT checkpoint (preserving frozen w_q), or calibrate scales from FP32 if QAT skipped
        if best_qat_path.exists():
            qat_state = _load_ckpt_file(best_qat_path, map_location="cpu")
            model.cpu()
            model.load_state_dict(qat_state["model_state_dict"])
            model.set_qat(True, freeze_scales=bool(qat_state.get("qat_enabled", True)))
        else:
            model.cpu()
            if best_fp32_path.exists():
                fp32_state = _load_ckpt_file(best_fp32_path, map_location="cpu")
                model.load_state_dict(fp32_state["model_state_dict"])
            model.set_qat(True, freeze_scales=False)
            model.set_qat(True, freeze_scales=True)

        header_path = export_c_header(model, export_dir / "sk_afe_res_nn_weights.h")
        print(f"[done] exported C weights -> {header_path}", flush=True)
    else:
        print("[done] skipped C header export (--skip-c-export)", flush=True)

    hist_path = out_root / "training_history.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "hw_summary": hw.summary(),
        "storage_mode": storage_mode,
        "batch_size": batch_size,
        "num_workers": eff_workers,
        "fp32_lr": eff_fp32_lr,
        "qat_lr": eff_qat_lr,
        "amp_dtype": hw.amp_dtype,
        "best_fp32_val": best_fp32_val,
        "best_qat_val": best_qat_val,
        "best_fp32_path": str(best_fp32_path),
        "best_qat_path": str(best_qat_path),
        "header_path": str(header_path) if header_path is not None else None,
        "history": history,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardware-auto Dual-Path RES-NN trainer (FP32 -> HiFi3 INT8 QAT).")
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fp32-epochs", type=int, default=35)
    ap.add_argument("--qat-epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-probe max safe VRAM/CPU batch size")
    ap.add_argument("--fp32-lr", type=float, default=1.5e-3)
    ap.add_argument("--qat-lr", type=float, default=3.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=-1, help="-1 = auto DataLoader workers")
    ap.add_argument(
        "--cache-mode",
        type=str,
        default="auto",
        choices=("auto", "vram_preload", "ram_preload", "nvme_mmap", "local_ssd", "stream"),
    )
    ap.add_argument("--local-cache-dir", type=Path, default=None, help="Optional local SSD shard cache directory")
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable Phase 2 QAT CUDAGraph capture")
    ap.add_argument("--skip-c-export", action="store_true", help="Skip exporting sk_afe_res_nn_weights.h")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    tcfg = TrainConfig(
        fp32_epochs=args.fp32_epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        fp32_lr=args.fp32_lr,
        qat_lr=args.qat_lr,
        ema_decay=args.ema_decay,
        num_workers=args.workers,
        cache_mode=args.cache_mode,
        use_cuda_graph=not args.no_cuda_graph,
        export_c=not args.skip_c_export,
    )
    run_training(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        out_dir=args.out_dir,
        train_cfg=tcfg,
        resume=not args.no_resume,
        local_cache_dir=args.local_cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
