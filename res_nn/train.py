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
from torch.utils.data import DataLoader

from .config import AudioDSPConfig, ModelConfig, TrainConfig
from .export_c import export_c_header
from .hw_profile import (
    HardwareProfile,
    configure_hardware_backends,
    detect_hardware,
    probe_max_batch_size,
    recommend_dataloader_workers,
    scale_lr_for_batch_size,
    select_storage_mode,
)
from .losses import IntelligibilityLoss
from .model import ResNNDualPathGru
from .preprocess import (
    InMemoryShardDataset,
    ShardDataset,
    ShardWindowBatchSampler,
    estimate_shard_dataset_sizes,
    sync_shards_to_local_ssd,
)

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
) -> torch.optim.Optimizer:
    if use_fused:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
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

    def sync_qat_mode(self, qat_enabled: bool, freeze_scales: bool) -> None:
        self.ema_model.set_qat(qat_enabled, freeze_scales=freeze_scales)
        self.ema_model.eval()


def _augment_batch_gpu(
    erb_q8: torch.Tensor,
    lf_q8: torch.Tensor,
    aug_prob: float,
) -> tuple:
    """Fast zero-disk-cost on-GPU Q8 feature augmentation during training."""
    if aug_prob <= 0.0:
        return erb_q8, lf_q8
    bsz = erb_q8.shape[0]
    device = erb_q8.device
    dtype = erb_q8.dtype

    erb = erb_q8.clone()
    lf = lf_q8.clone()

    # Random global level jitter (+/- 128 Q8 = +/- 3 dB) & echo-ratio jitter (+/- 64 Q8 = +/- 1.5 dB)
    lvl_mask = (torch.rand(bsz, device=device) < aug_prob).to(dtype)
    lvl_shift = (torch.rand(bsz, device=device, dtype=dtype) * 256.0 - 128.0) * lvl_mask
    erb[:, :, :, 0] = torch.clamp(erb[:, :, :, 0] + lvl_shift[:, None, None], -4096.0, 4095.0)
    lf[:, :, :, 0] = torch.clamp(lf[:, :, :, 0] + lvl_shift[:, None, None], -4096.0, 4095.0)

    er_mask = (torch.rand(bsz, device=device) < aug_prob).to(dtype)
    er_shift = (torch.rand(bsz, device=device, dtype=dtype) * 128.0 - 64.0) * er_mask
    erb[:, :, :, 1] = torch.clamp(erb[:, :, :, 1] + er_shift[:, None, None], -4096.0, 4095.0)
    lf[:, :, :, 1] = torch.clamp(lf[:, :, :, 1] + er_shift[:, None, None], -4096.0, 4095.0)

    # Extra 5% spatial coherence neutral dropout (1-mic / unknown-array generalization)
    sp_drop = torch.rand(bsz, device=device) < 0.05
    if torch.any(sp_drop):
        erb[sp_drop, :, :, 3] = 128.0
        lf[sp_drop, :, :, 2] = 128.0

    return erb, lf


class FastTensorBatchLoader:
    """Zero-overhead vectorized batch loader for RAM-preloaded contiguous tensors.

    Replaces Python per-sample ``__getitem__`` + ``torch.stack`` collation with single C++
    ``index_select`` gathers per batch (10-20x faster on High-RAM A100/L4).
    """

    def __init__(
        self,
        dataset: InMemoryShardDataset,
        batch_size: int,
        shuffle: bool = True,
        pin_memory: bool = False,
    ) -> None:
        self.ds = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.pin_memory = bool(pin_memory)

    def __len__(self) -> int:
        return (len(self.ds) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Any:
        n = len(self.ds)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = {
                "erb_q8": self.ds.erb_q8.index_select(0, idx),
                "lf_q8": self.ds.lf_q8.index_select(0, idx),
                "e_c": self.ds.e_c.index_select(0, idx),
                "s_c": self.ds.s_c.index_select(0, idx),
                "vad": self.ds.vad.index_select(0, idx),
            }
            if self.pin_memory:
                batch = {k: v.pin_memory() for k, v in batch.items()}
            yield batch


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
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    metric_keys = ("total", "mag", "lf", "mod", "vad", "sp_ret", "ns_supp_db")
    totals_t: Dict[str, torch.Tensor] = {
        k: torch.zeros((), device=device, dtype=torch.float32) for k in metric_keys
    }
    steps = 0

    use_amp = device.type == "cuda" and amp_dtype_str in ("bf16", "fp16")
    torch_amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16

    it = tqdm(loader, desc=desc, leave=False) if (tqdm is not None and len(loader) > 2) else loader
    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for batch in it:
            erb_q8 = batch["erb_q8"].to(device, dtype=torch.float32, non_blocking=True)
            lf_q8 = batch["lf_q8"].to(device, dtype=torch.float32, non_blocking=True)
            e_c = batch["e_c"].to(device, dtype=torch.float32, non_blocking=True)
            s_c = batch["s_c"].to(device, dtype=torch.float32, non_blocking=True)
            vad = batch["vad"].to(device, dtype=torch.float32, non_blocking=True)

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
            for k in metric_keys:
                totals_t[k] += parts[k]  # type: ignore[operator]
            steps += 1

    denom = float(max(1, steps))
    return {k: float(totals_t[k].item()) / denom for k in metric_keys}


def _save_ckpt(
    path: Path,
    model: ResNNDualPathGru,
    optimizer: torch.optim.Optimizer,
    phase: str,
    epoch: int,
    best_fp32_val: float,
    best_qat_val: float,
    history: List[Dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "phase": phase,
            "epoch": epoch,
            "qat_enabled": model.qat_enabled,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_cfg": model.mcfg.to_dict(),
            "best_fp32_val": best_fp32_val,
            "best_qat_val": best_qat_val,
            "history": history,
        },
        tmp,
    )
    tmp.replace(path)


def _build_loaders(
    train_dir: Path,
    val_dir: Path,
    storage_mode: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    hw: HardwareProfile,
    local_cache_root: Optional[Path],
    max_train_shards: Optional[int],
    max_val_shards: Optional[int],
) -> tuple:
    use_pin = device.type == "cuda"
    loader_extra: Dict[str, Any] = {}
    if num_workers > 0:
        loader_extra["persistent_workers"] = True
        loader_extra["prefetch_factor"] = 4

    if storage_mode == "ram_preload":
        decode_threads = min(8, max(1, hw.cpu_logical))
        train_ds = InMemoryShardDataset(train_dir, max_shards=max_train_shards, decode_threads=decode_threads)
        val_ds = InMemoryShardDataset(val_dir, max_shards=max_val_shards, decode_threads=decode_threads)
        train_loader = FastTensorBatchLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_pin)
        val_loader = FastTensorBatchLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin)
        return train_ds, val_ds, train_loader, val_loader

    eff_train_dir = train_dir
    eff_val_dir = val_dir
    if storage_mode == "local_ssd" and local_cache_root is not None:
        eff_train_dir = sync_shards_to_local_ssd(train_dir, local_cache_root / "train", max_shards=max_train_shards)
        eff_val_dir = sync_shards_to_local_ssd(val_dir, local_cache_root / "val", max_shards=max_val_shards)

    train_ds = ShardDataset(eff_train_dir, max_shards=max_train_shards, max_cached_shards=16)
    val_ds = ShardDataset(eff_val_dir, max_shards=max_val_shards, max_cached_shards=16)
    train_sampler = ShardWindowBatchSampler(train_ds, batch_size=batch_size, window_shards=8, shuffle=True, seed=seed)
    val_sampler = ShardWindowBatchSampler(val_ds, batch_size=batch_size, window_shards=8, shuffle=False, seed=seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=use_pin,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=use_pin,
        **loader_extra,
    )
    return train_ds, val_ds, train_loader, val_loader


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

    out_root = Path(out_dir)
    ckpt_dir = out_root / "checkpoints"
    export_dir = out_root / "exports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    train_stats = estimate_shard_dataset_sizes(train_dir, max_shards=max_train_shards)
    val_stats = estimate_shard_dataset_sizes(val_dir, max_shards=max_val_shards)
    total_comp_bytes = train_stats["compressed_bytes"] + val_stats["compressed_bytes"]
    total_ram_bytes = train_stats["ram_bytes"] + val_stats["ram_bytes"]

    storage_mode = select_storage_mode(
        compressed_bytes=total_comp_bytes,
        estimated_ram_bytes=total_ram_bytes,
        hw=hw,
        requested_mode=tcfg.cache_mode,
        local_cache_dir=local_cache_root,
    )
    num_workers = recommend_dataloader_workers(hw, storage_mode, requested_workers=tcfg.num_workers)

    model = ResNNDualPathGru(model_cfg=mcfg, dsp_cfg=dcfg).to(device)
    criterion = IntelligibilityLoss(train_cfg=tcfg, model_cfg=mcfg).to(device)

    if tcfg.batch_size <= 0:
        batch_size = probe_max_batch_size(
            model=model,
            criterion=criterion,
            seq_len=int(train_stats["seq_len"]),
            num_train_clips=int(train_stats["num_clips"]),
            hw=hw,
        )
    else:
        batch_size = max(1, int(tcfg.batch_size))

    eff_fp32_lr = scale_lr_for_batch_size(tcfg.fp32_lr, batch_size)
    eff_qat_lr = scale_lr_for_batch_size(tcfg.qat_lr, batch_size)
    warmup_epochs = 2 if batch_size > 64 else 0

    train_ds, val_ds, train_loader, val_loader = _build_loaders(
        train_dir=Path(train_dir),
        val_dir=Path(val_dir),
        storage_mode=storage_mode,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=tcfg.seed,
        device=device,
        hw=hw,
        local_cache_root=local_cache_root,
        max_train_shards=max_train_shards,
        max_val_shards=max_val_shards,
    )

    counts = model.count_int8_weight_bytes()
    print(f"[hw-auto] {hw.summary()}")
    print(
        f"[hw-auto] storage={storage_mode} (disk={total_comp_bytes/1e6:.1f} MB, ram_est={total_ram_bytes/1e6:.1f} MB) | "
        f"batch_size={batch_size} workers={num_workers} | "
        f"fp32_lr={eff_fp32_lr:.5f} (amp={hw.amp_dtype}) qat_lr={eff_qat_lr:.5f} (amp=fp32_exact) warmup={warmup_epochs}"
    )
    print(
        f"[model]   INT8 weights={counts['total_weight_bytes']} B "
        f"(rodata={counts['total_rodata_bytes']} B) MACs/frame={model.count_macs_per_frame()} "
        f"train_clips={len(train_ds)} val_clips={len(val_ds)}"
    )

    best_fp32_val = float("inf")
    best_qat_val = float("inf")
    history: List[Dict[str, Any]] = []
    start_phase = "fp32"
    start_epoch = 0

    last_ckpt = ckpt_dir / "last_ckpt.pt"
    best_fp32_path = ckpt_dir / "best_fp32.pt"
    best_qat_path = ckpt_dir / "best_int8_qat.pt"

    if resume and last_ckpt.exists():
        state = _load_ckpt_file(last_ckpt, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        best_fp32_val = float(state.get("best_fp32_val", float("inf")))
        best_qat_val = float(state.get("best_qat_val", float("inf")))
        history = list(state.get("history", []))
        start_phase = str(state.get("phase", "fp32"))
        start_epoch = int(state.get("epoch", 0))
        print(f"[resume]  phase={start_phase} epoch={start_epoch} best_fp32={best_fp32_val:.4f} best_qat={best_qat_val:.4f}")

    # Phase 1: FP32 convergence (cuDNN fused GRU + AMP on CUDA + ModelEMA)
    if start_phase == "fp32" and tcfg.fp32_epochs > 0:
        model.set_qat(False)
        ema_fp32 = ModelEMA(model, decay=tcfg.ema_decay) if tcfg.ema_decay > 0.0 else None
        opt = _make_adamw(model.parameters(), lr=eff_fp32_lr, weight_decay=tcfg.weight_decay, use_fused=hw.supports_fused_adamw)
        sched = _make_scheduler(opt, total_epochs=tcfg.fp32_epochs, warmup_epochs=warmup_epochs)
        use_fp16_scaler = device.type == "cuda" and hw.amp_dtype == "fp16"
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if hasattr(torch, "amp") else None

        for _ in range(start_epoch):
            sched.step()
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
                f"sp_ret={va['sp_ret']:.3f} ns_supp={va['ns_supp_db']:.1f}dB ({rec['sec']}s)"
            )
            if va["total"] < best_fp32_val:
                best_fp32_val = va["total"]
                _save_ckpt(best_fp32_path, eval_model, opt, "fp32", ep + 1, best_fp32_val, best_qat_val, history)
            _save_ckpt(last_ckpt, model, opt, "fp32", ep + 1, best_fp32_val, best_qat_val, history)
        start_phase = "qat"
        start_epoch = 0

    # Phase 2: HiFi3 INT8/INT16 QAT fine-tuning (STRICT float32 — no bf16/fp16 AMP so Q15 STE is bit-exact)
    if tcfg.qat_epochs > 0:
        if start_epoch == 0 and best_fp32_path.exists():
            fp32_state = _load_ckpt_file(best_fp32_path, map_location=device)
            model.load_state_dict(fp32_state["model_state_dict"])
            print(f"[QAT init] loaded best FP32 checkpoint (val={best_fp32_val:.4f})")

        model.set_qat(True, freeze_scales=False)
        ema_qat = ModelEMA(model, decay=tcfg.ema_decay) if tcfg.ema_decay > 0.0 else None
        opt_q = _make_adamw(model.parameters(), lr=eff_qat_lr, weight_decay=tcfg.weight_decay, use_fused=hw.supports_fused_adamw)
        sched_q = _make_scheduler(opt_q, total_epochs=tcfg.qat_epochs, warmup_epochs=min(1, warmup_epochs))
        for _ in range(start_epoch):
            sched_q.step()

        freeze_at = max(1, int(round(tcfg.qat_epochs * 0.70)))
        for ep in range(start_epoch, tcfg.qat_epochs):
            is_frozen = ep >= freeze_at
            if is_frozen:
                model.set_qat(True, freeze_scales=True)
            t0 = time.time()
            tr = _run_epoch(
                model, train_loader, criterion, device, opt_q, tcfg.grad_clip_norm,
                amp_dtype_str="none", scaler=None, ema=ema_qat,
                aug_prob=(0.0 if is_frozen else tcfg.aug_prob),
                desc=f"QAT {ep+1}/{tcfg.qat_epochs}",
            )
            eval_model = ema_qat.ema_model if ema_qat is not None else model
            if ema_qat is not None:
                ema_qat.sync_qat_mode(True, freeze_scales=is_frozen)
            va = _run_epoch(
                eval_model, val_loader, criterion, device, None, tcfg.grad_clip_norm,
                amp_dtype_str="none", scaler=None, desc=f"QAT Val {ep+1}",
            )
            sched_q.step()
            rec = {"phase": "qat", "epoch": ep + 1, "train": tr, "val": va, "sec": round(time.time() - t0, 2)}
            history.append(rec)
            print(
                f"[QAT  ep {ep+1:02d}/{tcfg.qat_epochs}] train={tr['total']:.4f} val={va['total']:.4f} "
                f"sp_ret={va['sp_ret']:.3f} ns_supp={va['ns_supp_db']:.1f}dB ({rec['sec']}s)"
            )
            if va["total"] < best_qat_val:
                best_qat_val = va["total"]
                _save_ckpt(best_qat_path, eval_model, opt_q, "qat", ep + 1, best_fp32_val, best_qat_val, history)
            _save_ckpt(last_ckpt, model, opt_q, "qat", ep + 1, best_fp32_val, best_qat_val, history)

    # Export C header from best QAT checkpoint (or current model)
    if best_qat_path.exists():
        qat_state = _load_ckpt_file(best_qat_path, map_location="cpu")
        model.cpu()
        model.load_state_dict(qat_state["model_state_dict"])
        model.set_qat(True, freeze_scales=True)
    else:
        model.cpu()
        model.set_qat(True, freeze_scales=True)

    header_path = export_c_header(model, export_dir / "sk_afe_res_nn_weights.h")
    hist_path = out_root / "training_history.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[done] exported C weights -> {header_path}")
    return {
        "hw_summary": hw.summary(),
        "storage_mode": storage_mode,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "fp32_lr": eff_fp32_lr,
        "qat_lr": eff_qat_lr,
        "amp_dtype": hw.amp_dtype,
        "best_fp32_val": best_fp32_val,
        "best_qat_val": best_qat_val,
        "best_fp32_path": str(best_fp32_path),
        "best_qat_path": str(best_qat_path),
        "header_path": str(header_path),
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
    ap.add_argument("--cache-mode", type=str, default="auto", choices=("auto", "ram_preload", "local_ssd", "stream"))
    ap.add_argument("--local-cache-dir", type=Path, default=None, help="Optional local SSD shard cache directory")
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
