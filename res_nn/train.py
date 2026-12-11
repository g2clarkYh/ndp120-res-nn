"""Two-stage (FP32 -> HiFi3 INT8/INT16 QAT) trainer with Drive checkpointing and C header export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import AudioDSPConfig, ModelConfig, TrainConfig
from .export_c import export_c_header
from .losses import IntelligibilityLoss
from .model import ResNNDualPathGru
from .preprocess import ShardDataset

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


def _run_epoch(
    model: ResNNDualPathGru,
    loader: DataLoader,
    criterion: IntelligibilityLoss,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 2.0,
    desc: str = "",
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals: Dict[str, float] = {"total": 0.0, "mag": 0.0, "lf": 0.0, "mod": 0.0, "vad": 0.0}
    steps = 0

    it = tqdm(loader, desc=desc, leave=False) if (tqdm is not None and len(loader) > 2) else loader
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in it:
            erb_q8 = batch["erb_q8"].to(device, non_blocking=True)
            lf_q8 = batch["lf_q8"].to(device, non_blocking=True)
            e_mag = batch["e_mag"].to(device, non_blocking=True)
            s_mag = batch["s_mag"].to(device, non_blocking=True)
            vad = batch["vad"].to(device, non_blocking=True)

            out, _ = model(erb_q8, lf_q8)
            loss, parts = criterion(out, e_mag, s_mag, vad)

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            for k, v in parts.items():
                totals[k] += v
            steps += 1

    denom = max(1, steps)
    return {k: v / denom for k, v in totals.items()}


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
) -> Dict[str, Any]:
    """Run Phase 1 (FP32) -> Phase 2 (HiFi3 INT8/INT16 QAT) training and export C weights."""
    tcfg = TrainConfig() if train_cfg is None else train_cfg
    mcfg = ModelConfig() if model_cfg is None else model_cfg
    dcfg = AudioDSPConfig() if dsp_cfg is None else dsp_cfg
    _seed_all(tcfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(out_dir)
    ckpt_dir = out_root / "checkpoints"
    export_dir = out_root / "exports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ShardDataset(train_dir, max_shards=max_train_shards)
    val_ds = ShardDataset(val_dir, max_shards=max_val_shards)
    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg.batch_size,
        shuffle=False,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = ResNNDualPathGru(model_cfg=mcfg, dsp_cfg=dcfg).to(device)
    criterion = IntelligibilityLoss(train_cfg=tcfg, model_cfg=mcfg).to(device)
    counts = model.count_int8_weight_bytes()
    print(
        f"[model] device={device} INT8 weights={counts['total_weight_bytes']} B "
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
        state = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        best_fp32_val = float(state.get("best_fp32_val", float("inf")))
        best_qat_val = float(state.get("best_qat_val", float("inf")))
        history = list(state.get("history", []))
        start_phase = str(state.get("phase", "fp32"))
        start_epoch = int(state.get("epoch", 0))
        print(f"[resume] phase={start_phase} epoch={start_epoch} best_fp32={best_fp32_val:.4f} best_qat={best_qat_val:.4f}")

    # Phase 1: FP32 convergence
    if start_phase == "fp32" and tcfg.fp32_epochs > 0:
        model.set_qat(False)
        opt = torch.optim.AdamW(model.parameters(), lr=tcfg.fp32_lr, weight_decay=tcfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tcfg.fp32_epochs), eta_min=tcfg.fp32_lr * 0.05)
        for _ in range(start_epoch):
            sched.step()
        for ep in range(start_epoch, tcfg.fp32_epochs):
            t0 = time.time()
            tr = _run_epoch(model, train_loader, criterion, device, opt, tcfg.grad_clip_norm, f"FP32 {ep+1}/{tcfg.fp32_epochs}")
            va = _run_epoch(model, val_loader, criterion, device, None, tcfg.grad_clip_norm, f"Val {ep+1}")
            sched.step()
            rec = {"phase": "fp32", "epoch": ep + 1, "train": tr, "val": va, "sec": round(time.time() - t0, 2)}
            history.append(rec)
            print(f"[FP32 ep {ep+1:02d}/{tcfg.fp32_epochs}] train={tr['total']:.4f} val={va['total']:.4f} ({rec['sec']}s)")
            if va["total"] < best_fp32_val:
                best_fp32_val = va["total"]
                _save_ckpt(best_fp32_path, model, opt, "fp32", ep + 1, best_fp32_val, best_qat_val, history)
            _save_ckpt(last_ckpt, model, opt, "fp32", ep + 1, best_fp32_val, best_qat_val, history)
        start_phase = "qat"
        start_epoch = 0

    # Phase 2: HiFi3 INT8/INT16 QAT fine-tuning
    if tcfg.qat_epochs > 0:
        if start_epoch == 0 and best_fp32_path.exists():
            fp32_state = torch.load(best_fp32_path, map_location=device)
            model.load_state_dict(fp32_state["model_state_dict"])
            print(f"[QAT init] loaded best FP32 checkpoint (val={best_fp32_val:.4f})")

        model.set_qat(True, freeze_scales=False)
        opt_q = torch.optim.AdamW(model.parameters(), lr=tcfg.qat_lr, weight_decay=tcfg.weight_decay)
        sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=max(1, tcfg.qat_epochs), eta_min=tcfg.qat_lr * 0.05)
        for _ in range(start_epoch):
            sched_q.step()

        freeze_at = max(1, int(round(tcfg.qat_epochs * 0.70)))
        for ep in range(start_epoch, tcfg.qat_epochs):
            if ep >= freeze_at:
                model.set_qat(True, freeze_scales=True)
            t0 = time.time()
            tr = _run_epoch(model, train_loader, criterion, device, opt_q, tcfg.grad_clip_norm, f"QAT {ep+1}/{tcfg.qat_epochs}")
            va = _run_epoch(model, val_loader, criterion, device, None, tcfg.grad_clip_norm, f"QAT Val {ep+1}")
            sched_q.step()
            rec = {"phase": "qat", "epoch": ep + 1, "train": tr, "val": va, "sec": round(time.time() - t0, 2)}
            history.append(rec)
            print(f"[QAT  ep {ep+1:02d}/{tcfg.qat_epochs}] train={tr['total']:.4f} val={va['total']:.4f} ({rec['sec']}s)")
            if va["total"] < best_qat_val:
                best_qat_val = va["total"]
                _save_ckpt(best_qat_path, model, opt_q, "qat", ep + 1, best_fp32_val, best_qat_val, history)
            _save_ckpt(last_ckpt, model, opt_q, "qat", ep + 1, best_fp32_val, best_qat_val, history)

    # Export C header from best QAT checkpoint (or current model)
    if best_qat_path.exists():
        qat_state = torch.load(best_qat_path, map_location="cpu")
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
        "best_fp32_val": best_fp32_val,
        "best_qat_val": best_qat_val,
        "best_fp32_path": str(best_fp32_path),
        "best_qat_path": str(best_qat_path),
        "header_path": str(header_path),
        "history": history,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Dual-Path RES-NN (FP32 -> HiFi3 INT8 QAT).")
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fp32-epochs", type=int, default=25)
    ap.add_argument("--qat-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--fp32-lr", type=float, default=1.5e-3)
    ap.add_argument("--qat-lr", type=float, default=3.0e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    tcfg = TrainConfig(
        fp32_epochs=args.fp32_epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        fp32_lr=args.fp32_lr,
        qat_lr=args.qat_lr,
        num_workers=args.workers,
    )
    run_training(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        out_dir=args.out_dir,
        train_cfg=tcfg,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
