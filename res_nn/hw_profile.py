"""Automatic Colab/Local hardware profiler and maximum-capacity resource planner."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Optional

import torch

try:
    import psutil as _psutil
except Exception:
    _psutil = None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected CPU, RAM, Disk, and CUDA GPU capabilities."""

    cpu_logical: int
    cpu_physical: int
    ram_total_bytes: int
    ram_avail_bytes: int
    local_disk_free_bytes: int
    device_type: str       # "cuda" or "cpu"
    gpu_name: str
    cc_major: int
    cc_minor: int
    vram_total_bytes: int
    amp_dtype: str         # "bf16", "fp16", or "none"
    supports_tf32: bool
    supports_fused_adamw: bool

    def summary(self) -> str:
        ram_gb = self.ram_total_bytes / (1024 ** 3)
        ram_av = self.ram_avail_bytes / (1024 ** 3)
        disk_gb = self.local_disk_free_bytes / (1024 ** 3)
        if self.device_type == "cuda":
            vram_gb = self.vram_total_bytes / (1024 ** 3)
            return (
                f"GPU={self.gpu_name} (cc {self.cc_major}.{self.cc_minor}, VRAM={vram_gb:.1f} GB, "
                f"AMP={self.amp_dtype}, TF32={self.supports_tf32}, FusedAdamW={self.supports_fused_adamw}) | "
                f"CPU={self.cpu_logical}c | RAM={ram_av:.1f}/{ram_gb:.1f} GB | DiskFree={disk_gb:.1f} GB"
            )
        return (
            f"Device=CPU ({self.cpu_logical} logical / {self.cpu_physical} physical cores) | "
            f"RAM={ram_av:.1f}/{ram_gb:.1f} GB | DiskFree={disk_gb:.1f} GB"
        )


def _detect_memory_bytes() -> tuple[int, int]:
    if _psutil is not None:
        vm = _psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    # Linux /proc/meminfo fallback
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total = avail = 0
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
        if total > 0:
            return total, (avail if avail > 0 else total // 2)
    # Windows GlobalMemoryStatusEx fallback
    if os.name == "nt":
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMSTAT()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
    return 8 * (1024 ** 3), 4 * (1024 ** 3)


def detect_hardware(local_scratch_path: Optional[Path | str] = None) -> HardwareProfile:
    """Detect actual CPU, RAM, local disk, and GPU capabilities."""
    cpu_logical = max(1, int(os.cpu_count() or 1))
    cpu_physical = cpu_logical
    if _psutil is not None:
        p = _psutil.cpu_count(logical=False)
        if p:
            cpu_physical = int(p)

    ram_total, ram_avail = _detect_memory_bytes()

    disk_probe = Path(local_scratch_path) if local_scratch_path is not None else (
        Path("/content") if Path("/content").is_dir() else Path.cwd()
    )
    while not disk_probe.exists() and disk_probe.parent != disk_probe:
        disk_probe = disk_probe.parent
    try:
        disk_free = int(shutil.disk_usage(disk_probe).free)
    except Exception:
        disk_free = 10 * (1024 ** 3)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cc_maj, cc_min = int(props.major), int(props.minor)
        vram = int(props.total_memory)
        supports_tf32 = cc_maj >= 8
        if cc_maj >= 8 and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            amp_dtype = "bf16"
        elif cc_maj >= 7:
            amp_dtype = "fp16"
        else:
            amp_dtype = "none"
        supports_fused = cc_maj >= 7
        return HardwareProfile(
            cpu_logical=cpu_logical,
            cpu_physical=cpu_physical,
            ram_total_bytes=ram_total,
            ram_avail_bytes=ram_avail,
            local_disk_free_bytes=disk_free,
            device_type="cuda",
            gpu_name=str(props.name),
            cc_major=cc_maj,
            cc_minor=cc_min,
            vram_total_bytes=vram,
            amp_dtype=amp_dtype,
            supports_tf32=supports_tf32,
            supports_fused_adamw=supports_fused,
        )

    return HardwareProfile(
        cpu_logical=cpu_logical,
        cpu_physical=cpu_physical,
        ram_total_bytes=ram_total,
        ram_avail_bytes=ram_avail,
        local_disk_free_bytes=disk_free,
        device_type="cpu",
        gpu_name="CPU",
        cc_major=0,
        cc_minor=0,
        vram_total_bytes=0,
        amp_dtype="none",
        supports_tf32=False,
        supports_fused_adamw=False,
    )


def configure_hardware_backends(hw: HardwareProfile) -> None:
    """Enable Tensor Core TF32 and cuDNN autotuner on Ampere+ GPUs."""
    if hw.device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = hw.supports_tf32
        torch.backends.cudnn.allow_tf32 = hw.supports_tf32
        torch.backends.cudnn.benchmark = True
        if hw.supports_tf32 and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def init_preprocess_worker() -> None:
    """Prevent BLAS/OpenMP thread oversubscription inside multiprocessing shard workers."""
    for env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_var] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def recommend_preprocess_workers(hw: Optional[HardwareProfile] = None) -> int:
    profile = detect_hardware() if hw is None else hw
    # Keep 1 core free only on large machines if needed; on Colab 2-core VMs use all 2 cores
    return max(1, profile.cpu_logical)


def select_storage_mode(
    compressed_bytes: int,
    estimated_ram_bytes: int,
    hw: HardwareProfile,
    requested_mode: str = "auto",
    local_cache_dir: Optional[Path] = None,
) -> str:
    """Choose optimal data loading tier: ``ram_preload`` > ``local_ssd`` > ``stream``."""
    if requested_mode in ("ram_preload", "local_ssd", "stream"):
        return requested_mode
    if hw.ram_avail_bytes >= 32 * (1024 ** 3):
        ram_budget = min(int(hw.ram_avail_bytes * 0.75), hw.ram_avail_bytes - 10 * (1024 ** 3))
    else:
        ram_budget = int(hw.ram_avail_bytes * 0.58)
    if estimated_ram_bytes > 0 and estimated_ram_bytes <= ram_budget:
        return "ram_preload"
    if local_cache_dir is not None and compressed_bytes > 0 and int(compressed_bytes * 1.20) <= hw.local_disk_free_bytes:
        return "local_ssd"
    return "stream"


def recommend_dataloader_workers(hw: HardwareProfile, storage_mode: str, requested_workers: int = -1) -> int:
    if requested_workers >= 0:
        return int(requested_workers)
    if os.name == "nt":
        # Windows spawn overhead makes 0 workers faster for small/in-RAM datasets
        return 0 if storage_mode == "ram_preload" else min(2, max(0, hw.cpu_logical // 2))
    if storage_mode == "ram_preload":
        return min(4, max(2, hw.cpu_logical // 2)) if hw.device_type == "cuda" else 0
    return min(8, max(2, hw.cpu_logical))


def probe_max_batch_size(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    seq_len: int,
    num_train_clips: int,
    hw: HardwareProfile,
    min_bs: int = 16,
    max_bs: int = 512,
    vram_target_frac: float = 0.78,
) -> int:
    """Auto-probe the largest safe batch size for the actual GPU/CPU (tested under peak QAT memory)."""
    # Ensure at least ~4-8 optimizer steps per epoch on small datasets
    dataset_cap = max(min_bs, min(max_bs, max(1, num_train_clips // 4)))
    if num_train_clips < min_bs:
        return max(1, num_train_clips)

    if hw.device_type != "cuda":
        # On CPU, moderate batch sizes (32-64) maximize L2/L3 cache efficiency
        cpu_bs = 64 if hw.cpu_logical >= 8 else 32
        return min(cpu_bs, dataset_cap)

    device = torch.device("cuda")
    was_training = model.training
    was_qat = getattr(model, "qat_enabled", False)
    model.train(True)
    if hasattr(model, "set_qat"):
        model.set_qat(True, freeze_scales=False)

    best_bs = min_bs
    budget = int(hw.vram_total_bytes * vram_target_frac)
    cand = min_bs
    while cand <= dataset_cap:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            erb = torch.zeros((cand, seq_len, 32, 4), device=device, dtype=torch.float32)
            lf = torch.zeros((cand, seq_len, 48, 3), device=device, dtype=torch.float32)
            e_c = torch.full((cand, seq_len, 254), 0.25, device=device, dtype=torch.float32)
            s_c = torch.full((cand, seq_len, 254), 0.15, device=device, dtype=torch.float32)
            vad = torch.ones((cand, seq_len), device=device, dtype=torch.float32)

            out, _ = model(erb, lf)
            loss, _ = criterion(out, e_c, s_c, vad, compressed_inputs=True)
            loss.backward()
            peak = int(torch.cuda.max_memory_allocated(device))
            model.zero_grad(set_to_none=True)
            del erb, lf, e_c, s_c, vad, out, loss
            torch.cuda.empty_cache()
            if peak <= budget:
                best_bs = cand
                cand *= 2
            else:
                break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                break
            raise

    if hasattr(model, "set_qat"):
        model.set_qat(was_qat, freeze_scales=False)
    model.train(was_training)
    torch.cuda.empty_cache()
    return best_bs


def scale_lr_for_batch_size(base_lr: float, batch_size: int, ref_batch_size: int = 64) -> float:
    """Gentle sqrt LR scaling when auto-probed batch size exceeds reference 64."""
    if batch_size <= ref_batch_size:
        return float(base_lr)
    return float(base_lr * math.sqrt(float(batch_size) / float(ref_batch_size)))
