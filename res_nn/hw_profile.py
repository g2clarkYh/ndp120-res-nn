"""Automatic Colab/Local hardware profiler and maximum-capacity resource planner."""
from __future__ import annotations

from contextlib import nullcontext
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
from typing import Optional, Tuple

import torch

try:
    import psutil as _psutil
except Exception:
    _psutil = None

# Storage & memory safety constants with engineering rationale
LOCAL_SSD_SAFETY_FACTOR = 1.15         # 15% filesystem headroom when mirroring compressed shards to local NVMe
NVME_MMAP_SAFETY_FACTOR = 1.10         # 10% filesystem headroom for flat uncompressed local NVMe mmap files
VRAM_PRELOAD_HEADROOM_BYTES = 4 * (1024 ** 3)  # 4 GiB CUDA driver/allocator safety reserve
VRAM_ACTIVATION_MULTIPLIER = 1.5       # safety factor on measured peak batch activation+gradient VRAM
DEFAULT_MAX_AUTO_BATCH_SIZE = 512      # preserves >= ~250 updates/epoch on 150h corpus for GRU convergence
HIGH_RAM_THRESHOLD_BYTES = 32 * (1024 ** 3)
HIGH_RAM_KEEP_FREE_BYTES = 10 * (1024 ** 3)
HIGH_RAM_BUDGET_FRAC = 0.75
LOW_RAM_BUDGET_FRAC = 0.58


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


def is_slow_fuse_mount(path: Path) -> bool:
    s = str(path).replace("\\", "/").lower()
    return s.startswith("/content/drive") or "/mydrive/" in s or "/shareddrives/" in s


def should_stage_to_local_ssd(
    shard_dir: Path,
    local_cache_dir: Optional[Path],
    compressed_bytes: int,
    hw: HardwareProfile,
) -> bool:
    """Return True when shards sit on Drive FUSE and fit comfortably on local NVMe SSD."""
    if local_cache_dir is None or compressed_bytes <= 0:
        return False
    if not is_slow_fuse_mount(shard_dir):
        return False
    try:
        if shard_dir.resolve() == local_cache_dir.resolve():
            return False
    except OSError:
        pass
    return int(compressed_bytes * LOCAL_SSD_SAFETY_FACTOR) <= hw.local_disk_free_bytes


def select_storage_mode(
    compressed_bytes: int,
    estimated_ram_bytes: int,
    hw: HardwareProfile,
    requested_mode: str = "auto",
    local_cache_dir: Optional[Path] = None,
) -> str:
    """Choose optimal data loading tier: ``vram_preload`` / ``ram_preload`` > ``nvme_mmap`` > ``local_ssd`` > ``stream``."""
    if requested_mode in ("vram_preload", "ram_preload", "nvme_mmap", "local_ssd", "stream"):
        return requested_mode
    if hw.ram_avail_bytes >= HIGH_RAM_THRESHOLD_BYTES:
        ram_budget = min(int(hw.ram_avail_bytes * HIGH_RAM_BUDGET_FRAC), hw.ram_avail_bytes - HIGH_RAM_KEEP_FREE_BYTES)
    else:
        ram_budget = int(hw.ram_avail_bytes * LOW_RAM_BUDGET_FRAC)
    if estimated_ram_bytes > 0 and estimated_ram_bytes <= ram_budget:
        return "ram_preload"
    if (
        local_cache_dir is not None
        and estimated_ram_bytes > 0
        and int(estimated_ram_bytes * NVME_MMAP_SAFETY_FACTOR) <= hw.local_disk_free_bytes
    ):
        return "nvme_mmap"
    if (
        local_cache_dir is not None
        and compressed_bytes > 0
        and int(compressed_bytes * LOCAL_SSD_SAFETY_FACTOR) <= hw.local_disk_free_bytes
    ):
        return "local_ssd"
    return "stream"


def can_preload_to_vram(
    dataset_ram_bytes: int,
    peak_batch_vram_bytes: int,
    requested_mode: str,
) -> bool:
    """Return True if compact dataset tensors fit in free GPU VRAM alongside peak training activations."""
    if not torch.cuda.is_available() or dataset_ram_bytes <= 0:
        return False
    if requested_mode not in ("auto", "vram_preload"):
        return False
    free_bytes, _ = torch.cuda.mem_get_info()
    if requested_mode == "vram_preload":
        return (dataset_ram_bytes + peak_batch_vram_bytes) < free_bytes
    required = dataset_ram_bytes + int(peak_batch_vram_bytes * VRAM_ACTIVATION_MULTIPLIER) + VRAM_PRELOAD_HEADROOM_BYTES
    return required <= free_bytes


def recommend_dataloader_workers(hw: HardwareProfile, storage_mode: str, requested_workers: int = -1) -> int:
    if requested_workers >= 0:
        return int(requested_workers)
    if storage_mode in ("ram_preload", "vram_preload", "nvme_mmap"):
        return 0
    if os.name == "nt":
        return min(2, max(1, hw.cpu_logical // 2))
    return min(6, max(2, hw.cpu_logical))


def _run_probe_step(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    batch_shape: Tuple[int, int],
    device: torch.device,
    amp_dtype_str: str,
) -> int:
    """Run one synthetic forward+backward step and return peak allocated CUDA bytes."""
    cand, seq_len = batch_shape
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    erb = torch.zeros((cand, seq_len, 32, 4), device=device, dtype=torch.float32)
    lf = torch.zeros((cand, seq_len, 48, 3), device=device, dtype=torch.float32)
    e_c = torch.full((cand, seq_len, 254), 0.25, device=device, dtype=torch.float32)
    s_c = torch.full((cand, seq_len, 254), 0.15, device=device, dtype=torch.float32)
    vad = torch.ones((cand, seq_len), device=device, dtype=torch.float32)

    use_amp = device.type == "cuda" and amp_dtype_str in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    with amp_ctx:
        out, _ = model(erb, lf)
        loss, _ = criterion(out, e_c, s_c, vad, compressed_inputs=True)
    loss.backward()
    peak = int(torch.cuda.max_memory_allocated(device))
    model.zero_grad(set_to_none=True)
    del erb, lf, e_c, s_c, vad, out, loss
    torch.cuda.empty_cache()
    return peak


def probe_batch_and_vram(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    seq_len: int,
    num_train_clips: int,
    hw: HardwareProfile,
    min_bs: int = 16,
    max_bs: int = DEFAULT_MAX_AUTO_BATCH_SIZE,
    vram_target_frac: float = 0.78,
    probe_qat: bool = True,
) -> Tuple[int, int]:
    """Validate active training phase(s) and probe ``(best_bs, peak_vram_bytes)``."""
    dataset_cap = max(min_bs, min(max_bs, max(1, num_train_clips // 4)))
    if num_train_clips < min_bs:
        return max(1, num_train_clips), 0

    if hw.device_type != "cuda":
        cpu_bs = 64 if hw.cpu_logical >= 8 else 32
        return min(cpu_bs, dataset_cap), 0

    device = torch.device("cuda")
    was_training = model.training
    was_qat = getattr(model, "qat_enabled", False)
    prev_frozen = {
        name: bool(getattr(mod, "scale_frozen", False))
        for name, mod in model.named_modules()
        if hasattr(mod, "scale_frozen")
    }
    model.train(True)

    try:
        free_vram, _ = torch.cuda.mem_get_info(device)
    except Exception:
        free_vram = hw.vram_total_bytes
    budget = int(free_vram * vram_target_frac)

    from . import model as _model_mod

    prev_disable_compile = _model_mod._DISABLE_SINGLE_STEP_COMPILE
    _model_mod._DISABLE_SINGLE_STEP_COMPILE = True

    best_bs = min_bs
    best_peak = 0
    try:
        # 1. Fail-fast smoke test of Phase 1 (FP32 + AMP cuDNN GRU forward+backward) before loading shards
        if hasattr(model, "set_qat"):
            model.set_qat(False, freeze_scales=True)
        fp32_peak = _run_probe_step(model, criterion, (min_bs, seq_len), device, hw.amp_dtype)
        best_peak = fp32_peak

        # 2. Probe peak memory under Phase 2 (strict FP32 QAT) if QAT is enabled, else under Phase 1 (FP32+AMP)
        if probe_qat and hasattr(model, "set_qat"):
            model.set_qat(True, freeze_scales=True)
        probe_amp = "none" if probe_qat else hw.amp_dtype
        cand = min_bs
        while cand <= dataset_cap:
            try:
                peak = _run_probe_step(model, criterion, (cand, seq_len), device, probe_amp)
                if peak <= budget:
                    best_bs = cand
                    best_peak = max(best_peak, peak)
                    cand *= 2
                else:
                    break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    break
                raise
    finally:
        _model_mod._DISABLE_SINGLE_STEP_COMPILE = prev_disable_compile
        if hasattr(model, "set_qat"):
            model.set_qat(was_qat, freeze_scales=True)
        for name, mod in model.named_modules():
            if name in prev_frozen:
                mod.scale_frozen = prev_frozen[name]
        model.train(was_training)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    return best_bs, best_peak


def probe_max_batch_size(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    seq_len: int,
    num_train_clips: int,
    hw: HardwareProfile,
    min_bs: int = 16,
    max_bs: int = DEFAULT_MAX_AUTO_BATCH_SIZE,
    vram_target_frac: float = 0.78,
) -> int:
    """Auto-probe the largest safe batch size for the actual GPU/CPU."""
    best_bs, _ = probe_batch_and_vram(
        model=model,
        criterion=criterion,
        seq_len=seq_len,
        num_train_clips=num_train_clips,
        hw=hw,
        min_bs=min_bs,
        max_bs=max_bs,
        vram_target_frac=vram_target_frac,
    )
    return best_bs


def scale_lr_for_batch_size(base_lr: float, batch_size: int, ref_batch_size: int = 64) -> float:
    """Gentle sqrt LR scaling when auto-probed batch size exceeds reference 64."""
    if batch_size <= ref_batch_size:
        return float(base_lr)
    return float(base_lr * math.sqrt(float(batch_size) / float(ref_batch_size)))
