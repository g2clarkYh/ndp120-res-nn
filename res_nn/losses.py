"""Fidelity-first telephony intelligibility loss (asymmetric compressed mag + modulation + LF + VAD)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, TrainConfig
from .model import ModelOutput


class IntelligibilityLoss(nn.Module):
    """Composite loss tuned for human voice intelligibility in double-talk & nonlinear echo.

    Components:
      1. Asymmetric power-law compressed spectral magnitude loss (c = 0.3):
         - 2.0x penalty on target speech attenuation during active speech frames (vad == 1)
         - 2.0x penalty on echo/noise leakage during non-speech / pure-echo frames (vad == 0)
      2. Temporal modulation L1 loss across speech frames (correlates with STOI intelligibility).
      3. Low-frequency (<1.5 kHz, bins 2..47) fine harmonic contrast loss.
      4. Auxiliary frame-level VAD BCE loss for the dynamic comfort floor gate.
    """

    def __init__(self, train_cfg: Optional[TrainConfig] = None, model_cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.tcfg = TrainConfig() if train_cfg is None else train_cfg
        self.mcfg = ModelConfig() if model_cfg is None else model_cfg

    def _asym_compressed_l1(
        self,
        c_hat: torch.Tensor,
        c_tgt: torch.Tensor,
        vad: torch.Tensor,
    ) -> torch.Tensor:
        diff = c_tgt - c_hat  # > 0 means speech under-estimation (attenuation)
        is_sp = (vad > 0.5).unsqueeze(-1)
        w = torch.ones_like(diff)
        w = torch.where(is_sp & (diff > 0.0), torch.full_like(w, self.tcfg.speech_under_weight), w)
        w = torch.where((~is_sp) & (diff < 0.0), torch.full_like(w, self.tcfg.silence_over_weight), w)
        return torch.mean(w * torch.abs(diff))

    def forward(
        self,
        out: ModelOutput,
        e_mag: torch.Tensor,
        s_mag: torch.Tensor,
        vad: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        eps = 1.0e-7
        p = float(self.tcfg.compress_exp)

        # Evaluate on active bins 2..255 (DC, 31.25 Hz, Nyquist are intentionally cleared)
        s_hat = out.g_final[:, :, 2:256] * e_mag[:, :, 2:256]
        s_ref = s_mag[:, :, 2:256]

        c_hat = torch.pow(s_hat + eps, p)
        c_tgt = torch.pow(s_ref + eps, p)

        loss_mag = self._asym_compressed_l1(c_hat, c_tgt, vad)

        # Low-frequency (<1.5 kHz, bins 2..47 -> slice 0..46 of active bins)
        lf_end = max(1, self.mcfg.num_lf_bins - 2)
        loss_lf = self._asym_compressed_l1(c_hat[:, :, :lf_end], c_tgt[:, :, :lf_end], vad)

        # Temporal modulation consistency on active speech transitions
        if c_hat.shape[1] > 1:
            d_hat = c_hat[:, 1:, :] - c_hat[:, :-1, :]
            d_tgt = c_tgt[:, 1:, :] - c_tgt[:, :-1, :]
            sp_pair = torch.maximum(vad[:, 1:], vad[:, :-1]).unsqueeze(-1)
            loss_mod = torch.sum(sp_pair * torch.abs(d_hat - d_tgt)) / (torch.sum(sp_pair) * c_hat.shape[-1] + 1.0)
        else:
            loss_mod = torch.zeros((), device=c_hat.device, dtype=c_hat.dtype)

        loss_vad = F.binary_cross_entropy_with_logits(out.p_speech_logit, vad)

        total = (
            loss_mag
            + self.tcfg.lf_loss_weight * loss_lf
            + self.tcfg.mod_loss_weight * loss_mod
            + self.tcfg.vad_loss_weight * loss_vad
        )
        parts = {
            "total": float(total.detach().item()),
            "mag": float(loss_mag.detach().item()),
            "lf": float(loss_lf.detach().item()),
            "mod": float(loss_mod.detach().item()),
            "vad": float(loss_vad.detach().item()),
        }
        return total, parts
