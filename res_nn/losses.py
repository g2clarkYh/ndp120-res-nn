"""Fidelity-first telephony intelligibility loss (supports pre-compressed Q13 shards and raw mags)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, TrainConfig
from .model import ModelOutput


class IntelligibilityLoss(nn.Module):
    """Composite loss tuned for human voice intelligibility in double-talk & nonlinear echo."""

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
        diff = c_tgt - c_hat  # > 0 means speech attenuation (under-estimation)
        is_sp = (vad > 0.5).unsqueeze(-1)
        w = torch.ones_like(diff)
        w = torch.where(is_sp & (diff > 0.0), torch.full_like(w, self.tcfg.speech_under_weight), w)
        w = torch.where((~is_sp) & (diff < 0.0), torch.full_like(w, self.tcfg.silence_over_weight), w)
        return torch.mean(w * torch.abs(diff))

    def forward(
        self,
        out: ModelOutput,
        e_in: torch.Tensor,
        s_in: torch.Tensor,
        vad: torch.Tensor,
        *,
        compressed_inputs: bool = False,
        return_tensors: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Compute loss from either pre-compressed ``(B, T, 254) |X|^0.3`` or raw ``(B, T, 257) |X|``."""
        eps = 1.0e-7
        p = float(self.tcfg.compress_exp)
        g_act = out.g_final[:, :, 2:256].float()
        e_in_f = e_in.float()
        s_in_f = s_in.float()
        vad_f = vad.float()

        if compressed_inputs or e_in_f.shape[-1] == 254:
            # Exact algebraic identity: (g * e)^p == g^p * e^p (eliminates 2/3 of pow() calls)
            c_hat = torch.pow(g_act.clamp_min(eps), p) * e_in_f
            c_tgt = s_in_f
        else:
            s_hat = g_act * e_in_f[:, :, 2:256]
            c_hat = torch.pow(s_hat + eps, p)
            c_tgt = torch.pow(s_in_f[:, :, 2:256] + eps, p)

        loss_mag = self._asym_compressed_l1(c_hat, c_tgt, vad_f)
        loss_l2 = F.mse_loss(c_hat, c_tgt)

        lf_end = max(1, self.mcfg.num_lf_bins - 2)
        loss_lf = self._asym_compressed_l1(c_hat[:, :, :lf_end], c_tgt[:, :, :lf_end], vad_f)

        if c_hat.shape[1] > 1:
            d_hat = c_hat[:, 1:, :] - c_hat[:, :-1, :]
            d_tgt = c_tgt[:, 1:, :] - c_tgt[:, :-1, :]
            sp_pair = torch.maximum(vad_f[:, 1:], vad_f[:, :-1]).unsqueeze(-1)
            loss_mod = torch.sum(sp_pair * torch.abs(d_hat - d_tgt)) / (torch.sum(sp_pair) * c_hat.shape[-1] + 1.0)
            non_sp_pair = 1.0 - sp_pair
            loss_smooth = torch.sum(non_sp_pair * torch.abs(g_act[:, 1:, :] - g_act[:, :-1, :])) / (
                torch.sum(non_sp_pair) * g_act.shape[-1] + 1.0
            )
        else:
            loss_mod = torch.zeros((), device=c_hat.device, dtype=c_hat.dtype)
            loss_smooth = torch.zeros((), device=c_hat.device, dtype=c_hat.dtype)

        loss_vad = F.binary_cross_entropy_with_logits(out.p_speech_logit.float(), vad_f)

        total = (
            loss_mag
            + self.tcfg.l2_loss_weight * loss_l2
            + self.tcfg.lf_loss_weight * loss_lf
            + self.tcfg.mod_loss_weight * loss_mod
            + self.tcfg.smooth_loss_weight * loss_smooth
            + self.tcfg.vad_loss_weight * loss_vad
        )

        with torch.no_grad():
            sp_mask = (vad_f > 0.5).to(torch.float32).unsqueeze(-1)
            ns_mask = 1.0 - sp_mask
            sp_den = torch.sum(sp_mask) * float(g_act.shape[-1])
            ns_den = torch.sum(ns_mask) * float(g_act.shape[-1])
            zero = torch.zeros((), device=g_act.device, dtype=torch.float32)
            sp_ret_t = torch.where(sp_den > 0.0, torch.sum(sp_mask * g_act) / sp_den.clamp_min(1.0), zero)
            ns_gain_t = torch.where(ns_den > 0.0, torch.sum(ns_mask * g_act) / ns_den.clamp_min(1.0), zero)
            ns_supp_db_t = torch.where(ns_den > 0.0, -20.0 * torch.log10(ns_gain_t + 1.0e-5), zero)

        if return_tensors:
            parts: Dict[str, object] = {
                "total": total.detach(),
                "mag": loss_mag.detach(),
                "lf": loss_lf.detach(),
                "mod": loss_mod.detach(),
                "vad": loss_vad.detach(),
                "sp_ret": sp_ret_t.detach(),
                "ns_supp_db": ns_supp_db_t.detach(),
            }
            return total, parts

        parts = {
            "total": float(total.detach().item()),
            "mag": float(loss_mag.detach().item()),
            "lf": float(loss_lf.detach().item()),
            "mod": float(loss_mod.detach().item()),
            "vad": float(loss_vad.detach().item()),
            "sp_ret": float(sp_ret_t.item()),
            "ns_supp_db": float(ns_supp_db_t.item()),
        }
        return total, parts
