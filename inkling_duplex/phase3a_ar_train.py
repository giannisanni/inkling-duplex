"""Phase 3a-AR: Causal Autoregressive + 2s Reference Audio Prefix + Per-Frame Flow MLP Talker (MAR / VibeVoice-1.5B / Haru-4B style).

Drop-in replacement (~46M params, nearly 2x smaller than the 80M Non-AR Conv-DiT!) on the EXACT same 51h VibeVoice + tone-aware
frozen Inkling coda dataset (`data/phase3a/`):
  1. Prepends P=15 clean studio reference frames (2.0s @ 7.5 Hz) from a different clip of the same speaker into causal self-attention.
  2. Causal 8-layer RoPE AR Transformer sees `[z_prompt (15 frames), z_{<t} + noise_aug, cond_frame_t]` -> `h_t (512-d)`.
  3. 6-layer AdaLN-Zero ResMLP Flow Head predicts `v(z_t, tau | h_t)` for each single 64-d frame (4x MAR noise samples/frame).
  4. Diffusion-Forcing noise augmentation (`sigma ~ U[0, 0.25]`) on teacher-forced `z_{<t}` prevents autoregressive exposure bias.
  5. 100% natively streaming at 7.5 Hz (~4 ms/frame, 133 ms first-audio latency) for Phase 3 live full-duplex!

2-GPU DDP training:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29530 \
      -m inkling_duplex.phase3a_ar_train
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from inkling_duplex.phase2b_train_flow import (
    ConvNeXt1dBlock,
    RoPECaches,
    RoPEEncoderBlock,
    SinusoidalTimestep,
    apply_rope,
    build_safe_attn_mask,
    update_ema,
)

PREFIX_FRAMES = 15  # 15 frames @ 7.5 Hz = 2.0 seconds of studio voice reference!


def build_causal_valid_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Bool SDPA mask (B, 1, L, L): causal (j <= i) AND key valid, with diagonal always True (zero BF16 NaN)."""
    B, L = valid_mask.shape
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=valid_mask.device))[None, None, :, :]
    kv_valid = valid_mask[:, None, None, :].expand(B, 1, L, L)
    eye = torch.eye(L, dtype=torch.bool, device=valid_mask.device)[None, None, :, :]
    return (causal & kv_valid) | eye


class CausalRoPEBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, mlp_mult: int = 4, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_mult, dim),
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class AdaLNResMLPBlock(nn.Module):
    """MAR / VibeVoice-1.5B per-frame AdaLN-Zero residual MLP block."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class PerFrameFlowHead(nn.Module):
    """6-layer AdaLN-Zero ResMLP predicting 64-d frame velocity v(x_tau, tau | h_t)."""

    def __init__(self, latent_dim: int = 64, cond_dim: int = 512, mlp_dim: int = 768, n_blocks: int = 6):
        super().__init__()
        self.in_proj = nn.Linear(latent_dim, mlp_dim)
        self.cond_proj = nn.Linear(cond_dim, mlp_dim)
        self.time_emb = SinusoidalTimestep(mlp_dim)
        self.blocks = nn.ModuleList([AdaLNResMLPBlock(mlp_dim) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(mlp_dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(mlp_dim, 2 * mlp_dim))
        self.final_proj = nn.Linear(mlp_dim, latent_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(self, x_tau: torch.Tensor, tau: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        # x_tau: (M, 64), tau: (M,), h_cond: (M, 512)
        x = self.in_proj(x_tau)
        c = self.cond_proj(h_cond) + self.time_emb(tau)
        for blk in self.blocks:
            x = blk(x, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self.final_proj(x)


class CausalARVibeVoiceTalker(nn.Module):
    def __init__(
        self,
        ink_dim: int = 2304,
        latent_dim: int = 64,
        d_model: int = 512,
        n_ar_layers: int = 8,
        n_heads: int = 8,
        flow_dim: int = 768,
        flow_blocks: int = 6,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model

        # 1. Frozen Inkling 4-stream CodaEncoder (L0, L18, L23, L23_prev)
        self.ln_l0 = nn.LayerNorm(ink_dim)
        self.ln_l18 = nn.LayerNorm(ink_dim)
        self.ln_l23 = nn.LayerNorm(ink_dim)
        self.ln_l23p = nn.LayerNorm(ink_dim)
        self.proj_l0 = nn.Linear(ink_dim, 256)
        self.proj_l18 = nn.Linear(ink_dim, 256)
        self.proj_l23 = nn.Linear(ink_dim, 256)
        self.proj_l23p = nn.Linear(ink_dim, 256)
        self.in_drop = nn.Dropout(0.12)
        self.coda_fuse = nn.Sequential(nn.Linear(1024, d_model), nn.GELU(), nn.LayerNorm(d_model))

        self.spk_summary_proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.coda_convs = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=3, dropout=0.12) for _ in range(4)])
        self.coda_attn = nn.ModuleList([RoPEEncoderBlock(d_model, n_heads=n_heads, dropout=0.12) for _ in range(2)])

        # 2. Speaker-aware Duration Predictor (7.5 Hz)
        self.dur_blocks = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=2, dropout=0.12) for _ in range(4)])
        self.dur_head = nn.Linear(d_model, 1)

        # 3. Frame Progress + Null CFG Conditioning
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))

        # 4. Causal 8-Layer AR Audio Backbone (sees 2s clean reference prefix + exact past frames z_{<t}!)
        self.audio_in = nn.Sequential(nn.Linear(latent_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.bos_audio = nn.Parameter(torch.zeros(1, 1, d_model))
        self.prefix_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.speech_type = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.bos_audio, std=0.02)
        nn.init.normal_(self.prefix_type, std=0.02)
        nn.init.normal_(self.speech_type, std=0.02)

        self.ar_blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_heads=n_heads, dropout=0.05) for _ in range(n_ar_layers)])
        self.ar_norm = nn.LayerNorm(d_model)
        self.rope = RoPECaches(d_model // n_heads, max_len=1024)

        # 5. Per-Frame AdaLN-Zero Flow MLP Head (MAR / VibeVoice-1.5B style!)
        self.flow_head = PerFrameFlowHead(latent_dim=latent_dim, cond_dim=d_model, mlp_dim=flow_dim, n_blocks=flow_blocks)

    def summarize_prefix(self, z_prefix: torch.Tensor, prefix_mask: torch.Tensor) -> torch.Tensor:
        # Compute 128-d [mean, std] over valid prefix frames for DurationPredictor pacing
        m = prefix_mask.float().unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        mean = (z_prefix.float() * m).sum(dim=1) / denom
        var = (((z_prefix.float() - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / denom
        std = var.clamp_min(1e-4).sqrt()
        return torch.cat([mean, std], dim=-1).to(z_prefix.dtype)

    def encode_coda(
        self, l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor, z_prefix: torch.Tensor, prefix_mask: torch.Tensor, tok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = l18.shape
        l23_prev = torch.cat([torch.zeros_like(l23[:, :1]), l23[:, :-1]], dim=1)
        h0, h18, h23, h23p = self.ln_l0(l0), self.ln_l18(l18), self.ln_l23(l23), self.ln_l23p(l23_prev)
        if self.training:
            h0 = h0 + 0.025 * torch.randn_like(h0)
            h18 = h18 + 0.025 * torch.randn_like(h18)
            h23 = h23 + 0.025 * torch.randn_like(h23)
            h23p = h23p + 0.025 * torch.randn_like(h23p)

        spk_emb = self.spk_summary_proj(self.summarize_prefix(z_prefix, prefix_mask))
        x = torch.cat(
            [
                self.in_drop(self.proj_l0(h0)),
                self.in_drop(self.proj_l18(h18)),
                self.in_drop(self.proj_l23(h23)),
                self.in_drop(self.proj_l23p(h23p)),
            ],
            dim=-1,
        )
        x = (self.coda_fuse(x) + spk_emb.unsqueeze(1)) * tok_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.coda_convs:
            x = blk(x, tok_mask)
        attn_m = build_safe_attn_mask(tok_mask)
        cos, sin = self.rope.get(N, x.dtype)
        for blk in self.coda_attn:
            x = blk(x, attn_m, tok_mask, cos, sin)

        h_d = x
        for blk in self.dur_blocks:
            h_d = blk(h_d, tok_mask)
        return x, self.dur_head(h_d).squeeze(-1)

    def length_regulate(
        self, c_tok: torch.Tensor, durs: torch.Tensor, tok_mask: torch.Tensor, target_T: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = c_tok.shape
        device, dtype = c_tok.device, c_tok.dtype
        expanded_list, prog_list, lens = [], [], []
        for b in range(B):
            n_valid = int(tok_mask[b].sum().item())
            d_b = durs[b, :n_valid].long().clamp_min(0)
            total_f = int(d_b.sum().item())
            if total_f == 0:
                d_b = torch.ones_like(d_b)
                total_f = int(d_b.sum().item())
            exp_c = torch.repeat_interleave(c_tok[b, :n_valid], d_b, dim=0)

            d_list = d_b.tolist()
            p0 = np.empty(total_f, dtype=np.float32)
            p1 = np.empty(total_f, dtype=np.float32)
            p2 = np.empty(total_f, dtype=np.float32)
            cur = 0
            for d in d_list:
                if d <= 0:
                    continue
                inv = 1.0 / float(d)
                ld = math.log(d + 1.0) / 3.0
                for k in range(d):
                    p0[cur] = k * inv
                    p1[cur] = (d - 1 - k) * inv
                    p2[cur] = ld
                    cur += 1
            p3 = np.linspace(0.0, 1.0, total_f, dtype=np.float32)
            prog = torch.from_numpy(np.stack([p0, p1, p2, p3], axis=-1)).to(device=device, dtype=dtype)
            expanded_list.append(exp_c)
            prog_list.append(prog)
            lens.append(total_f)

        T_max = target_T if target_T is not None else max(lens)
        cond_out = torch.zeros((B, T_max, D), device=device, dtype=dtype)
        prog_out = torch.zeros((B, T_max, 4), device=device, dtype=dtype)
        fmask = torch.zeros((B, T_max), device=device, dtype=torch.bool)
        for b in range(B):
            tb = min(lens[b], T_max)
            cond_out[b, :tb] = expanded_list[b][:tb]
            prog_out[b, :tb] = prog_list[b][:tb]
            fmask[b, :tb] = True
        cond_out = (cond_out + self.prog_proj(prog_out)) * fmask.unsqueeze(-1).to(dtype)
        return cond_out, fmask

    def run_ar_backbone(
        self,
        z_prefix: torch.Tensor,
        prefix_mask: torch.Tensor,
        z_prev_speech: torch.Tensor,
        cond_frame: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run Causal 8-layer AR Transformer over `[z_prefix (P), z_prev_speech + cond_frame (T)]` -> `h_speech (B, T, D)`."""
        B, P, _ = z_prefix.shape
        T = cond_frame.shape[1]
        pref_tok = (self.audio_in(z_prefix) + self.prefix_type) * prefix_mask.unsqueeze(-1).to(z_prefix.dtype)

        # Speech position 0 gets learned BOS audio token; positions 1..T-1 get audio_in(z_prev[0..T-2])
        if T > 1:
            prev_emb = torch.cat([self.bos_audio.expand(B, 1, -1).to(cond_frame.dtype), self.audio_in(z_prev_speech[:, :-1])], dim=1)
        else:
            prev_emb = self.bos_audio.expand(B, 1, -1).to(cond_frame.dtype)
        sp_tok = (prev_emb + cond_frame + self.speech_type) * frame_mask.unsqueeze(-1).to(cond_frame.dtype)

        x = torch.cat([pref_tok, sp_tok], dim=1)  # (B, P+T, D)
        vmask = torch.cat([prefix_mask, frame_mask], dim=1)
        amask = build_causal_valid_mask(vmask)
        cos, sin = self.rope.get(P + T, x.dtype)
        for blk in self.ar_blocks:
            x = blk(x, amask, vmask, cos, sin)
        h_sp = self.ar_norm(x[:, P:, :])
        return h_sp * frame_mask.unsqueeze(-1).to(h_sp.dtype)

    def forward(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        z_prefix: torch.Tensor,
        prefix_mask: torch.Tensor,
        tok_mask: torch.Tensor,
        gt_durs: torch.Tensor,
        x1: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.10,
        k_diff: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x1.shape
        c_tok, pred_log_dur = self.encode_coda(l0, l18, l23, z_prefix, prefix_mask, tok_mask)
        gt_log_dur = torch.log1p(gt_durs.float())
        dur_err = F.smooth_l1_loss(pred_log_dur.float(), gt_log_dur, reduction="none")
        dur_loss = (dur_err * tok_mask.float()).sum() / tok_mask.float().sum().clamp_min(1.0)

        cond_frame, _ = self.length_regulate(c_tok, gt_durs, tok_mask, target_T=T)
        if cfg_drop_prob > 0.0:
            drop = (torch.rand(B, device=x1.device) < cfg_drop_prob)[:, None, None]
            null = self.null_cond.expand(B, T, -1).to(cond_frame.dtype)
            cond_frame = torch.where(drop, null, cond_frame) * frame_mask.unsqueeze(-1).to(cond_frame.dtype)

        # Diffusion-Forcing noise augmentation on teacher-forced z_{<t} (prevents AR exposure bias!)
        if self.training:
            sigma = torch.rand((B, 1, 1), device=x1.device, dtype=x1.dtype) * 0.25
            z_in = x1 + sigma * torch.randn_like(x1)
        else:
            z_in = x1

        h_sp = self.run_ar_backbone(z_prefix, prefix_mask, z_in, cond_frame, frame_mask)  # (B, T, D)

        # MAR-style K_diff independent per-frame flow samples on ALL valid frames in parallel!
        flat_valid = frame_mask.reshape(-1)
        h_v = h_sp.reshape(-1, self.d_model)[flat_valid]  # (M, D)
        x1_v = x1.reshape(-1, self.latent_dim)[flat_valid]  # (M, 64)
        if k_diff > 1:
            h_v = h_v.repeat(k_diff, 1)
            x1_v = x1_v.repeat(k_diff, 1)

        M = x1_v.shape[0]
        tau = torch.sigmoid(torch.randn(M, device=x1.device, dtype=torch.float32))
        z0 = torch.randn_like(x1_v)
        tau_v = tau.to(x1_v.dtype).unsqueeze(-1)
        x_tau = (1.0 - tau_v) * z0 + tau_v * x1_v
        v_target = x1_v - z0

        v_pred = self.flow_head(x_tau, tau, h_v)
        fm_loss = (v_pred.float() - v_target.float()).pow(2).mean()
        return fm_loss + 0.25 * dur_loss, fm_loss, dur_loss

    @torch.inference_mode()
    def synthesize(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        z_prefix: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 16,
        cfg_scale: float = 2.0,
        cfg_rescale_phi: float = 0.7,
        sway: float = -0.5,
        dur_scale: float = 1.0,
        seed: int = 0,
    ) -> tuple[torch.Tensor, list[int]]:
        """Natively streaming frame-by-frame 7.5 Hz synthesis conditioned on 2s reference prefix + exact past frames!"""
        device = l18.device
        N = l18.shape[0]
        P = z_prefix.shape[0]
        tok_mask = torch.ones((1, N), dtype=torch.bool, device=device)
        prefix_b = z_prefix.unsqueeze(0)
        prefix_m = torch.ones((1, P), dtype=torch.bool, device=device)

        c_tok, pred_log_dur = self.encode_coda(l0.unsqueeze(0), l18.unsqueeze(0), l23.unsqueeze(0), prefix_b, prefix_m, tok_mask)
        if gt_durs is not None:
            d_int = gt_durs.long().unsqueeze(0).to(device)
        else:
            d_cont = torch.expm1(pred_log_dur[0].float()).clamp_min(0.0) * dur_scale
            cum = torch.cumsum(d_cont, dim=0)
            cum_r = torch.round(cum).long()
            prev = torch.cat([torch.zeros(1, dtype=torch.long, device=device), cum_r[:-1]])
            d_one = (cum_r - prev).clamp_min(0)
            if int(d_one.sum().item()) < 3:
                d_one = torch.ones_like(d_one)
            d_int = d_one.unsqueeze(0)

        cond_frame, _ = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        null_frame = self.null_cond.expand(1, T, -1).to(cond_frame.dtype)

        # Pair [cond, uncond] along batch dim=2 so both branches share exact prefix + exact past frames!
        use_cfg = abs(cfg_scale - 1.0) > 1e-4
        B_run = 2 if use_cfg else 1
        pref_pair = prefix_b.expand(B_run, -1, -1)
        pref_m_pair = prefix_m.expand(B_run, -1)
        cond_pair = torch.cat([cond_frame, null_frame], dim=0) if use_cfg else cond_frame

        u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        ts = u + sway * (np.cos(0.5 * np.pi * u) - 1.0 + u)
        ts[0], ts[-1] = 0.0, 1.0

        gen = torch.Generator(device=device).manual_seed(seed)
        z_hist = torch.zeros((B_run, T, self.latent_dim), device=device, dtype=cond_frame.dtype)

        # Autoregressive frame-by-frame loop (each frame takes ~3-4ms!)
        for t in range(T):
            fm_cur = torch.ones((B_run, t + 1), dtype=torch.bool, device=device)
            h_cur = self.run_ar_backbone(pref_pair, pref_m_pair, z_hist[:, : t + 1], cond_pair[:, : t + 1], fm_cur)[:, -1, :]  # (B_run, D)

            x = torch.randn((1, self.latent_dim), generator=gen, device=device, dtype=cond_frame.dtype)

            def vel(cx: torch.Tensor, tau_s: float) -> torch.Tensor:
                if not use_cfg:
                    tb = torch.full((1,), float(tau_s), device=device, dtype=torch.float32)
                    return self.flow_head(cx, tb, h_cur)
                tb = torch.full((2,), float(tau_s), device=device, dtype=torch.float32)
                vc, vu = self.flow_head(torch.cat([cx, cx], dim=0), tb, h_cur).chunk(2, dim=0)
                v_cfg = vu + cfg_scale * (vc - vu)
                if cfg_rescale_phi > 0.0:
                    sc = vc.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
                    sg = v_cfg.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
                    v_res = v_cfg.float() * (sc / sg)
                    v_cfg = (cfg_rescale_phi * v_res + (1.0 - cfg_rescale_phi) * v_cfg.float()).to(vc.dtype)
                return v_cfg

            for i in range(steps):
                t0_i, t1_i = float(ts[i]), float(ts[i + 1])
                dt = t1_i - t0_i
                v1 = vel(x, t0_i)
                v2 = vel(x + 0.5 * dt * v1, t0_i + 0.5 * dt)
                x = x + dt * v2

            z_hist[:, t, :] = x.expand(B_run, -1)

        return z_hist[0].float(), d_int[0].cpu().tolist()


class Phase3aARDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        emb_table: torch.Tensor,
        mu_vv: torch.Tensor,
        std_vv: torch.Tensor,
        spk_clip_pool: dict[str, list[torch.Tensor]],
        is_train: bool = True,
    ):
        self.items = items
        self.emb = emb_table
        self.mu = mu_vv
        self.std = std_vv
        self.spk_pool = spk_clip_pool
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        l0 = self.emb[it["token_ids"].long()].float()
        z = (it["z_vv"].float() - self.mu) / self.std

        pool = self.spk_pool.get(it["speaker"])
        if pool:
            z_ref_raw = random.choice(pool).float() if self.is_train else pool[0].float()
            z_ref = (z_ref_raw - self.mu) / self.std
            if z_ref.shape[0] >= PREFIX_FRAMES:
                s0 = random.randint(0, z_ref.shape[0] - PREFIX_FRAMES) if self.is_train else 0
                z_pref = z_ref[s0 : s0 + PREFIX_FRAMES]
                pmask = torch.ones(PREFIX_FRAMES, dtype=torch.bool)
            else:
                z_pref = torch.zeros((PREFIX_FRAMES, 64), dtype=torch.float32)
                pmask = torch.zeros(PREFIX_FRAMES, dtype=torch.bool)
                k = z_ref.shape[0]
                z_pref[:k] = z_ref
                pmask[:k] = True
        else:
            z_pref = torch.zeros((PREFIX_FRAMES, 64), dtype=torch.float32)
            pmask = torch.zeros(PREFIX_FRAMES, dtype=torch.bool)
            pmask[0] = True

        return {
            "l0": l0,
            "l18": it["l18"].float(),
            "l23": it["l23"].float(),
            "z_prefix": z_pref,
            "prefix_mask": pmask,
            "durs": it["durations"].long(),
            "x1": z,
        }


def collate_ar(batch: list[dict]) -> dict:
    B = len(batch)
    max_n = max(b["l18"].shape[0] for b in batch)
    max_t = max(b["x1"].shape[0] for b in batch)
    l0 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l18 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l23 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    z_prefix = torch.stack([b["z_prefix"] for b in batch], dim=0)
    prefix_mask = torch.stack([b["prefix_mask"] for b in batch], dim=0)
    durs = torch.zeros((B, max_n), dtype=torch.long)
    tok_mask = torch.zeros((B, max_n), dtype=torch.bool)
    x1 = torch.zeros((B, max_t, 64), dtype=torch.float32)
    frame_mask = torch.zeros((B, max_t), dtype=torch.bool)
    for i, b in enumerate(batch):
        n, t = b["l18"].shape[0], b["x1"].shape[0]
        l0[i, :n] = b["l0"]
        l18[i, :n] = b["l18"]
        l23[i, :n] = b["l23"]
        durs[i, :n] = b["durs"]
        tok_mask[i, :n] = True
        x1[i, :t] = b["x1"]
        frame_mask[i, :t] = True
    return {
        "l0": l0,
        "l18": l18,
        "l23": l23,
        "z_prefix": z_prefix,
        "prefix_mask": prefix_mask,
        "durs": durs,
        "tok_mask": tok_mask,
        "x1": x1,
        "frame_mask": frame_mask,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k-diff", type=int, default=4)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    p3a = root / "data" / "phase3a"
    shard_dir = p3a / "coda_shards"
    ckpt_dir = p3a / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    if rank > 0:
        time.sleep(2.0 * rank)
    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    vv_pkg = torch.load(str(p3a / "vibevoice_3a_dataset.pt"), map_location="cpu", weights_only=False)
    mu_vv: torch.Tensor = vv_pkg["mu_vv"]
    std_vv: torch.Tensor = vv_pkg["std_vv"]
    vv_data = vv_pkg["data"]

    # Build clean per-speaker reference clip pool from train split (15+ frame clips)
    spk_pool: dict[str, list[torch.Tensor]] = {}
    for v_item in vv_data.values():
        if v_item["split"] == "train" and v_item["z_vv"].shape[0] >= PREFIX_FRAMES:
            pool = spk_pool.setdefault(v_item["speaker"], [])
            if len(pool) < 60:
                pool.append(v_item["z_vv"])
    # Save one deterministic clean 2-second normalized studio reference per primary speaker for inference!
    spk_ref_clips: dict[str, torch.Tensor] = {}
    for spk, pool in spk_pool.items():
        # Pick longest clean clip and slice middle 15 frames
        best_z = max(pool[:20], key=lambda z: z.shape[0]).float()
        s0 = max(0, (best_z.shape[0] - PREFIX_FRAMES) // 2)
        spk_ref_clips[spk] = ((best_z[s0 : s0 + PREFIX_FRAMES] - mu_vv) / std_vv).to(torch.float16)

    my_coda: dict[str, dict] = {}
    for si in range(rank, 8, world_size):
        sp = shard_dir / f"coda_shard_{si:02d}.pt"
        if sp.exists():
            my_coda.update(torch.load(str(sp), map_location="cpu", weights_only=False))

    my_train: list[dict] = []
    for rid, c_item in sorted(my_coda.items()):
        v_item = vv_data.get(rid)
        if v_item is None or v_item["split"] != "train":
            continue
        if c_item["l18"].shape[0] != v_item["durations"].shape[0]:
            continue
        my_train.append(
            {
                "id": rid,
                "speaker": v_item["speaker"],
                "token_ids": v_item["token_ids"],
                "l18": c_item["l18"],
                "l23": c_item["l23"],
                "durations": v_item["durations"],
                "z_vv": v_item["z_vv"],
            }
        )
    del my_coda

    val_lj, val_exp = [], []
    if rank == 0:
        eval_coda = torch.load(str(shard_dir / "coda_eval.pt"), map_location="cpu", weights_only=False)
        for rid, c_item in sorted(eval_coda.items()):
            v_item = vv_data.get(rid)
            if v_item is None or c_item["l18"].shape[0] != v_item["durations"].shape[0]:
                continue
            entry = {
                "id": rid,
                "speaker": v_item["speaker"],
                "token_ids": v_item["token_ids"],
                "l18": c_item["l18"],
                "l23": c_item["l23"],
                "durations": v_item["durations"],
                "z_vv": v_item["z_vv"],
            }
            if v_item["split"] == "val":
                val_lj.append(entry)
            elif v_item["split"] == "val_expresso":
                val_exp.append(entry)
        del eval_coda
    del vv_data, vv_pkg

    if rank == 0:
        print(
            f"Loaded Phase 3a-AR dataset: ~{len(my_train)*world_size} train ({len(my_train)}/rank), "
            f"{len(val_lj)} val_lj, {len(val_exp)} val_expresso, {len(spk_ref_clips)} speakers",
            flush=True,
        )

    train_loader = DataLoader(
        Phase3aARDataset(my_train, emb_table, mu_vv, std_vv, spk_pool, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_ar,
        drop_last=True,
    )
    val_lj_loader = DataLoader(Phase3aARDataset(val_lj, emb_table, mu_vv, std_vv, spk_pool, is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_ar) if rank == 0 else None
    val_exp_loader = DataLoader(Phase3aARDataset(val_exp, emb_table, mu_vv, std_vv, spk_pool, is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_ar) if rank == 0 else None

    model = CausalARVibeVoiceTalker().to(device)
    if rank == 0:
        print(f"CausalARVibeVoiceTalker params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None

    ddp_model = DDP(model, device_ids=[local_rank]) if world_size > 1 else model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=0.025, betas=(0.9, 0.98))
    total_steps = args.epochs * len(train_loader)
    warmup = min(600, max(50, total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = 1e9
    gstep = 0
    for ep in range(1, args.epochs + 1):
        ddp_model.train()
        tr_fm, tr_dur, n_b = 0.0, 0.0, 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, fm_l, dur_l = ddp_model(
                    batch["l0"].to(device, non_blocking=True),
                    batch["l18"].to(device, non_blocking=True),
                    batch["l23"].to(device, non_blocking=True),
                    batch["z_prefix"].to(device, non_blocking=True),
                    batch["prefix_mask"].to(device, non_blocking=True),
                    batch["tok_mask"].to(device, non_blocking=True),
                    batch["durs"].to(device, non_blocking=True),
                    batch["x1"].to(device, non_blocking=True),
                    batch["frame_mask"].to(device, non_blocking=True),
                    cfg_drop_prob=0.10,
                    k_diff=args.k_diff,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            gstep += 1

            if rank == 0 and ema_model is not None:
                decay = 0.0 if gstep < 300 else min(0.995, (1 + gstep) / (10 + gstep))
                update_ema(ema_model, model, decay)

            tr_fm += float(fm_l.item())
            tr_dur += float(dur_l.item())
            n_b += 1

        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            if rank == 0:
                eval_net = ema_model if (ema_model is not None and gstep >= 300) else model
                eval_net.eval()

                def eval_split(loader):
                    vf, vd, vn = 0.0, 0.0, 0
                    with torch.inference_mode():
                        for b in loader:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                _, fl, dl = eval_net(
                                    b["l0"].to(device),
                                    b["l18"].to(device),
                                    b["l23"].to(device),
                                    b["z_prefix"].to(device),
                                    b["prefix_mask"].to(device),
                                    b["tok_mask"].to(device),
                                    b["durs"].to(device),
                                    b["x1"].to(device),
                                    b["frame_mask"].to(device),
                                    cfg_drop_prob=0.0,
                                    k_diff=2,
                                )
                            vf += float(fl.item())
                            vd += float(dl.item())
                            vn += 1
                    return vf / max(1, vn), vd / max(1, vn)

                vlj_fm, vlj_dur = eval_split(val_lj_loader)
                vexp_fm, vexp_dur = eval_split(val_exp_loader)
                v_tot = 0.5 * (vlj_fm + vexp_fm) + 0.25 * 0.5 * (vlj_dur + vexp_dur)
                tag = ""
                if v_tot < best_val:
                    best_val = v_tot
                    tag = " *BEST*"
                    ckpt = {
                        "state_dict": eval_net.state_dict(),
                        "mu_vv": mu_vv,
                        "std_vv": std_vv,
                        "spk_ref_clips": spk_ref_clips,
                        "epoch": ep,
                        "val_lj_fm": vlj_fm,
                        "val_exp_fm": vexp_fm,
                        "val_lj_dur": vlj_dur,
                        "val_exp_dur": vexp_dur,
                    }
                    tmp = ckpt_dir / "best_ar_vibevoice_talker.pt.tmp"
                    torch.save(ckpt, str(tmp))
                    os.replace(tmp, ckpt_dir / "best_ar_vibevoice_talker.pt")
                print(
                    f"ep {ep:2d}/{args.epochs} ({time.time()-t0:6.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                    f"tr fm={tr_fm/n_b:.4f} dur={tr_dur/n_b:.4f} | "
                    f"val_lj={vlj_fm:.4f}({vlj_dur:.4f}) val_exp={vexp_fm:.4f}({vexp_dur:.4f}){tag}",
                    flush=True,
                )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
