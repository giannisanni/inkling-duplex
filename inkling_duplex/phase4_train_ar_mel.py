"""Phase 4 Step 3 & 4: Causal Autoregressive 64ms Log-Mel Patch + Cross-Attn + MAR Flow MLP Talker (3-GPU DDP).

Combines EVERY win from Phases 2 & 3 into one modular zero-text latent voice port:
  - Phase-free 100-bin Vocos-24kHz Log-Mel grouped into 6-frame patches (600-d @ 15.625 Hz = 64 ms/step) -> ZERO metallic buzz!
  - Causal AR Transformer + 2.05s Studio Conversational Prefix + Cross-Attn to full Inkling (L0+L18+L23) -> ZERO robotic cadence!
  - 4x MAR flow multiplicity + intra-patch smoothness loss + 0.08 z_prev exposure jitter -> rock-solid long-form speech!
  - Native KV-cached streaming `synthesize_stream(...)` yielding 64ms audio patches for true full-duplex live calls!
  - Two-stage recipe:
      Stage 1 (`--stage 1`): Broad ~45k studio conversational pretrain (Expresso-Conv + Expresso-Read + DailyTalk)
      Stage 2 (`--stage 2 --speaker expresso_ex04 --init-ckpt ...`): Single expressive conversational voice specialist!
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from inkling_duplex.phase4_prep_data import PATCH_FRAMES

MEL_BINS = 100
PATCH_DIM = PATCH_FRAMES * MEL_BINS  # 600-d per 64 ms AR patch!
REF_PATCHES = 32                     # 32 * 64 ms = 2.05 s studio conversational prefix


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def get(self, seq_len: int, dtype: torch.dtype, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:, :, offset : offset + seq_len, :].to(dtype), self.sin[:, :, offset : offset + seq_len, :].to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float = 2.67):
        super().__init__()
        h = int(dim * mult) // 64 * 64
        self.w12 = nn.Linear(dim, 2 * h, bias=False)
        self.w3 = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class CodaBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, N, 3, self.n_heads, self.hd).unbind(2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        amask = mask[:, None, None, :].expand(B, 1, N, N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=amask)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(B, N, D)))
        x = x + self.drop(self.ffn(self.n2(x)))
        return x * mask.unsqueeze(-1).to(x.dtype)


class CausalARBlock(nn.Module):
    """Causal Self-Attention (with optional KV cache for fast streaming!) + optional Cross-Attn to Inkling Coda + SwiGLU."""

    def __init__(self, dim: int, n_heads: int, use_cross_attn: bool = False, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

        self.use_cross = use_cross_attn
        if use_cross_attn:
            self.nc = nn.LayerNorm(dim)
            self.cq = nn.Linear(dim, dim, bias=False)
            self.ckv = nn.Linear(dim, 2 * dim, bias=False)
            self.cproj = nn.Linear(dim, dim, bias=False)

        self.n2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(
        self,
        x: torch.Tensor,
        amask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        coda_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        coda_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.hd).unbind(2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        if amask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=amask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None and T > 1))
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(B, T, D)))

        if self.use_cross and coda_kv is not None:
            ck, cv = coda_kv
            qh = self.cq(self.nc(x)).view(B, T, self.n_heads, self.hd).transpose(1, 2)
            cm = coda_mask[:, None, None, :] if coda_mask is not None else None
            cout = F.scaled_dot_product_attention(qh, ck, cv, attn_mask=cm)
            x = x + self.drop(self.cproj(cout.transpose(1, 2).reshape(B, T, D)))

        x = x + self.drop(self.ffn(self.n2(x)))
        return x, new_cache

    def project_coda_kv(self, c_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = c_tok.shape
        ck, cv = self.ckv(c_tok).view(B, N, 2, self.n_heads, self.hd).unbind(2)
        return ck.transpose(1, 2), cv.transpose(1, 2)


class AdaLNResMLPBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        sh, sc, gate = self.ada(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + sc) + sh
        return x + gate * self.mlp(h)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(1, half - 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class MARMelPatchFlowHead(nn.Module):
    """Per-step 6-layer AdaLN-Zero ResMLP predicting 600-d (6x100 Log-Mel) velocity conditioned on AR state h_t."""

    def __init__(self, patch_dim: int = PATCH_DIM, d_ar: int = 768, d_mlp: int = 1024, n_layers: int = 6):
        super().__init__()
        self.x_in = nn.Linear(patch_dim, d_mlp)
        self.c_in = nn.Linear(d_ar, d_mlp)
        self.t_emb = SinusoidalTimeEmb(d_mlp)
        self.blocks = nn.ModuleList([AdaLNResMLPBlock(d_mlp) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_mlp, elementwise_affine=False)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_mlp, 2 * d_mlp))
        nn.init.zeros_(self.out_ada[-1].weight)
        nn.init.zeros_(self.out_ada[-1].bias)
        self.out_proj = nn.Linear(d_mlp, patch_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, h_ar: torch.Tensor) -> torch.Tensor:
        # x_t: (M, 600), t: (M,), h_ar: (M, d_ar)
        cond = self.c_in(h_ar) + self.t_emb(t)
        h = self.x_in(x_t)
        for blk in self.blocks:
            h = blk(h, cond)
        sh, sc = self.out_ada(cond).chunk(2, dim=-1)
        return self.out_proj(self.out_norm(h) * (1.0 + sc) + sh)


def build_causal_valid_mask(vmask: torch.Tensor) -> torch.Tensor:
    B, S = vmask.shape
    causal = torch.tril(torch.ones((S, S), dtype=torch.bool, device=vmask.device))
    # Allow each query i to attend to valid keys j <= i (plus self so padded queries never get all-False NaN!)
    m = causal.unsqueeze(0) & vmask.unsqueeze(1)
    eye = torch.eye(S, dtype=torch.bool, device=vmask.device).unsqueeze(0)
    return (m | eye).unsqueeze(1)


class CausalARMelPatchTalker(nn.Module):
    """Streaming 15.625 Hz (64 ms/patch) Causal AR + Cross-Attn + MAR Flow Talker on Frozen Inkling (L0+L18+L23)."""

    def __init__(
        self,
        d_ink: int = 2304,
        d_model: int = 768,
        n_coda_layers: int = 4,
        n_ar_layers: int = 8,
        n_heads: int = 12,
        d_mlp: int = 1024,
        n_mlp_layers: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_dim = PATCH_DIM

        # 1. Frozen Inkling Coda Encoder (L0 + L18 + L23 + L23_prev)
        self.ln0 = nn.LayerNorm(d_ink)
        self.ln18 = nn.LayerNorm(d_ink)
        self.ln23 = nn.LayerNorm(d_ink)
        self.ln23p = nn.LayerNorm(d_ink)
        self.coda_in = nn.Linear(4 * d_ink, d_model)
        self.coda_blocks = nn.ModuleList([CodaBlock(d_model, n_heads) for _ in range(n_coda_layers)])
        self.coda_norm = nn.LayerNorm(d_model)
        self.dur_head = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model, 1, kernel_size=1),
        )

        # 2. Local Progress + Audio Patch Projections + Learned CFG Null Tokens
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.audio_in = nn.Sequential(nn.Linear(PATCH_DIM, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.bos_audio = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.prefix_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.speech_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))
        self.null_coda = nn.Parameter(torch.zeros(1, 1, d_model))

        # 3. 8-Layer Causal AR Backbone with Cross-Attention to full Inkling Coda on odd layers (1, 3, 5, 7)
        self.rope = RotaryEmbedding(d_model // n_heads, max_len=2048)
        self.ar_blocks = nn.ModuleList(
            [CausalARBlock(d_model, n_heads, use_cross_attn=(i % 2 == 1)) for i in range(n_ar_layers)]
        )
        self.ar_norm = nn.LayerNorm(d_model)

        # 4. Per-Patch MAR Flow Matching Head (600-d Log-Mel patch)
        self.flow_head = MARMelPatchFlowHead(PATCH_DIM, d_model, d_mlp, n_mlp_layers)

    def encode_coda(
        self, l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor, tok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l23_prev = torch.cat([torch.zeros_like(l23[:, :1]), l23[:, :-1]], dim=1)
        x = torch.cat([self.ln0(l0), self.ln18(l18), self.ln23(l23), self.ln23p(l23_prev)], dim=-1)
        x = self.coda_in(x) * tok_mask.unsqueeze(-1).to(x.dtype)
        cos, sin = self.rope.get(x.shape[1], x.dtype)
        for blk in self.coda_blocks:
            x = blk(x, tok_mask, cos, sin)
        x = self.coda_norm(x) * tok_mask.unsqueeze(-1).to(x.dtype)
        pred_log_dur = self.dur_head(x.transpose(1, 2)).squeeze(1)
        return x, pred_log_dur

    def length_regulate(
        self, c_tok: torch.Tensor, durs: torch.Tensor, tok_mask: torch.Tensor, target_T: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, D = c_tok.shape
        device, dtype = c_tok.device, c_tok.dtype
        exp_list, prog_list, lens = [], [], []
        for b in range(B):
            n_val = int(tok_mask[b].sum().item())
            d_b = durs[b, :n_val].long().clamp_min(0)
            tot = int(d_b.sum().item())
            if tot <= 0:
                d_b = torch.ones_like(d_b)
                tot = int(d_b.sum().item())
            exp_c = torch.repeat_interleave(c_tok[b, :n_val], d_b, dim=0)
            d_list = d_b.tolist()
            p0 = np.empty(tot, dtype=np.float32)
            p1 = np.empty(tot, dtype=np.float32)
            p2 = np.empty(tot, dtype=np.float32)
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
            p3 = np.linspace(0.0, 1.0, tot, dtype=np.float32)
            prog = torch.from_numpy(np.stack([p0, p1, p2, p3], axis=-1)).to(device=device, dtype=dtype)
            exp_list.append(exp_c)
            prog_list.append(prog)
            lens.append(tot)

        T_max = target_T if target_T is not None else max(lens)
        cond_out = torch.zeros((B, T_max, D), device=device, dtype=dtype)
        prog_out = torch.zeros((B, T_max, 4), device=device, dtype=dtype)
        fmask = torch.zeros((B, T_max), device=device, dtype=torch.bool)
        for b in range(B):
            tb = min(lens[b], T_max)
            cond_out[b, :tb] = exp_list[b][:tb]
            prog_out[b, :tb] = prog_list[b][:tb]
            fmask[b, :tb] = True
        cond_out = (cond_out + self.prog_proj(prog_out)) * fmask.unsqueeze(-1).to(dtype)
        return cond_out, fmask

    def forward(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        tok_mask: torch.Tensor,
        durs: torch.Tensor,
        z_prefix: torch.Tensor,
        prefix_mask: torch.Tensor,
        z_speech: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.15,
        prev_noise_std: float = 0.08,
        flow_mult: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = z_speech.shape
        P = z_prefix.shape[1]
        c_tok, pred_log_dur = self.encode_coda(l0, l18, l23, tok_mask)

        # Duration loss in log1p patch space
        tgt_log_dur = torch.log1p(durs.float())
        dur_loss = F.smooth_l1_loss(pred_log_dur[tok_mask].float(), tgt_log_dur[tok_mask].float(), beta=0.25)

        cond_frame, _ = self.length_regulate(c_tok, durs, tok_mask, target_T=T)

        # Sample-level CFG condition dropout (always run torch.where so DDP always tracks null_cond & null_coda!)
        drop = (torch.rand((B,), device=z_speech.device) < cfg_drop_prob)
        drop_f = drop[:, None, None]
        cond_frame = torch.where(drop_f, self.null_cond.expand_as(cond_frame).to(cond_frame.dtype), cond_frame)
        c_cross = torch.where(drop_f, self.null_coda.expand_as(c_tok).to(c_tok.dtype), c_tok)

        # Exposure-bias mitigation: add small Gaussian jitter to z_prev_speech during training!
        z_prev_in = z_speech
        if self.training and prev_noise_std > 0.0:
            z_prev_in = z_speech + torch.randn_like(z_speech) * prev_noise_std

        pref_tok = (self.audio_in(z_prefix) + self.prefix_type) * prefix_mask.unsqueeze(-1).to(z_prefix.dtype)
        if T > 1:
            prev_emb = torch.cat([self.bos_audio.expand(B, 1, -1).to(cond_frame.dtype), self.audio_in(z_prev_in[:, :-1])], dim=1)
        else:
            prev_emb = self.bos_audio.expand(B, 1, -1).to(cond_frame.dtype)
        sp_tok = (prev_emb + cond_frame + self.speech_type) * frame_mask.unsqueeze(-1).to(cond_frame.dtype)

        x = torch.cat([pref_tok, sp_tok], dim=1)
        vmask = torch.cat([prefix_mask, frame_mask], dim=1)
        amask = build_causal_valid_mask(vmask)
        cos, sin = self.rope.get(P + T, x.dtype)

        for blk in self.ar_blocks:
            ckv = blk.project_coda_kv(c_cross) if blk.use_cross else None
            x, _ = blk(x, amask, cos, sin, coda_kv=ckv, coda_mask=tok_mask)
        h_sp = self.ar_norm(x[:, P:, :])

        # Gather valid AR states and run 4x MAR Flow Matching multiplicity!
        h_val = h_sp[frame_mask]       # (M, D)
        x1_val = z_speech[frame_mask]  # (M, 600)
        M = x1_val.shape[0]

        h_rep = h_val.repeat(flow_mult, 1)
        x1_rep = x1_val.repeat(flow_mult, 1)
        # Logit-normal timestep sampling (focuses capacity on mid-trajectory perceptual detail)
        t_rep = torch.sigmoid(torch.randn((M * flow_mult,), device=x1_val.device, dtype=torch.float32))
        x0_rep = torch.randn_like(x1_rep)
        t_col = t_rep.unsqueeze(-1).to(x1_rep.dtype)
        x_t = (1.0 - t_col) * x0_rep + t_col * x1_rep
        v_tgt = x1_rep - x0_rep

        v_pred = self.flow_head(x_t, t_rep, h_rep)
        fm_loss = F.mse_loss(v_pred.float(), v_tgt.float())

        # Intra-patch temporal smoothness auxiliary loss (reconstruct x1_hat = x_t + (1-t)*v_pred -> match mel delta!)
        x1_hat = (x_t.float() + (1.0 - t_rep.unsqueeze(-1)) * v_pred.float()).view(-1, PATCH_FRAMES, MEL_BINS)
        x1_gt = x1_rep.float().view(-1, PATCH_FRAMES, MEL_BINS)
        diff_loss = F.l1_loss(x1_hat[:, 1:] - x1_hat[:, :-1], x1_gt[:, 1:] - x1_gt[:, :-1])

        total = fm_loss + 0.15 * diff_loss + 0.25 * dur_loss
        return total, fm_loss.detach(), dur_loss.detach()

    @torch.inference_mode()
    def synthesize_stream(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        z_prefix: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 14,
        cfg_scale: float = 2.0,
        cfg_rescale_phi: float = 0.7,
        sway: float = -0.5,
        dur_scale: float = 1.0,
        seed: int = 0,
    ):
        """KV-cached streaming generator yielding one 64ms normalized Mel patch (6, 100) per step!"""
        device = l18.device
        N = l18.shape[0]
        tok_mask = torch.ones((1, N), dtype=torch.bool, device=device)
        c_tok, pred_log_dur = self.encode_coda(l0.unsqueeze(0), l18.unsqueeze(0), l23.unsqueeze(0), tok_mask)

        if gt_durs is not None:
            d_int = gt_durs.long().unsqueeze(0).to(device)
        else:
            d_cont = torch.expm1(pred_log_dur[0].float()).clamp_min(0.0) * dur_scale
            cum = torch.cumsum(d_cont, dim=0)
            cum_r = torch.round(cum).long()
            prev = torch.cat([torch.zeros(1, dtype=torch.long, device=device), cum_r[:-1]])
            d_one = (cum_r - prev).clamp_min(0)
            if int(d_one.sum().item()) < 4:
                d_one = torch.ones_like(d_one) * 2
            d_int = d_one.unsqueeze(0)

        cond_frame, _ = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        dtype = cond_frame.dtype
        null_frame = self.null_cond.expand(1, T, -1).to(dtype)

        # Batched [cond, uncond] KV cache! Prefill the 2.05s studio voice prefix ONCE!
        P = z_prefix.shape[0]
        pref_tok = (self.audio_in(z_prefix.unsqueeze(0).to(dtype)) + self.prefix_type).expand(2, -1, -1)
        c_pair = torch.cat([c_tok, self.null_coda.expand_as(c_tok).to(dtype)], dim=0)
        cmask_pair = tok_mask.expand(2, -1)

        coda_kvs = [blk.project_coda_kv(c_pair) if blk.use_cross else None for blk in self.ar_blocks]
        cos_p, sin_p = self.rope.get(P, dtype, offset=0)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.ar_blocks)
        x = pref_tok
        for i, blk in enumerate(self.ar_blocks):
            x, kv_caches[i] = blk(x, None, cos_p, sin_p, coda_kv=coda_kvs[i], coda_mask=cmask_pair, kv_cache=None)

        u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        ts = u + sway * (np.cos(0.5 * np.pi * u) - 1.0 + u)
        ts[0], ts[-1] = 0.0, 1.0

        gen = torch.Generator(device=device).manual_seed(seed)
        prev_emb = self.bos_audio.expand(2, 1, -1).to(dtype)
        use_cfg = abs(cfg_scale - 1.0) > 1e-4

        for step_t in range(T):
            cf = torch.cat([cond_frame[:, step_t : step_t + 1], null_frame[:, step_t : step_t + 1]], dim=0)
            cur_tok = prev_emb + cf + self.speech_type
            cos_1, sin_1 = self.rope.get(1, dtype, offset=P + step_t)
            x = cur_tok
            for i, blk in enumerate(self.ar_blocks):
                x, kv_caches[i] = blk(x, None, cos_1, sin_1, coda_kv=coda_kvs[i], coda_mask=cmask_pair, kv_cache=kv_caches[i])
            h_pair = self.ar_norm(x[:, 0, :])  # (2, D)

            # Fast 14-step sway Midpoint ODE in 600-d Log-Mel patch space
            z = torch.randn((1, PATCH_DIM), generator=gen, device=device, dtype=dtype)

            def vel(cur_z: torch.Tensor, t_val: float) -> torch.Tensor:
                if not use_cfg:
                    return self.flow_head(cur_z, torch.tensor([t_val], device=device), h_pair[:1])
                z2 = cur_z.expand(2, -1)
                t2 = torch.full((2,), t_val, device=device)
                vc, vu = self.flow_head(z2, t2, h_pair).chunk(2, dim=0)
                vg = vu + cfg_scale * (vc - vu)
                if cfg_rescale_phi > 0.0:
                    sc = vc.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
                    sg = vg.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
                    vr = vg.float() * (sc / sg)
                    vg = (cfg_rescale_phi * vr + (1.0 - cfg_rescale_phi) * vg.float()).to(vc.dtype)
                return vg

            for k in range(steps):
                t0_k, t1_k = float(ts[k]), float(ts[k + 1])
                dt = t1_k - t0_k
                v1 = vel(z, t0_k)
                v2 = vel(z + 0.5 * dt * v1, t0_k + 0.5 * dt)
                z = z + dt * v2

            prev_emb = self.audio_in(z).unsqueeze(1).expand(2, 1, -1)
            yield z[0].float().view(PATCH_FRAMES, MEL_BINS)

    @torch.inference_mode()
    def synthesize(self, *args, **kwargs) -> torch.Tensor:
        patches = list(self.synthesize_stream(*args, **kwargs))
        return torch.cat(patches, dim=0)  # (T_mel, 100) normalized


class Phase4MelPatchDataset(Dataset):
    """Rank-sharded studio conversational Mel-patch + Inkling coda dataset (low host RAM!)."""

    def __init__(
        self,
        p4_root: Path,
        emb_table: torch.Tensor,
        mu_mel: torch.Tensor,
        std_mel: torch.Tensor,
        splits: set[str],
        speaker_filter: str | None = None,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.emb = emb_table
        self.mu = mu_mel
        self.std = std_mel
        self.items: list[dict] = []
        self.by_spk_style: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_spk: dict[str, list[int]] = defaultdict(list)

        mel_shards = sorted(glob.glob(str(p4_root / "mel_shards" / "mel_r*.pt")))
        # Shard across DDP ranks for Stage 1 multi-speaker; for Stage 2 single-voice (~10k clips),
        # load only ex04 clips from all shards then slice rank::world_size so RAM stays tiny (~1 GB/rank)!
        load_shards = mel_shards[rank::world_size] if (speaker_filter is None and "train" in splits and world_size > 1) else mel_shards

        for mp in load_shards:
            mname = Path(mp).name
            cp = p4_root / "coda_shards" / f"coda_{mname}"
            if not cp.exists():
                continue
            m_dict = torch.load(mp, map_location="cpu", weights_only=False)
            c_dict = torch.load(str(cp), map_location="cpu", weights_only=False)
            for cid, md in m_dict.items():
                if md["split"] not in splits:
                    continue
                if speaker_filter is not None and md["speaker"] != speaker_filter:
                    continue
                if cid not in c_dict:
                    continue
                cd = c_dict[cid]
                if int(cd["l18"].shape[0]) != int(md["token_ids"].shape[0]):
                    continue
                self.items.append(
                    {
                        "id": cid,
                        "speaker": md["speaker"],
                        "style": md["style"],
                        "token_ids": md["token_ids"],
                        "durations": md["durations"],
                        "mel": md["mel"],
                        "l18": cd["l18"],
                        "l23": cd["l23"],
                    }
                )
            del m_dict, c_dict

        if speaker_filter is not None and "train" in splits and world_size > 1:
            self.items = self.items[rank::world_size]

        for idx, it in enumerate(self.items):
            self.by_spk_style[(it["speaker"], it["style"])].append(idx)
            self.by_spk[it["speaker"]].append(idx)

    def __len__(self) -> int:
        return len(self.items)

    def _sample_prefix(self, idx: int) -> torch.Tensor:
        it = self.items[idx]
        # Prefer another clip from the SAME speaker AND same style (70%) or same speaker any style (30%)!
        pool = self.by_spk_style.get((it["speaker"], it["style"]), [])
        if len(pool) < 2 or random.random() < 0.30:
            pool = self.by_spk.get(it["speaker"], [idx])
        ref_idx = idx
        for _ in range(4):
            cand = pool[random.randrange(len(pool))]
            if cand != idx:
                ref_idx = cand
                break
        m = self.items[ref_idx]["mel"].float()  # (T_mel, 100)
        mn = (m - self.mu) / self.std
        p_all = mn.view(-1, PATCH_DIM)
        n_p = p_all.shape[0]
        if n_p >= REF_PATCHES:
            s = random.randint(0, n_p - REF_PATCHES)
            return p_all[s : s + REF_PATCHES]
        out = torch.zeros((REF_PATCHES, PATCH_DIM), dtype=torch.float32)
        out[:n_p] = p_all
        return out

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        l0 = self.emb[it["token_ids"].long()].float()
        m = (it["mel"].float() - self.mu) / self.std
        z_sp = m.view(-1, PATCH_DIM)
        z_pref = self._sample_prefix(idx)
        return {
            "l0": l0,
            "l18": it["l18"].float(),
            "l23": it["l23"].float(),
            "durs": it["durations"].long(),
            "z_prefix": z_pref,
            "z_speech": z_sp,
        }


def collate_p4(batch: list[dict]) -> dict:
    B = len(batch)
    max_n = max(b["l18"].shape[0] for b in batch)
    max_t = max(b["z_speech"].shape[0] for b in batch)

    l0 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l18 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l23 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    durs = torch.zeros((B, max_n), dtype=torch.long)
    tok_mask = torch.zeros((B, max_n), dtype=torch.bool)
    z_prefix = torch.stack([b["z_prefix"] for b in batch], dim=0)
    prefix_mask = (z_prefix.abs().sum(dim=-1) > 1e-6)
    z_speech = torch.zeros((B, max_t, PATCH_DIM), dtype=torch.float32)
    frame_mask = torch.zeros((B, max_t), dtype=torch.bool)

    for i, b in enumerate(batch):
        n = b["l18"].shape[0]
        t = b["z_speech"].shape[0]
        l0[i, :n] = b["l0"]
        l18[i, :n] = b["l18"]
        l23[i, :n] = b["l23"]
        durs[i, :n] = b["durs"]
        tok_mask[i, :n] = True
        z_speech[i, :t] = b["z_speech"]
        frame_mask[i, :t] = True

    return {
        "l0": l0,
        "l18": l18,
        "l23": l23,
        "durs": durs,
        "tok_mask": tok_mask,
        "z_prefix": z_prefix,
        "prefix_mask": prefix_mask,
        "z_speech": z_speech,
        "frame_mask": frame_mask,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--speaker", type=str, default="expresso_ex04")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda")

    root = Path(__file__).resolve().parent.parent
    p4_root = root / "data" / "phase4"
    ckpt_dir = p4_root / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    stats = torch.load(str(p4_root / "mel_stats.pt"), map_location="cpu", weights_only=False)
    mu_mel = stats["mu_mel"]
    std_mel = stats["std_mel"]
    emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)

    spk_filter = args.speaker if args.stage == 2 else None
    train_ds = Phase4MelPatchDataset(p4_root, emb_table, mu_mel, std_mel, {"train"}, spk_filter, rank=rank, world_size=world_size)
    val_ds = (
        Phase4MelPatchDataset(p4_root, emb_table, mu_mel, std_mel, {"val_ex04_conv", "val_ex04_read"}, "expresso_ex04", rank=0, world_size=1)
        if rank == 0
        else None
    )

    if ddp:
        t_len = torch.tensor([len(train_ds)], device=device)
        dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
        train_ds.samples_cap = int(t_len.item())
        train_ds.items = train_ds.items[: train_ds.samples_cap]
        # Rebuild speaker index after truncation so prefix lookup stays in-bounds!
        train_ds.by_spk_style.clear()
        train_ds.by_spk.clear()
        for idx, it in enumerate(train_ds.items):
            train_ds.by_spk_style[(it["speaker"], it["style"])].append(idx)
            train_ds.by_spk[it["speaker"]].append(idx)

    if rank == 0:
        print(
            f"[Stage {args.stage}] Loaded train={len(train_ds)}/rank (x{world_size} = {len(train_ds)*world_size}), "
            f"val_ex04={len(val_ds)} | speaker_filter={spk_filter}",
            flush=True,
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_p4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_p4) if rank == 0 else None

    model = CausalARMelPatchTalker().to(device)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ic = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ic["state_dict"])
        if rank == 0:
            print(f"Initialized weights from {args.init_ckpt} (prev ep={ic.get('epoch')}, val_fm={ic.get('val_fm'):.4f})", flush=True)

    if rank == 0:
        print(f"CausalARMelPatchTalker params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    if ddp:
        model = DDP(model, device_ids=[local_rank])
    raw_ref = model.module if ddp else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = args.epochs * len(train_loader)
    warmup = max(30, int(0.05 * total_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    out_ckpt = ckpt_dir / ("best_stage1.pt" if args.stage == 1 else "best_ex04_voice.pt")

    best_val = 1e9
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_fm = tr_dur = 0.0
        nb = 0
        for batch in train_loader:
            l0 = batch["l0"].to(device, non_blocking=True)
            l18 = batch["l18"].to(device, non_blocking=True)
            l23 = batch["l23"].to(device, non_blocking=True)
            durs = batch["durs"].to(device, non_blocking=True)
            tm = batch["tok_mask"].to(device, non_blocking=True)
            zp = batch["z_prefix"].to(device, non_blocking=True)
            pm = batch["prefix_mask"].to(device, non_blocking=True)
            zs = batch["z_speech"].to(device, non_blocking=True)
            fm_m = batch["frame_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, fm_l, dur_l = model(l0, l18, l23, tm, durs, zp, pm, zs, fm_m)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            tr_fm += float(fm_l.item())
            tr_dur += float(dur_l.item())
            nb += 1

        if rank == 0 and (ep == 1 or ep % 2 == 0 or ep == args.epochs):
            raw_ref.eval()
            va_fm = va_dur = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in val_loader:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, fm_l, dur_l = raw_ref(
                            batch["l0"].to(device),
                            batch["l18"].to(device),
                            batch["l23"].to(device),
                            batch["tok_mask"].to(device),
                            batch["durs"].to(device),
                            batch["z_prefix"].to(device),
                            batch["prefix_mask"].to(device),
                            batch["z_speech"].to(device),
                            batch["frame_mask"].to(device),
                            cfg_drop_prob=0.0,
                            prev_noise_std=0.0,
                            flow_mult=2,
                        )
                    va_fm += float(fm_l.item())
                    va_dur += float(dur_l.item())
                    vn += 1
            va_fm /= max(1, vn)
            va_dur /= max(1, vn)
            is_best = va_fm < best_val
            print(
                f"S{args.stage} ep {ep:02d}/{args.epochs} ({time.time()-t0:6.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                f"tr fm={tr_fm/max(1,nb):.4f} dur={tr_dur/max(1,nb):.4f} | "
                f"val_ex04 fm={va_fm:.4f} dur={va_dur:.4f}{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_val = va_fm
                tmp = out_ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "state_dict": raw_ref.state_dict(),
                        "mu_mel": mu_mel,
                        "std_mel": std_mel,
                        "spk_refs": stats["spk_refs"],
                        "ex04_style_refs": stats["ex04_style_refs"],
                        "stage": args.stage,
                        "speaker": spk_filter or "multi",
                        "epoch": ep,
                        "val_fm": va_fm,
                        "val_dur": va_dur,
                    },
                    str(tmp),
                )
                os.replace(tmp, out_ckpt)

    if ddp:
        dist.destroy_process_group()
    if rank == 0:
        print(f"DONE Stage {args.stage} in {time.time()-t0:.1f}s | best val_ex04 fm={best_val:.4f} -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
