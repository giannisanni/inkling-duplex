"""Track 2b: Direct Continuous Rectified Flow Matching Talker on Frozen Inkling 2 Mini Coda -> Frozen Mimi Decoder.

Architecture (`InklingFlowTalker`, ~36M params):
  - Input: ONLY frozen Inkling 2 Mini L18 + L23 coda states (2304-d each -> LayerNorm -> 4608 -> 512)
  - CodaEncoder: 4x ConvNeXt(k=5) + 2x RoPE Transformer
  - DurationPredictor: 4x Conv1d(k=5) predicting log(d_i + 1) @ 12.5 Hz
  - LengthRegulator: expands token conditioning + 4-d intra-token & utterance progress features
  - Flow DiT: 10-layer AdaLN-Zero RoPE Transformer predicting continuous velocity v(x_t, t, cond)
    for normalized 512-d continuous pre-RVQ kyutai/mimi latents (zero discrete RVQ collapse!)

2-GPU DDP training:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29522 \
      -m inkling_duplex.phase2b_train_flow
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset


def build_safe_attn_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Build bool SDPA mask (B, 1, T, T) where padded keys are masked AND diagonal is always True (zero BF16 NaN risk)."""
    B, T = valid_mask.shape
    mask = valid_mask[:, None, None, :].expand(B, 1, T, T).clone()
    eye = torch.eye(T, dtype=torch.bool, device=valid_mask.device)[None, None, :, :]
    return mask | eye


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh), cos/sin: (1, 1, T, Dh//2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class RoPECaches(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 1024, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def get(self, T: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:, :, :T, :].to(dtype), self.sin[:, :, :T, :].to(dtype)


class ConvNeXt1dBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, mult: int = 3, dropout: float = 0.1):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), mask: (B, T) bool
        m = mask.unsqueeze(-1).to(x.dtype)
        h = self.dwconv((x * m).transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return (x + h) * m


class RoPEEncoderBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, mlp_mult: int = 4, dropout: float = 0.1):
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
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class AdaLNZeroDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, mlp_mult: int = 4, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_mult, dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(t_emb).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + gate_msa * self.proj(out)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(h2)
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class SinusoidalTimestep(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.half = 128
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        freqs = torch.exp(-math.log(10000.0) * torch.arange(self.half, device=t.device, dtype=torch.float32) / self.half)
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class InklingFlowTalker(nn.Module):
    def __init__(
        self,
        ink_dim: int = 2304,
        mimi_dim: int = 512,
        d_model: int = 512,
        n_dit_layers: int = 10,
        n_heads: int = 8,
    ):
        super().__init__()
        self.mimi_dim = mimi_dim
        self.d_model = d_model

        # 1. Frozen Inkling L18 + L23 Coda Encoder
        self.ln_l18 = nn.LayerNorm(ink_dim)
        self.ln_l23 = nn.LayerNorm(ink_dim)
        self.coda_in = nn.Sequential(nn.Linear(ink_dim * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.coda_convs = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=3) for _ in range(4)])
        self.coda_attn = nn.ModuleList([RoPEEncoderBlock(d_model, n_heads=n_heads) for _ in range(2)])

        # 2. Token Duration Predictor (predicts log(d_i + 1) @ 12.5 Hz)
        self.dur_blocks = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=2, dropout=0.1) for _ in range(4)])
        self.dur_head = nn.Linear(d_model, 1)

        # 3. Frame Progress Projection + Null CFG Conditioning
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))

        # 4. Continuous Rectified Flow AdaLN-Zero DiT
        self.time_emb = SinusoidalTimestep(d_model)
        self.dit_stem = nn.Conv1d(mimi_dim + d_model, d_model, kernel_size=3, padding=1)
        self.dit_blocks = nn.ModuleList([AdaLNZeroDiTBlock(d_model, n_heads=n_heads) for _ in range(n_dit_layers)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.final_proj = nn.Linear(d_model, mimi_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

        self.rope = RoPECaches(d_model // n_heads, max_len=1024)

    def encode_coda(self, l18: torch.Tensor, l23: torch.Tensor, tok_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = l18.shape
        x = torch.cat([self.ln_l18(l18), self.ln_l23(l23)], dim=-1)
        x = self.coda_in(x) * tok_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.coda_convs:
            x = blk(x, tok_mask)
        attn_m = build_safe_attn_mask(tok_mask)
        cos, sin = self.rope.get(N, x.dtype)
        for blk in self.coda_attn:
            x = blk(x, attn_m, tok_mask, cos, sin)

        h_d = x
        for blk in self.dur_blocks:
            h_d = blk(h_d, tok_mask)
        pred_log_dur = self.dur_head(h_d).squeeze(-1)  # (B, N)
        return x, pred_log_dur

    def length_regulate(
        self, c_tok: torch.Tensor, durs: torch.Tensor, tok_mask: torch.Tensor, target_T: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand token states `c_tok` (B, N, D) by integer `durs` (B, N) -> `(cond_frame, frame_mask)`."""
        B, N, D = c_tok.shape
        device = c_tok.device
        dtype = c_tok.dtype

        expanded_list = []
        prog_list = []
        lens = []
        for b in range(B):
            n_valid = int(tok_mask[b].sum().item())
            d_b = durs[b, :n_valid].long().clamp_min(0)
            total_f = int(d_b.sum().item())
            if total_f == 0:
                d_b = torch.ones_like(d_b)
                total_f = int(d_b.sum().item())
            exp_c = torch.repeat_interleave(c_tok[b, :n_valid], d_b, dim=0)  # (T_b, D)

            # Build 4-d intra-token & global progress features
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

    def predict_velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, cond_frame: torch.Tensor, frame_mask: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x_t.shape
        m = frame_mask.unsqueeze(-1).to(x_t.dtype)
        inp = torch.cat([x_t, cond_frame], dim=-1) * m
        h = self.dit_stem(inp.transpose(1, 2)).transpose(1, 2) * m
        t_emb = self.time_emb(t)
        attn_m = build_safe_attn_mask(frame_mask)
        cos, sin = self.rope.get(T, h.dtype)
        for blk in self.dit_blocks:
            h = blk(h, t_emb, attn_m, frame_mask, cos, sin)
        shift, scale = self.final_ada(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.final_proj(h) * m

    def forward(
        self,
        l18: torch.Tensor,
        l23: torch.Tensor,
        tok_mask: torch.Tensor,
        gt_durs: torch.Tensor,
        x1: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_train(l18, l23, tok_mask, gt_durs, x1, frame_mask, cfg_drop_prob=cfg_drop_prob)

    def forward_train(
        self,
        l18: torch.Tensor,
        l23: torch.Tensor,
        tok_mask: torch.Tensor,
        gt_durs: torch.Tensor,
        x1: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x1.shape
        c_tok, pred_log_dur = self.encode_coda(l18, l23, tok_mask)
        gt_log_dur = torch.log1p(gt_durs.float())
        dur_err = F.smooth_l1_loss(pred_log_dur.float(), gt_log_dur, reduction="none")
        dur_loss = (dur_err * tok_mask.float()).sum() / tok_mask.float().sum().clamp_min(1.0)

        cond_frame, _ = self.length_regulate(c_tok, gt_durs, tok_mask, target_T=T)
        if cfg_drop_prob > 0.0:
            drop = (torch.rand(B, device=x1.device) < cfg_drop_prob)[:, None, None]
            null = self.null_cond.expand(B, T, -1).to(cond_frame.dtype)
            cond_frame = torch.where(drop, null, cond_frame) * frame_mask.unsqueeze(-1).to(cond_frame.dtype)

        # Logit-normal timestep sampling (SD3 / F5-TTS)
        t = torch.sigmoid(torch.randn(B, device=x1.device, dtype=torch.float32))
        z0 = torch.randn_like(x1)
        t_view = t.to(x1.dtype)[:, None, None]
        x_t = (1.0 - t_view) * z0 + t_view * x1
        v_target = x1 - z0

        v_pred = self.predict_velocity(x_t, t, cond_frame, frame_mask)
        fm_err = (v_pred.float() - v_target.float()).pow(2).mean(dim=-1)
        fm_loss = (fm_err * frame_mask.float()).sum() / frame_mask.float().sum().clamp_min(1.0)
        total = fm_loss + 0.25 * dur_loss
        return total, fm_loss, dur_loss

    @torch.inference_mode()
    def synthesize(
        self,
        l18: torch.Tensor,
        l23: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 24,
        cfg_scale: float = 2.0,
        dur_scale: float = 1.0,
        seed: int = 0,
    ) -> tuple[torch.Tensor, list[int]]:
        """Synthesize normalized 512-d continuous Mimi latents `(T, 512)` from single utterance Inkling coda states."""
        device = l18.device
        N = l18.shape[0]
        tok_mask = torch.ones((1, N), dtype=torch.bool, device=device)
        c_tok, pred_log_dur = self.encode_coda(l18.unsqueeze(0), l23.unsqueeze(0), tok_mask)

        if gt_durs is not None:
            d_int = gt_durs.long().unsqueeze(0).to(device)
        else:
            d_cont = torch.expm1(pred_log_dur[0].float()).clamp_min(0.0) * dur_scale
            # Cumulative-sum rounding preserves exact subword fractional totals!
            cum = torch.cumsum(d_cont, dim=0)
            cum_r = torch.round(cum).long()
            prev = torch.cat([torch.zeros(1, dtype=torch.long, device=device), cum_r[:-1]])
            d_one = (cum_r - prev).clamp_min(0)
            if int(d_one.sum().item()) < 4:
                d_one = torch.ones_like(d_one)
            d_int = d_one.unsqueeze(0)

        cond_frame, fmask = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        null_frame = self.null_cond.expand(1, T, -1).to(cond_frame.dtype)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, T, self.mimi_dim), generator=gen, device=device, dtype=cond_frame.dtype)

        # 24-step Midpoint (RK2) ODE integration from t=0 -> t=1
        dt = 1.0 / float(steps)
        cond_pair = torch.cat([cond_frame, null_frame], dim=0)
        fmask_pair = torch.cat([fmask, fmask], dim=0)

        def vel_cfg(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
            if abs(cfg_scale - 1.0) < 1e-4:
                t_b = torch.full((1,), t_scalar, device=device, dtype=torch.float32)
                return self.predict_velocity(cur_x, t_b, cond_frame, fmask)
            x_pair = torch.cat([cur_x, cur_x], dim=0)
            t_b = torch.full((2,), t_scalar, device=device, dtype=torch.float32)
            v_c, v_u = self.predict_velocity(x_pair, t_b, cond_pair, fmask_pair).chunk(2, dim=0)
            return v_u + cfg_scale * (v_c - v_u)

        for i in range(steps):
            t0 = i * dt
            v1 = vel_cfg(x, t0)
            x_mid = x + 0.5 * dt * v1
            v2 = vel_cfg(x_mid, t0 + 0.5 * dt)
            x = x + dt * v2

        return x[0].float(), d_int[0].cpu().tolist()


class Phase2bDataset(Dataset):
    def __init__(self, items: list[dict], mu_mimi: torch.Tensor, std_mimi: torch.Tensor):
        self.items = items
        self.mu = mu_mimi
        self.std = std_mimi

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        z = (it["z_mimi"].float() - self.mu) / self.std
        return {
            "l18": it["l18"].float(),
            "l23": it["l23"].float(),
            "durs": it["durations"].long(),
            "x1": z,
        }


def collate_fn(batch: list[dict]) -> dict:
    B = len(batch)
    max_n = max(b["l18"].shape[0] for b in batch)
    max_t = max(b["x1"].shape[0] for b in batch)
    l18 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l23 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    durs = torch.zeros((B, max_n), dtype=torch.long)
    tok_mask = torch.zeros((B, max_n), dtype=torch.bool)
    x1 = torch.zeros((B, max_t, 512), dtype=torch.float32)
    frame_mask = torch.zeros((B, max_t), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["l18"].shape[0]
        t = b["x1"].shape[0]
        l18[i, :n] = b["l18"]
        l23[i, :n] = b["l23"]
        durs[i, :n] = b["durs"]
        tok_mask[i, :n] = True
        x1[i, :t] = b["x1"]
        frame_mask[i, :t] = True
    return {"l18": l18, "l23": l23, "durs": durs, "tok_mask": tok_mask, "x1": x1, "frame_mask": frame_mask}


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=512)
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
    ckpt_dir = p2b / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    mimi_pkg = torch.load(str(p2b / "mimi_dataset.pt"), map_location="cpu", weights_only=False)
    coda_data = torch.load(str(p2b / "inkling_coda.pt"), map_location="cpu", weights_only=False)
    mu_mimi: torch.Tensor = mimi_pkg["mu_mimi"]
    std_mimi: torch.Tensor = mimi_pkg["std_mimi"]

    # Rank-shard train items immediately to keep host RAM low!
    train_all, val_all = [], []
    for rid, m_item in sorted(mimi_pkg["data"].items()):
        if rid not in coda_data:
            continue
        c_item = coda_data[rid]
        if c_item["l18"].shape[0] != m_item["durations"].shape[0]:
            continue
        entry = {
            "id": rid,
            "l18": c_item["l18"],
            "l23": c_item["l23"],
            "durations": m_item["durations"],
            "z_mimi": m_item["z_mimi"],
        }
        if m_item["split"] == "train":
            train_all.append(entry)
        elif m_item["split"] == "val":
            val_all.append(entry)

    del mimi_pkg, coda_data
    my_train = train_all[rank::world_size]
    if rank == 0:
        print(
            f"Loaded Phase 2b dataset: {len(train_all)} train ({len(my_train)}/rank), {len(val_all)} val "
            f"| world_size={world_size} bs={args.batch_size}/gpu",
            flush=True,
        )

    train_ds = Phase2bDataset(my_train, mu_mimi, std_mimi)
    val_ds = Phase2bDataset(val_all, mu_mimi, std_mimi)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = InklingFlowTalker(d_model=args.d_model, n_dit_layers=args.n_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"InklingFlowTalker params: {n_params/1e6:.2f}M", flush=True)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None

    ddp_model = DDP(model, device_ids=[local_rank]) if world_size > 1 else model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = args.epochs * len(train_loader)
    warmup = min(500, max(50, total_steps // 20))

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
            l18 = batch["l18"].to(device, non_blocking=True)
            l23 = batch["l23"].to(device, non_blocking=True)
            durs = batch["durs"].to(device, non_blocking=True)
            tmask = batch["tok_mask"].to(device, non_blocking=True)
            x1 = batch["x1"].to(device, non_blocking=True)
            fmask = batch["frame_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, fm_l, dur_l = ddp_model(l18, l23, tmask, durs, x1, fmask, cfg_drop_prob=0.10)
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

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            if rank == 0:
                eval_net = ema_model if (ema_model is not None and gstep >= 300) else model
                eval_net.eval()
                v_fm, v_dur, vn = 0.0, 0.0, 0
                with torch.inference_mode():
                    for batch in val_loader:
                        l18 = batch["l18"].to(device)
                        l23 = batch["l23"].to(device)
                        durs = batch["durs"].to(device)
                        tmask = batch["tok_mask"].to(device)
                        x1 = batch["x1"].to(device)
                        fmask = batch["frame_mask"].to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, fl, dl = eval_net.forward_train(l18, l23, tmask, durs, x1, fmask, cfg_drop_prob=0.0)
                        v_fm += float(fl.item())
                        v_dur += float(dl.item())
                        vn += 1
                v_fm /= max(1, vn)
                v_dur /= max(1, vn)
                v_tot = v_fm + 0.25 * v_dur
                tag = ""
                if v_tot < best_val:
                    best_val = v_tot
                    tag = " *BEST*"
                    ckpt = {
                        "state_dict": eval_net.state_dict(),
                        "raw_state_dict": model.state_dict(),
                        "mu_mimi": mu_mimi,
                        "std_mimi": std_mimi,
                        "config": {"d_model": args.d_model, "n_layers": args.n_layers},
                        "epoch": ep,
                        "val_fm": v_fm,
                        "val_dur": v_dur,
                    }
                    tmp = ckpt_dir / "best_flow_talker.pt.tmp"
                    torch.save(ckpt, str(tmp))
                    os.replace(tmp, ckpt_dir / "best_flow_talker.pt")
                print(
                    f"ep {ep:3d}/{args.epochs} ({time.time()-t0:6.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                    f"tr fm={tr_fm/n_b:.4f} dur={tr_dur/n_b:.4f} | val fm={v_fm:.4f} dur={v_dur:.4f}{tag}",
                    flush=True,
                )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
