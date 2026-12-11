"""Track 2b v2: Semantic-Weighted Continuous Rectified Flow Talker on Frozen Inkling (L0 + L18 + L23 + L23_prev) -> Frozen Mimi.

Upgrades over v1:
  1. Target space: lossless factorized 512-d `[s_lat (256-d WavLM semantic), a_lat (256-d acoustic)]`
     with 4:1 semantic-to-acoustic flow loss weighting (`0.8 * sem + 0.2 * aco`).
  2. Conditioning: frozen Inkling `L0[i]` + `L18[i]` + `L23[i]` + `L23[i-1]` (fixing the +1 next-token shift
     in L23 while remaining 100% frozen Inkling internal states, zero external text/G2P!), with per-stream
     LayerNorm + 0.15 dropout + 0.03 feature noise to eliminate CodaEncoder overfitting.
  3. Backbone: 12-layer Hybrid Conv-DiT (depthwise Conv1d k=3 inside AdaLN-Zero DiT FFN for sharp plosives).
  4. Data: full ~12,500 LJSpeech clips (~22.5h, 90.4% token coverage of HELD_OUT_REPLIES), exact same 200 val clips.

2-GPU DDP training:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29524 \
      -m inkling_duplex.phase2b_train_flow_v2
"""

from __future__ import annotations

import argparse
import copy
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

from inkling_duplex.phase2b_train_flow import (
    ConvNeXt1dBlock,
    RoPECaches,
    RoPEEncoderBlock,
    SinusoidalTimestep,
    apply_rope,
    build_safe_attn_mask,
    update_ema,
)


class AdaLNZeroConvDiTBlock(nn.Module):
    """AdaLN-Zero RoPE DiT block with depthwise Conv1d(k=3) inside FFN for sharp local phoneme boundaries."""

    def __init__(self, dim: int, n_heads: int = 8, mlp_mult: int = 4, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        hid = dim * mlp_mult
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(dim, hid)
        self.dwconv = nn.Conv1d(hid, hid, kernel_size=3, padding=1, groups=hid)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hid, dim)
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
        m = valid_mask.unsqueeze(-1).to(x.dtype)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(t_emb).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = (x + gate_msa * self.proj(out)) * m

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        h2 = F.gelu(self.fc1(h2)) * m
        h2 = self.dwconv(h2.transpose(1, 2)).transpose(1, 2) * m
        h2 = self.fc2(self.drop(F.gelu(h2)))
        return (x + gate_mlp * h2) * m


class InklingFlowTalkerV2(nn.Module):
    def __init__(
        self,
        ink_dim: int = 2304,
        mimi_dim: int = 512,
        d_model: int = 512,
        n_dit_layers: int = 12,
        n_heads: int = 8,
    ):
        super().__init__()
        self.mimi_dim = mimi_dim
        self.d_model = d_model

        # 1. Regularized 4-stream Frozen Inkling Encoder (L0, L18, L23, L23_prev)
        self.ln_l0 = nn.LayerNorm(ink_dim)
        self.ln_l18 = nn.LayerNorm(ink_dim)
        self.ln_l23 = nn.LayerNorm(ink_dim)
        self.ln_l23p = nn.LayerNorm(ink_dim)
        self.proj_l0 = nn.Linear(ink_dim, 256)
        self.proj_l18 = nn.Linear(ink_dim, 256)
        self.proj_l23 = nn.Linear(ink_dim, 256)
        self.proj_l23p = nn.Linear(ink_dim, 256)
        self.in_drop = nn.Dropout(0.15)
        self.coda_fuse = nn.Sequential(nn.Linear(1024, d_model), nn.GELU(), nn.LayerNorm(d_model))

        self.coda_convs = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=3, dropout=0.15) for _ in range(4)])
        self.coda_attn = nn.ModuleList([RoPEEncoderBlock(d_model, n_heads=n_heads, dropout=0.15) for _ in range(2)])

        # 2. Duration Predictor (12.5 Hz)
        self.dur_blocks = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=2, dropout=0.15) for _ in range(4)])
        self.dur_head = nn.Linear(d_model, 1)

        # 3. Frame Progress + Null CFG Conditioning
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))

        # 4. 12-Layer Hybrid Conv-DiT Rectified Flow Backbone
        self.time_emb = SinusoidalTimestep(d_model)
        self.dit_stem = nn.Conv1d(mimi_dim + d_model, d_model, kernel_size=3, padding=1)
        self.dit_blocks = nn.ModuleList([AdaLNZeroConvDiTBlock(d_model, n_heads=n_heads, dropout=0.05) for _ in range(n_dit_layers)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.final_proj = nn.Linear(d_model, mimi_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

        self.rope = RoPECaches(d_model // n_heads, max_len=1024)

    def encode_coda(
        self, l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor, tok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = l18.shape
        l23_prev = torch.cat([torch.zeros_like(l23[:, :1]), l23[:, :-1]], dim=1)

        h0 = self.ln_l0(l0)
        h18 = self.ln_l18(l18)
        h23 = self.ln_l23(l23)
        h23p = self.ln_l23p(l23_prev)
        if self.training:
            h0 = h0 + 0.03 * torch.randn_like(h0)
            h18 = h18 + 0.03 * torch.randn_like(h18)
            h23 = h23 + 0.03 * torch.randn_like(h23)
            h23p = h23p + 0.03 * torch.randn_like(h23p)

        x = torch.cat(
            [
                self.in_drop(self.proj_l0(h0)),
                self.in_drop(self.proj_l18(h18)),
                self.in_drop(self.proj_l23(h23)),
                self.in_drop(self.proj_l23p(h23p)),
            ],
            dim=-1,
        )
        x = self.coda_fuse(x) * tok_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.coda_convs:
            x = blk(x, tok_mask)
        attn_m = build_safe_attn_mask(tok_mask)
        cos, sin = self.rope.get(N, x.dtype)
        for blk in self.coda_attn:
            x = blk(x, attn_m, tok_mask, cos, sin)

        h_d = x
        for blk in self.dur_blocks:
            h_d = blk(h_d, tok_mask)
        pred_log_dur = self.dur_head(h_d).squeeze(-1)
        return x, pred_log_dur

    def length_regulate(
        self, c_tok: torch.Tensor, durs: torch.Tensor, tok_mask: torch.Tensor, target_T: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = c_tok.shape
        device = c_tok.device
        dtype = c_tok.dtype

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
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        tok_mask: torch.Tensor,
        gt_durs: torch.Tensor,
        x1: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x1.shape
        c_tok, pred_log_dur = self.encode_coda(l0, l18, l23, tok_mask)
        gt_log_dur = torch.log1p(gt_durs.float())
        dur_err = F.smooth_l1_loss(pred_log_dur.float(), gt_log_dur, reduction="none")
        dur_loss = (dur_err * tok_mask.float()).sum() / tok_mask.float().sum().clamp_min(1.0)

        cond_frame, _ = self.length_regulate(c_tok, gt_durs, tok_mask, target_T=T)
        if cfg_drop_prob > 0.0:
            drop = (torch.rand(B, device=x1.device) < cfg_drop_prob)[:, None, None]
            null = self.null_cond.expand(B, T, -1).to(cond_frame.dtype)
            cond_frame = torch.where(drop, null, cond_frame) * frame_mask.unsqueeze(-1).to(cond_frame.dtype)

        t = torch.sigmoid(torch.randn(B, device=x1.device, dtype=torch.float32))
        z0 = torch.randn_like(x1)
        t_view = t.to(x1.dtype)[:, None, None]
        x_t = (1.0 - t_view) * z0 + t_view * x1
        v_target = x1 - z0

        v_pred = self.predict_velocity(x_t, t, cond_frame, frame_mask)
        diff2 = (v_pred.float() - v_target.float()).pow(2)
        f_denom = frame_mask.float().sum().clamp_min(1.0)
        sem_loss = (diff2[..., :256].mean(dim=-1) * frame_mask.float()).sum() / f_denom
        aco_loss = (diff2[..., 256:].mean(dim=-1) * frame_mask.float()).sum() / f_denom
        # 4:1 semantic-to-acoustic weighting (80% phonetic intelligibility, 20% timbre/acoustics)
        fm_loss = 0.8 * sem_loss + 0.2 * aco_loss
        total = fm_loss + 0.25 * dur_loss
        return total, sem_loss, aco_loss, dur_loss

    @torch.inference_mode()
    def synthesize(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 24,
        cfg_scale: float = 2.0,
        dur_scale: float = 1.0,
        seed: int = 0,
    ) -> tuple[torch.Tensor, list[int]]:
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
                d_one = torch.ones_like(d_one)
            d_int = d_one.unsqueeze(0)

        cond_frame, fmask = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        null_frame = self.null_cond.expand(1, T, -1).to(cond_frame.dtype)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, T, self.mimi_dim), generator=gen, device=device, dtype=cond_frame.dtype)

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


class Phase2bV2Dataset(Dataset):
    def __init__(self, items: list[dict], emb_table: torch.Tensor, mu_sa: torch.Tensor, std_sa: torch.Tensor):
        self.items = items
        self.emb = emb_table
        self.mu = mu_sa
        self.std = std_sa

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        l0 = self.emb[it["token_ids"].long()].float()
        z = (it["z_sa"].float() - self.mu) / self.std
        return {
            "l0": l0,
            "l18": it["l18"].float(),
            "l23": it["l23"].float(),
            "durs": it["durations"].long(),
            "x1": z,
        }


def collate_v2(batch: list[dict]) -> dict:
    B = len(batch)
    max_n = max(b["l18"].shape[0] for b in batch)
    max_t = max(b["x1"].shape[0] for b in batch)
    l0 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l18 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l23 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    durs = torch.zeros((B, max_n), dtype=torch.long)
    tok_mask = torch.zeros((B, max_n), dtype=torch.bool)
    x1 = torch.zeros((B, max_t, 512), dtype=torch.float32)
    frame_mask = torch.zeros((B, max_t), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["l18"].shape[0]
        t = b["x1"].shape[0]
        l0[i, :n] = b["l0"]
        l18[i, :n] = b["l18"]
        l23[i, :n] = b["l23"]
        durs[i, :n] = b["durs"]
        tok_mask[i, :n] = True
        x1[i, :t] = b["x1"]
        frame_mask[i, :t] = True
    return {"l0": l0, "l18": l18, "l23": l23, "durs": durs, "tok_mask": tok_mask, "x1": x1, "frame_mask": frame_mask}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=130)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-layers", type=int, default=12)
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

    # Stagger CPU load slightly by rank to keep peak host RAM minimal
    if rank > 0:
        time.sleep(2.5 * rank)
    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    mimi_pkg = torch.load(str(p2b / "mimi_dataset_v2.pt"), map_location="cpu", weights_only=False)
    coda_data = torch.load(str(p2b / "inkling_coda_v2.pt"), map_location="cpu", weights_only=False)
    mu_sa: torch.Tensor = mimi_pkg["mu_sa"]
    std_sa: torch.Tensor = mimi_pkg["std_sa"]

    train_all, val_all = [], []
    for rid, m_item in sorted(mimi_pkg["data"].items()):
        if rid not in coda_data:
            continue
        c_item = coda_data[rid]
        if c_item["l18"].shape[0] != m_item["durations"].shape[0]:
            continue
        entry = {
            "id": rid,
            "token_ids": m_item["token_ids"],
            "l18": c_item["l18"],
            "l23": c_item["l23"],
            "durations": m_item["durations"],
            "z_sa": m_item["z_sa"],
        }
        if m_item["split"] == "train":
            train_all.append(entry)
        elif m_item["split"] == "val":
            val_all.append(entry)

    del mimi_pkg, coda_data
    my_train = train_all[rank::world_size]
    if rank == 0:
        print(
            f"Loaded Phase 2b v2 dataset: {len(train_all)} train ({len(my_train)}/rank), {len(val_all)} val "
            f"| world_size={world_size} bs={args.batch_size}/gpu",
            flush=True,
        )

    train_ds = Phase2bV2Dataset(my_train, emb_table, mu_sa, std_sa)
    val_ds = Phase2bV2Dataset(val_all, emb_table, mu_sa, std_sa)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_v2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_v2)

    model = InklingFlowTalkerV2(d_model=args.d_model, n_dit_layers=args.n_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"InklingFlowTalkerV2 params: {n_params/1e6:.2f}M", flush=True)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None

    ddp_model = DDP(model, device_ids=[local_rank]) if world_size > 1 else model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.98))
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
        tr_sem, tr_aco, tr_dur, n_b = 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            l0 = batch["l0"].to(device, non_blocking=True)
            l18 = batch["l18"].to(device, non_blocking=True)
            l23 = batch["l23"].to(device, non_blocking=True)
            durs = batch["durs"].to(device, non_blocking=True)
            tmask = batch["tok_mask"].to(device, non_blocking=True)
            x1 = batch["x1"].to(device, non_blocking=True)
            fmask = batch["frame_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, sem_l, aco_l, dur_l = ddp_model(l0, l18, l23, tmask, durs, x1, fmask, cfg_drop_prob=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            gstep += 1

            if rank == 0 and ema_model is not None:
                decay = 0.0 if gstep < 300 else min(0.995, (1 + gstep) / (10 + gstep))
                update_ema(ema_model, model, decay)

            tr_sem += float(sem_l.item())
            tr_aco += float(aco_l.item())
            tr_dur += float(dur_l.item())
            n_b += 1

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            if rank == 0:
                eval_net = ema_model if (ema_model is not None and gstep >= 300) else model
                eval_net.eval()
                v_sem, v_aco, v_dur, vn = 0.0, 0.0, 0.0, 0
                with torch.inference_mode():
                    for batch in val_loader:
                        l0 = batch["l0"].to(device)
                        l18 = batch["l18"].to(device)
                        l23 = batch["l23"].to(device)
                        durs = batch["durs"].to(device)
                        tmask = batch["tok_mask"].to(device)
                        x1 = batch["x1"].to(device)
                        fmask = batch["frame_mask"].to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, sl, al, dl = eval_net(l0, l18, l23, tmask, durs, x1, fmask, cfg_drop_prob=0.0)
                        v_sem += float(sl.item())
                        v_aco += float(al.item())
                        v_dur += float(dl.item())
                        vn += 1
                v_sem /= max(1, vn)
                v_aco /= max(1, vn)
                v_dur /= max(1, vn)
                v_tot = 0.8 * v_sem + 0.2 * v_aco + 0.25 * v_dur
                tag = ""
                if v_tot < best_val:
                    best_val = v_tot
                    tag = " *BEST*"
                    ckpt = {
                        "state_dict": eval_net.state_dict(),
                        "raw_state_dict": model.state_dict(),
                        "mu_sa": mu_sa,
                        "std_sa": std_sa,
                        "config": {"d_model": args.d_model, "n_dit_layers": args.n_layers},
                        "epoch": ep,
                        "val_sem": v_sem,
                        "val_aco": v_aco,
                        "val_dur": v_dur,
                    }
                    tmp = ckpt_dir / "best_flow_talker_v2.pt.tmp"
                    torch.save(ckpt, str(tmp))
                    os.replace(tmp, ckpt_dir / "best_flow_talker_v2.pt")
                print(
                    f"ep {ep:3d}/{args.epochs} ({time.time()-t0:6.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                    f"tr sem={tr_sem/n_b:.4f} aco={tr_aco/n_b:.4f} dur={tr_dur/n_b:.4f} | "
                    f"val sem={v_sem:.4f} aco={v_aco:.4f} dur={v_dur:.4f}{tag}",
                    flush=True,
                )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
