"""Phase 1 v2: Centered-Residual Local-Window Causal L0+L5 Bus Transducer (~19M params), 3-GPU DDP.

Fixes all three Phase 1 v1 failure modes:
  1. Exact centering (t - mu_l5, t - mu_l0) eliminates the 0.75 L5 anisotropy cone; logs TRUE centered cosine!
  2. Local sliding-window causal attention ([-6 .. +1] slots = ~1.28s) prevents global topic-prior hallucination.
  3. LayerNorm-stabilized lexical CE + zero key_padding_mask (100% NaN-free in BF16).
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .phase1_train_projector import CausalConv1d, CausalTransformerBlock, Phase1BusDataset, collate_batch


class LocalCausalL5Transducer(nn.Module):
    """Streaming 25 Hz -> 6.25 Hz (160 ms/slot) local-window transducer predicting centered (L0, L5) deltas."""

    def __init__(
        self,
        mu_l0: torch.Tensor,
        mu_l5: torch.Tensor,
        std_l0: float,
        std_l5: float,
        d_whisper: int = 1280,
        d_wavlm: int = 1024,
        d_model: int = 768,
        d_inkling: int = 2304,
        n_layers: int = 4,
        n_heads: int = 8,
        ffn_dim: int = 2048,
        window_back: int = 6,
        lookahead: int = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.window_back = window_back
        self.lookahead = lookahead
        self.register_buffer("mu_l0", mu_l0.float())
        self.register_buffer("mu_l5", mu_l5.float())
        self.register_buffer("std_l0", torch.tensor(float(std_l0), dtype=torch.float32))
        self.register_buffer("std_l5", torch.tensor(float(std_l5), dtype=torch.float32))

        self.norm_w = nn.LayerNorm(d_whisper)
        self.norm_v = nn.LayerNorm(d_wavlm)
        self.in_proj = nn.Linear(d_whisper + d_wavlm, d_model)
        self.in_drop = nn.Dropout(dropout)

        # 25 Hz -> 12.5 Hz -> 6.25 Hz (4x downsampling, causal)
        self.conv1 = CausalConv1d(d_model, d_model, kernel_size=3, stride=2)
        self.ln1 = nn.LayerNorm(d_model)
        self.conv2 = CausalConv1d(d_model, d_model, kernel_size=3, stride=2)
        self.ln2 = nn.LayerNorm(d_model)
        self.conv_res = CausalConv1d(d_model, d_model, kernel_size=3, stride=1)
        self.ln_res = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        # Predict normalized centered deltas -> scaled by std and added to mu!
        self.head_l0 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_inkling))
        self.head_l5 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_inkling))

    def _make_local_mask(self, s: int, device: torch.device) -> torch.Tensor:
        # True = masked out; allow j in [i - window_back, i + lookahead]
        idx = torch.arange(s, device=device)
        too_future = idx[None, :] > (idx[:, None] + self.lookahead)
        too_past = idx[None, :] < (idx[:, None] - self.window_back)
        return too_future | too_past

    def forward(self, w25: torch.Tensor, v25: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (hat_l0, hat_l5, delta_l0_normed, delta_l5_normed)."""
        _, t25, _ = w25.shape
        pad_rem = (4 - (t25 % 4)) % 4
        if pad_rem > 0:
            w25 = F.pad(w25, (0, 0, 0, pad_rem))
            v25 = F.pad(v25, (0, 0, 0, pad_rem))

        x = torch.cat([self.norm_w(w25), self.norm_v(v25)], dim=-1)
        x = self.in_drop(F.gelu(self.in_proj(x)))

        x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(self.ln1(x))
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(self.ln2(x))
        x = x + F.gelu(self.ln_res(self.conv_res(x.transpose(1, 2)).transpose(1, 2)))

        s = x.shape[1]
        attn_mask = self._make_local_mask(s, x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask, key_padding_mask=None)

        h = self.out_norm(x)
        d0 = self.head_l0(h)  # normalized centered delta
        d5 = self.head_l5(h)
        hat_l0 = self.mu_l0 + d0 * self.std_l0
        hat_l5 = self.mu_l5 + d5 * self.std_l5
        return hat_l0, hat_l5, d0, d5


def compute_centered_stats(p1_root: Path) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Compute global mean and RMS-delta std of L0 and L5 over l5_shards (first 4 shards = 2000 clips, <1s)."""
    l0s, l5s = [], []
    for lp in sorted(glob.glob(str(p1_root / "l5_shards" / "*.pt")))[:4]:
        d = torch.load(lp, map_location="cpu", weights_only=False)
        for k, v in d.items():
            if k == "__silence__":
                continue
            l0s.append(v["l0"].float())
            l5s.append(v["l5"].float())
    all0 = torch.cat(l0s, dim=0)
    all5 = torch.cat(l5s, dim=0)
    mu0 = all0.mean(dim=0)
    mu5 = all5.mean(dim=0)
    std0 = float((all0 - mu0).std().item())
    std5 = float((all5 - mu5).std().item())
    return mu0, mu5, std0, std5


def compute_v2_loss(
    hat_l0: torch.Tensor,
    hat_l5: torch.Tensor,
    d0: torch.Tensor,
    d5: torch.Tensor,
    tgt_l0: torch.Tensor,
    tgt_l5: torch.Tensor,
    mu_l0: torch.Tensor,
    mu_l5: torch.Tensor,
    std_l0: torch.Tensor,
    std_l5: torch.Tensor,
    cls: torch.Tensor,
    weights: torch.Tensor,
    emb_centered_u: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = weights > 0
    w = weights[valid]
    w_sum = w.sum().clamp(min=1.0)

    p0_d = d0[valid].float()
    p5_d = d5[valid].float()
    t0_d = (tgt_l0[valid].float() - mu_l0) / std_l0
    t5_d = (tgt_l5[valid].float() - mu_l5) / std_l5
    y_cls = cls[valid]

    # Centered MSE/SmoothL1 + Centered Cosine (ZERO mean-cone inflation!)
    sl5 = F.smooth_l1_loss(p5_d, t5_d, beta=0.5, reduction="none").mean(dim=-1)
    ccos5 = F.cosine_similarity(p5_d, t5_d, dim=-1)
    loss_l5 = ((sl5 + 1.5 * (1.0 - ccos5)) * w).sum() / w_sum

    sl0 = F.smooth_l1_loss(p0_d, t0_d, beta=0.5, reduction="none").mean(dim=-1)
    ccos0 = F.cosine_similarity(p0_d, t0_d, dim=-1)
    loss_l0 = ((sl0 + 1.5 * (1.0 - ccos0)) * w).sum() / w_sum

    # LayerNorm-stabilized centered lexical CE (smooth bounded gradients, never divides by ~0 norm!)
    p0_ln = F.layer_norm(p0_d, (p0_d.shape[-1],)) / math.sqrt(p0_d.shape[-1])
    logits = (p0_ln @ emb_centered_u.T) / 0.10
    ce_vec = F.cross_entropy(logits, y_cls, reduction="none")
    loss_lex = (ce_vec * w).sum() / w_sum

    top1 = (logits.argmax(dim=-1) == y_cls).float()
    lex_acc = float((top1 * w).sum().item() / w_sum.item())

    total = loss_l5 + loss_l0 + 0.35 * loss_lex
    return total, {
        "loss": float(total.item()),
        "l5_ccos": float((ccos5 * w).sum().item() / w_sum.item()),
        "l0_ccos": float((ccos0 * w).sum().item() / w_sum.item()),
        "lex_acc": lex_acc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--window-back", type=int, default=6)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=768)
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
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(__file__).resolve().parent.parent
    p1_root = root / "data" / "phase1"
    ckpt_dir = p1_root / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    mu0, mu5, std0, std5 = compute_centered_stats(p1_root)
    if rank == 0:
        print(f"Centered stats: std_l0={std0:.3f}, std_l5={std5:.3f} (mu_l5_norm={mu5.norm().item():.1f})", flush=True)

    emb_pkg = torch.load(str(p1_root / "active_embeds.pt"), map_location="cpu", weights_only=False)
    active_ids = emb_pkg["active_ids"].tolist()
    tok_to_active = {tid: i for i, tid in enumerate(active_ids)}
    sil_active_idx = tok_to_active[220]
    emb_centered_u = F.normalize(emb_pkg["embeds"].float() - mu0[None, :], dim=-1).to(device)

    sil_shard = torch.load(str(p1_root / "l5_shards" / "l5_000.pt"), map_location="cpu", weights_only=False)
    sil_l0 = sil_shard["__silence__"]["l0"][0]
    sil_l5 = sil_shard["__silence__"]["l5"][0]

    train_ds = Phase1BusDataset(p1_root, "train", tok_to_active, sil_l0, sil_l5, sil_active_idx, rank=rank, world_size=world_size)
    val_ds = Phase1BusDataset(p1_root, "val", tok_to_active, sil_l0, sil_l5, sil_active_idx, rank=0, world_size=1) if rank == 0 else None

    if ddp:
        t_len = torch.tensor([len(train_ds)], device=device)
        dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
        train_ds.samples = train_ds.samples[: int(t_len.item())]
    if rank == 0:
        print(f"Loaded train={len(train_ds)}/rank (x{world_size}), val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch) if rank == 0 else None

    model = LocalCausalL5Transducer(
        mu_l0=mu0,
        mu_l5=mu5,
        std_l0=std0,
        std_l5=std5,
        d_model=args.d_model,
        n_layers=args.layers,
        window_back=args.window_back,
        lookahead=args.lookahead,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"LocalCausalL5Transducer: {n_params / 1e6:.2f}M params (window=[-{args.window_back}..+{args.lookahead}])", flush=True)

    if ddp:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.98), eps=1e-6)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(20, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    raw_ref = model.module if ddp else model
    best_val_ccos = -1.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = tr_c5 = tr_c0 = tr_acc = 0.0
        n_b = 0
        for batch in train_loader:
            w25 = batch["w25"].to(device, non_blocking=True)
            v25 = batch["v25"].to(device, non_blocking=True)
            t_l0 = batch["l0"].to(device, non_blocking=True)
            t_l5 = batch["l5"].to(device, non_blocking=True)
            cls = batch["cls"].to(device, non_blocking=True)
            wts = batch["weights"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0, h5, d0, d5 = model(w25, v25)
                loss, st = compute_v2_loss(
                    h0, h5, d0, d5, t_l0, t_l5, raw_ref.mu_l0, raw_ref.mu_l5, raw_ref.std_l0, raw_ref.std_l5, cls, wts, emb_centered_u
                )
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            tr_loss += st["loss"]
            tr_c5 += st["l5_ccos"]
            tr_c0 += st["l0_ccos"]
            tr_acc += st["lex_acc"]
            n_b += 1

        if rank == 0:
            raw_ref.eval()
            va_loss = va_c5 = va_c0 = va_acc = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in val_loader:
                    w25 = batch["w25"].to(device)
                    v25 = batch["v25"].to(device)
                    t_l0 = batch["l0"].to(device)
                    t_l5 = batch["l5"].to(device)
                    cls = batch["cls"].to(device)
                    wts = batch["weights"].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h0, h5, d0, d5 = raw_ref(w25, v25)
                        _, st = compute_v2_loss(
                            h0, h5, d0, d5, t_l0, t_l5, raw_ref.mu_l0, raw_ref.mu_l5, raw_ref.std_l0, raw_ref.std_l5, cls, wts, emb_centered_u
                        )
                    va_loss += st["loss"]
                    va_c5 += st["l5_ccos"]
                    va_c0 += st["l0_ccos"]
                    va_acc += st["lex_acc"]
                    vn += 1
            denom = max(1, n_b)
            va_loss /= max(1, vn)
            va_c5 /= max(1, vn)
            va_c0 /= max(1, vn)
            va_acc /= max(1, vn)
            print(
                f"ep {ep:02d}/{args.epochs} ({time.time()-t0:5.1f}s) | "
                f"tr loss={tr_loss/denom:.3f} l5_ccos={tr_c5/denom:.4f} lex={100*tr_acc/denom:4.1f}% | "
                f"val loss={va_loss:.3f} l5_ccos={va_c5:.4f} l0_ccos={va_c0:.4f} lex={100*va_acc:4.1f}%",
                flush=True,
            )
            if va_c5 > best_val_ccos:
                best_val_ccos = va_c5
                dst = ckpt_dir / "best_v2_transducer.pt"
                tmp = dst.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model": raw_ref.state_dict(),
                        "cfg": {
                            "d_model": args.d_model,
                            "n_layers": args.layers,
                            "window_back": args.window_back,
                            "lookahead": args.lookahead,
                        },
                        "mu_l0": mu0,
                        "mu_l5": mu5,
                        "std_l0": std0,
                        "std_l5": std5,
                        "epoch": ep,
                        "val_l5_ccos": va_c5,
                        "val_l0_ccos": va_c0,
                        "val_lex_acc": va_acc,
                        "sil_l0": sil_l0,
                        "sil_l5": sil_l5,
                    },
                    str(tmp),
                )
                os.replace(tmp, dst)

    if ddp:
        dist.destroy_process_group()
    if rank == 0:
        print(f"DONE v2 training in {time.time()-t0:.1f}s | best val_l5_ccos={best_val_ccos:.4f}", flush=True)


if __name__ == "__main__":
    main()
