"""Causal Streaming L0+L5 Universal Bus Projector (~26M params) + 3-GPU DDP Trainer.

Maps 25 Hz (Whisper-large-v3-turbo 1280-d + WavLM-large-mid 1024-d) -> 6.25 Hz (160 ms/slot)
Inkling 2 Mini (L0, L5) hidden states (2304-d each), keeping Inkling 100% frozen.

Usage (3-GPU DDP):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 \
  ~/audioin-venv/bin/torchrun --nproc_per_node=3 -m inkling_duplex.phase1_train_projector
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x


class CausalL5BusProjector(nn.Module):
    """Streaming 25 Hz -> 6.25 Hz (160 ms/slot) projector producing Inkling L0 and L5 vectors."""

    def __init__(
        self,
        d_whisper: int = 1280,
        d_wavlm: int = 1024,
        d_model: int = 1024,
        d_inkling: int = 2304,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_dim: int = 3072,
        lookahead: int = 1,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.lookahead = lookahead
        self.norm_w = nn.LayerNorm(d_whisper)
        self.norm_v = nn.LayerNorm(d_wavlm)
        self.in_proj = nn.Linear(d_whisper + d_wavlm, d_model)

        # 25 Hz -> 12.5 Hz -> 6.25 Hz (exact 4x downsampling, 100% causal)
        self.conv1 = CausalConv1d(d_model, d_model, kernel_size=3, stride=2)
        self.ln1 = nn.LayerNorm(d_model)
        self.conv2 = CausalConv1d(d_model, d_model, kernel_size=3, stride=2)
        self.ln2 = nn.LayerNorm(d_model)
        self.conv_res = CausalConv1d(d_model, d_model, kernel_size=3, stride=1)
        self.ln_res = nn.LayerNorm(d_model)

        # Learned positional bias up to 1024 slots (~163s continuous)
        self.pos_emb = nn.Embedding(1024, d_model)

        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head_l0 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_inkling),
        )
        self.head_l5 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_inkling),
        )

    def _make_mask(self, s: int, device: torch.device) -> torch.Tensor:
        # True means masked out (cannot attend to future beyond lookahead)
        idx = torch.arange(s, device=device)
        return idx[None, :] > (idx[:, None] + self.lookahead)

    def forward(
        self,
        w25: torch.Tensor,
        v25: torch.Tensor,
        lengths_25: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            w25: (B, T25, 1280)
            v25: (B, T25, 1024)
            lengths_25: (B,) valid lengths at 25 Hz
        Returns:
            hat_l0: (B, S, 2304), hat_l5: (B, S, 2304) where S = ceil(T25 / 4)
        """
        b, t25, _ = w25.shape
        # Pad T25 to multiple of 4 so two stride-2 causal convs produce exact ceil(T25 / 4) slots
        pad_rem = (4 - (t25 % 4)) % 4
        if pad_rem > 0:
            w25 = F.pad(w25, (0, 0, 0, pad_rem))
            v25 = F.pad(v25, (0, 0, 0, pad_rem))

        x = torch.cat([self.norm_w(w25), self.norm_v(v25)], dim=-1)
        x = F.gelu(self.in_proj(x))  # (B, T, D)

        x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(self.ln1(x))
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(self.ln2(x))
        x = x + F.gelu(self.ln_res(self.conv_res(x.transpose(1, 2)).transpose(1, 2)))

        s = x.shape[1]
        pos = torch.arange(s, device=x.device).clamp(max=1023)
        x = x + self.pos_emb(pos)[None, :, :]

        attn_mask = self._make_mask(s, x.device)
        # Do NOT pass key_padding_mask alongside causal attn_mask: padded query rows can have
        # all-masked keys -> softmax(-inf) = NaN -> 0 * NaN in backward. Causal mask already
        # ensures valid queries only see valid past (+ at most 1 trailing silence frame).
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask, key_padding_mask=None)

        h = self.out_norm(x)
        return self.head_l0(h), self.head_l5(h)


class Phase1BusDataset(Dataset):
    """Loads sharded 25 Hz audio features + Inkling L0/L5 targets into RAM (rank-sharded for low host RAM)."""

    def __init__(
        self,
        p1_root: Path,
        split: str,
        tok_to_active: dict[int, int],
        sil_l0: torch.Tensor,
        sil_l5: torch.Tensor,
        sil_active_idx: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.samples: list[dict] = []
        self.l5_map: dict[str, dict] = {}
        self.tok_to_active = tok_to_active
        self.sil_l0 = sil_l0  # (2304,) fp16
        self.sil_l5 = sil_l5  # (2304,) fp16
        self.sil_active_idx = sil_active_idx

        all_audio_shards = sorted(glob.glob(str(p1_root / "audio_shards" / "*.pt")))
        # Shard across DDP ranks for train split so total RAM across 3 ranks stays ~6 GB!
        my_shards = all_audio_shards[rank::world_size] if (split == "train" and world_size > 1) else all_audio_shards

        audio_items = []
        for sp in my_shards:
            for item in torch.load(sp, map_location="cpu", weights_only=False):
                if item["split"] == split:
                    audio_items.append(item)
        wanted_ids = {it["id"] for it in audio_items}

        # Load only matching L0+L5 target entries
        for lp in sorted(glob.glob(str(p1_root / "l5_shards" / "*.pt"))):
            d = torch.load(lp, map_location="cpu", weights_only=False)
            for k, v in d.items():
                if k in wanted_ids:
                    self.l5_map[k] = v

        for it in audio_items:
            if it["id"] in self.l5_map:
                self.samples.append(it)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        it = self.samples[idx]
        tgt = self.l5_map[it["id"]]
        w25 = it["w25"]  # (T25, 1280) fp16
        v25 = it["v25"]  # (T25, 1024) fp16
        slot_to_tok = it["slot_to_tok"].long()  # (S,)
        S = int(slot_to_tok.shape[0])

        tgt_l0_seq = tgt["l0"]  # (L, 2304) fp16
        tgt_l5_seq = tgt["l5"]  # (L, 2304) fp16
        tok_ids = tgt["token_ids"].tolist()
        L = int(tgt_l5_seq.shape[0])

        out_l0 = self.sil_l0.unsqueeze(0).repeat(S, 1)
        out_l5 = self.sil_l5.unsqueeze(0).repeat(S, 1)
        active_cls = torch.full((S,), self.sil_active_idx, dtype=torch.long)
        is_speech = torch.zeros((S,), dtype=torch.bool)

        for s in range(S):
            ti = int(slot_to_tok[s].item())
            if 0 <= ti < L:
                out_l0[s] = tgt_l0_seq[ti]
                out_l5[s] = tgt_l5_seq[ti]
                active_cls[s] = self.tok_to_active.get(int(tok_ids[ti]), self.sil_active_idx)
                is_speech[s] = True

        return {
            "w25": w25,
            "v25": v25,
            "l0": out_l0,
            "l5": out_l5,
            "cls": active_cls,
            "is_speech": is_speech,
        }


def collate_batch(batch: list[dict]) -> dict:
    max_t25 = max(b["w25"].shape[0] for b in batch)
    max_s = (max_t25 + 3) // 4
    B = len(batch)

    w25 = torch.zeros((B, max_t25, 1280), dtype=torch.float16)
    v25 = torch.zeros((B, max_t25, 1024), dtype=torch.float16)
    l0 = torch.zeros((B, max_s, 2304), dtype=torch.float16)
    l5 = torch.zeros((B, max_s, 2304), dtype=torch.float16)
    cls = torch.full((B, max_s), -100, dtype=torch.long)
    weights = torch.zeros((B, max_s), dtype=torch.float32)
    lens25 = torch.zeros((B,), dtype=torch.long)

    for i, b in enumerate(batch):
        t = b["w25"].shape[0]
        s = b["l5"].shape[0]
        w25[i, :t] = b["w25"]
        v25[i, :t] = b["v25"]
        l0[i, :s] = b["l0"]
        l5[i, :s] = b["l5"]
        cls[i, :s] = b["cls"]
        weights[i, :s] = torch.where(b["is_speech"], 1.0, 0.30)
        lens25[i] = t

    return {"w25": w25, "v25": v25, "l0": l0, "l5": l5, "cls": cls, "weights": weights, "lens25": lens25}


def compute_loss(
    hat_l0: torch.Tensor,
    hat_l5: torch.Tensor,
    tgt_l0: torch.Tensor,
    tgt_l5: torch.Tensor,
    cls: torch.Tensor,
    weights: torch.Tensor,
    emb_normed: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Flatten valid slots
    valid = weights > 0
    w = weights[valid]  # (M,)
    w_sum = w.sum().clamp(min=1.0)

    p0 = hat_l0[valid].float()
    t0 = tgt_l0[valid].float()
    p5 = hat_l5[valid].float()
    t5 = tgt_l5[valid].float()
    y_cls = cls[valid]

    # SmoothL1 + directional cosine + Plato's Key explicit L2-norm matching on both L5 and L0
    sl5 = F.smooth_l1_loss(p5, t5, beta=0.5, reduction="none").mean(dim=-1)
    cos5 = F.cosine_similarity(p5, t5, dim=-1)
    norm5 = F.smooth_l1_loss(p5.norm(dim=-1), t5.norm(dim=-1), beta=1.0, reduction="none") / 10.0
    loss_l5 = ((sl5 + 2.0 * (1.0 - cos5) + 0.5 * norm5) * w).sum() / w_sum

    sl0 = F.smooth_l1_loss(p0, t0, beta=0.5, reduction="none").mean(dim=-1)
    cos0 = F.cosine_similarity(p0, t0, dim=-1)
    norm0 = F.smooth_l1_loss(p0.norm(dim=-1), t0.norm(dim=-1), beta=1.0, reduction="none") / 10.0
    loss_l0 = ((sl0 + 2.0 * (1.0 - cos0) + 0.5 * norm0) * w).sum() / w_sum

    # Sharp lexical CE against frozen Inkling active embeddings (temp 0.10 for stable grads)
    p0_u = F.normalize(p0, dim=-1)
    logits = (p0_u @ emb_normed.T) / 0.10
    ce_vec = F.cross_entropy(logits, y_cls, reduction="none")
    loss_lex = (ce_vec * w).sum() / w_sum

    top1 = (logits.argmax(dim=-1) == y_cls).float()
    lex_acc = float((top1 * w).sum().item() / w_sum.item())

    total = loss_l5 + loss_l0 + 0.20 * loss_lex
    stats = {
        "loss": float(total.item()),
        "l5_cos": float((cos5 * w).sum().item() / w_sum.item()),
        "l0_cos": float((cos0 * w).sum().item() / w_sum.item()),
        "lex_acc": lex_acc,
    }
    return total, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--resume", type=str, default="")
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

    # Load frozen active embeddings + silence anchor
    emb_pkg = torch.load(str(p1_root / "active_embeds.pt"), map_location="cpu", weights_only=False)
    active_ids = emb_pkg["active_ids"].tolist()
    tok_to_active = {tid: i for i, tid in enumerate(active_ids)}
    sil_active_idx = tok_to_active[220]
    emb_normed = F.normalize(emb_pkg["embeds"].float(), dim=-1).to(device)

    sil_shard = torch.load(str(p1_root / "l5_shards" / "l5_000.pt"), map_location="cpu", weights_only=False)
    sil_l0 = sil_shard["__silence__"]["l0"][0]  # (2304,) fp16
    sil_l5 = sil_shard["__silence__"]["l5"][0]  # (2304,) fp16

    if rank == 0:
        print(f"Loading Phase 1 dataset (world_size={world_size}, active_vocab={len(active_ids)})...", flush=True)
    train_ds = Phase1BusDataset(p1_root, "train", tok_to_active, sil_l0, sil_l5, sil_active_idx, rank=rank, world_size=world_size)
    val_ds = Phase1BusDataset(p1_root, "val", tok_to_active, sil_l0, sil_l5, sil_active_idx, rank=0, world_size=1) if rank == 0 else None

    # Equalize per-rank batch count so DDP all-reduce never hangs on shard size diff
    if ddp:
        t_len = torch.tensor([len(train_ds)], device=device)
        dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
        min_len = int(t_len.item())
        train_ds.samples = train_ds.samples[:min_len]
    if rank == 0:
        print(f"Loaded train={len(train_ds)}/rank (x{world_size}), val={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_batch,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)
        if rank == 0
        else None
    )

    model = CausalL5BusProjector(
        d_model=args.d_model,
        n_layers=args.layers,
        lookahead=args.lookahead,
    ).to(device)
    best_val_cos = -1.0
    if args.resume and os.path.exists(args.resume):
        rc = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rc["model"])
        best_val_cos = float(rc.get("val_l5_cos", -1.0))
        if rank == 0:
            print(f"Resumed weights from {args.resume} (prev ep={rc.get('epoch')}, best_val_cos={best_val_cos:.4f})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"CausalL5BusProjector: {n_params / 1e6:.2f}M params (lookahead={args.lookahead})", flush=True)

    if ddp:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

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
            lens = batch["lens25"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0, h5 = model(w25, v25, lens)
                loss, st = compute_loss(h0, h5, t_l0, t_l5, cls, wts, emb_normed)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()
            tr_loss += st["loss"]
            tr_c5 += st["l5_cos"]
            tr_c0 += st["l0_cos"]
            tr_acc += st["lex_acc"]
            n_b += 1

        # Eval on rank 0
        if rank == 0:
            raw_m = model.module if ddp else model
            raw_m.eval()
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
                    lens = batch["lens25"].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h0, h5 = raw_m(w25, v25, lens)
                        _, st = compute_loss(h0, h5, t_l0, t_l5, cls, wts, emb_normed)
                    va_loss += st["loss"]
                    va_c5 += st["l5_cos"]
                    va_c0 += st["l0_cos"]
                    va_acc += st["lex_acc"]
                    vn += 1
            va_c5 /= max(1, vn)
            va_c0 /= max(1, vn)
            va_acc /= max(1, vn)
            va_loss /= max(1, vn)
            denom = max(1, n_b)
            print(
                f"ep {ep:02d}/{args.epochs} ({time.time()-t0:5.1f}s) | "
                f"tr loss={tr_loss/denom:.3f} l5_cos={tr_c5/denom:.4f} lex={100*tr_acc/denom:4.1f}% | "
                f"val loss={va_loss:.3f} l5_cos={va_c5:.4f} l0_cos={va_c0:.4f} lex={100*va_acc:4.1f}%",
                flush=True,
            )
            if va_c5 > best_val_cos:
                best_val_cos = va_c5
                dst = ckpt_dir / "best_projector.pt"
                tmp = dst.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model": raw_m.state_dict(),
                        "cfg": {
                            "d_model": args.d_model,
                            "n_layers": args.layers,
                            "lookahead": args.lookahead,
                        },
                        "epoch": ep,
                        "val_l5_cos": va_c5,
                        "val_l0_cos": va_c0,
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
        print(f"DONE training in {time.time()-t0:.1f}s | best val_l5_cos={best_val_cos:.4f}", flush=True)


if __name__ == "__main__":
    main()
