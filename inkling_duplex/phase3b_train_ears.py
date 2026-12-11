"""Phase 3b Step 3: 3-GPU DDP Training of Tone-Aware 12.5 Hz -> 6.25 Hz LocalCausalL5Transducer on ~28k Clips.

Combines:
  - 18,000 uniformly strided VA-400K spoken questions across all 853 shards (Phase 3b, 12.5 Hz)
  -  4,900 Expresso studio expressive clips across 7 styles with `[tone: {style}] ` onset targets (Phase 3b, 12.5 Hz)
  -  4,000 LibriSpeech + 1,000 DSP acoustic augs (reverb/pitch/burst count from Phase 1, 25 Hz -> 12.5 Hz on load)
Strictly holds out all 210 Expresso `tone_eval` clips + ~550 mixed val clips. Rank-sharded so peak host RAM stays <16 GB.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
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
from transformers import AutoTokenizer

from .phase1_train_projector import CausalConv1d, CausalTransformerBlock
from .phase1_train_v2 import compute_v2_loss

MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
NON_DEFAULT_STYLES = ("happy", "sad", "confused", "laughing", "whisper", "emphasis")


def is_val_id(cid: str) -> bool:
    """Deterministic ~2.2% val split (~500 clips) from Phase 3b train pool."""
    h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 45) == 0


def downsample_25_to_125(seq25: torch.Tensor) -> torch.Tensor:
    """Exact Phase 1 25 Hz -> 12.5 Hz (2x mean pool after padding to multiple of 4 so stride-2 -> exact S)."""
    t25, d = seq25.shape
    pad_rem = (4 - (t25 % 4)) % 4
    if pad_rem > 0:
        seq25 = F.pad(seq25, (0, 0, 0, pad_rem))
    return seq25.float().view(-1, 2, d).mean(dim=1).to(torch.float16)


class LocalCausalL5Transducer125Hz(nn.Module):
    """Streaming 12.5 Hz -> 6.25 Hz (160 ms/slot) local-window transducer predicting centered (L0, L5) deltas."""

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
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_dim: int = 2048,
        window_back: int = 8,
        lookahead: int = 1,
        dropout: float = 0.12,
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

        # 12.5 Hz -> 6.25 Hz (exact 2x causal downsampling) + local residual conv
        self.conv_down = CausalConv1d(d_model, d_model, kernel_size=3, stride=2)
        self.ln_down = nn.LayerNorm(d_model)
        self.conv_res1 = CausalConv1d(d_model, d_model, kernel_size=3, stride=1)
        self.ln_res1 = nn.LayerNorm(d_model)
        self.conv_res2 = CausalConv1d(d_model, d_model, kernel_size=3, stride=1)
        self.ln_res2 = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head_l0 = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_inkling)
        )
        self.head_l5 = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_inkling)
        )

    def _make_local_mask(self, s: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(s, device=device)
        too_future = idx[None, :] > (idx[:, None] + self.lookahead)
        too_past = idx[None, :] < (idx[:, None] - self.window_back)
        return too_future | too_past

    def forward(self, w125: torch.Tensor, v125: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, t125, _ = w125.shape
        if t125 % 2 == 1:
            w125 = F.pad(w125, (0, 0, 0, 1))
            v125 = F.pad(v125, (0, 0, 0, 1))

        x = torch.cat([self.norm_w(w125), self.norm_v(v125)], dim=-1)
        x = self.in_drop(F.gelu(self.in_proj(x)))

        x = self.conv_down(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(self.ln_down(x))
        x = x + F.gelu(self.ln_res1(self.conv_res1(x.transpose(1, 2)).transpose(1, 2)))
        x = x + F.gelu(self.ln_res2(self.conv_res2(x.transpose(1, 2)).transpose(1, 2)))

        s = x.shape[1]
        attn_mask = self._make_local_mask(s, x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask, key_padding_mask=None)

        h = self.out_norm(x)
        d0 = self.head_l0(h)
        d5 = self.head_l5(h)
        hat_l0 = self.mu_l0 + d0 * self.std_l0
        hat_l5 = self.mu_l5 + d5 * self.std_l5
        return hat_l0, hat_l5, d0, d5


def compute_centered_stats_3b(p3b_root: Path) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Compute global mean and centered std across 6 strided Phase 3b L5 shards (~3,000 clips)."""
    shards = sorted(glob.glob(str(p3b_root / "l5_shards" / "l5_*.pt")))
    pick = shards[:: max(1, len(shards) // 6)][:6]
    l0s, l5s = [], []
    for lp in pick:
        d = torch.load(lp, map_location="cpu", weights_only=False)
        for k, v in d.items():
            if k == "__silence__":
                continue
            l0s.append(v["l0"].float())
            l5s.append(v["l5"].float())
        del d
    all0 = torch.cat(l0s, dim=0)
    all5 = torch.cat(l5s, dim=0)
    mu0 = all0.mean(dim=0)
    mu5 = all5.mean(dim=0)
    std0 = float((all0 - mu0).std().item())
    std5 = float((all5 - mu5).std().item())
    return mu0, mu5, std0, std5


class Phase3bBusDataset(Dataset):
    """Rank-sharded unified 12.5 Hz dataset: Phase 3b (VA-400K + Expresso Tone) + Phase 1 (LibriSpeech + DSP augs)."""

    def __init__(
        self,
        p3b_root: Path,
        p1_root: Path,
        split: str,
        tok_to_active: dict[int, int],
        sil_l0: torch.Tensor,
        sil_l5: torch.Tensor,
        sil_active_idx: int,
        style_prefix_lens: dict[str, int],
        rank: int = 0,
        world_size: int = 1,
    ):
        self.samples: list[dict] = []
        self.l5_map: dict[str, dict] = {}
        self.tok_to_active = tok_to_active
        self.sil_l0 = sil_l0
        self.sil_l5 = sil_l5
        self.sil_active_idx = sil_active_idx
        self.style_prefix_lens = style_prefix_lens

        # Build set of strictly held-out tone_eval IDs so they NEVER enter train or val
        manifest_3b = json.loads((p3b_root / "manifest_3b.json").read_text())
        tone_eval_ids = {r["id"] for r in manifest_3b if r["split"] == "tone_eval"}

        audio_items: list[dict] = []

        # 1. Phase 3b audio shards (12.5 Hz)
        shards_3b = sorted(glob.glob(str(p3b_root / "audio_shards" / "audio_shard_*.pt")))
        my_shards_3b = shards_3b[rank::world_size] if (split == "train" and world_size > 1) else shards_3b
        wanted_3b: set[str] = set()
        for sp in my_shards_3b:
            sh = torch.load(sp, map_location="cpu", weights_only=False)
            for cid, d in sh.items():
                if cid in tone_eval_ids:
                    continue
                item_is_val = is_val_id(cid)
                if (split == "val" and not item_is_val) or (split == "train" and item_is_val):
                    continue
                audio_items.append(
                    {
                        "id": cid,
                        "w125": d["whisper_125"],
                        "v125": d["wavlm_125"],
                        "slot_map": d["slot_map"],
                        "n_prefix": self.style_prefix_lens.get(d.get("style", "default"), 0),
                    }
                )
                wanted_3b.add(cid)
            del sh

        for lp in sorted(glob.glob(str(p3b_root / "l5_shards" / "l5_*.pt"))):
            sh = torch.load(lp, map_location="cpu", weights_only=False)
            for k, v in sh.items():
                if k in wanted_3b:
                    self.l5_map[k] = v
            del sh

        # 2. Phase 1 LibriSpeech + DSP acoustic augs (25 Hz -> 12.5 Hz on load; skip old non-uniform VA-400K)
        shards_p1 = sorted(glob.glob(str(p1_root / "audio_shards" / "*.pt")))
        my_shards_p1 = shards_p1[rank::world_size] if (split == "train" and world_size > 1) else shards_p1
        wanted_p1: set[str] = set()
        for sp in my_shards_p1:
            for item in torch.load(sp, map_location="cpu", weights_only=False):
                if item.get("source") == "va400k":
                    continue
                if item["split"] != split:
                    continue
                cid = item["id"]
                audio_items.append(
                    {
                        "id": cid,
                        "w125": downsample_25_to_125(item["w25"]),
                        "v125": downsample_25_to_125(item["v25"]),
                        "slot_map": item["slot_to_tok"],
                        "n_prefix": 0,
                    }
                )
                wanted_p1.add(cid)

        for lp in sorted(glob.glob(str(p1_root / "l5_shards" / "*.pt"))):
            sh = torch.load(lp, map_location="cpu", weights_only=False)
            for k, v in sh.items():
                if k in wanted_p1:
                    self.l5_map[k] = v
            del sh

        for it in audio_items:
            if it["id"] in self.l5_map:
                self.samples.append(it)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        it = self.samples[idx]
        tgt = self.l5_map[it["id"]]
        w125 = it["w125"]
        v125 = it["v125"]
        slot_map = it["slot_map"].long()
        S = int(slot_map.shape[0])
        n_prefix = int(it["n_prefix"])

        tgt_l0_seq = tgt["l0"]
        tgt_l5_seq = tgt["l5"]
        tok_ids = tgt["token_ids"].tolist()
        L = int(tgt_l5_seq.shape[0])

        out_l0 = self.sil_l0.unsqueeze(0).repeat(S, 1)
        out_l5 = self.sil_l5.unsqueeze(0).repeat(S, 1)
        active_cls = torch.full((S,), self.sil_active_idx, dtype=torch.long)
        slot_w = torch.full((S,), 0.30, dtype=torch.float32)

        for s in range(S):
            ti = int(slot_map[s].item())
            if 0 <= ti < L:
                out_l0[s] = tgt_l0_seq[ti]
                out_l5[s] = tgt_l5_seq[ti]
                active_cls[s] = self.tok_to_active.get(int(tok_ids[ti]), self.sil_active_idx)
                # Upweight `[tone: {style}] ` onset slots so tone direction is crisp in L0+L5
                slot_w[s] = 2.0 if (n_prefix > 0 and ti < n_prefix) else 1.0

        return {
            "w125": w125,
            "v125": v125,
            "l0": out_l0,
            "l5": out_l5,
            "cls": active_cls,
            "slot_w": slot_w,
        }


def collate_batch_125(batch: list[dict]) -> dict:
    max_t = max(b["w125"].shape[0] for b in batch)
    if max_t % 2 == 1:
        max_t += 1
    max_s = max_t // 2
    B = len(batch)

    w125 = torch.zeros((B, max_t, 1280), dtype=torch.float16)
    v125 = torch.zeros((B, max_t, 1024), dtype=torch.float16)
    l0 = torch.zeros((B, max_s, 2304), dtype=torch.float16)
    l5 = torch.zeros((B, max_s, 2304), dtype=torch.float16)
    cls = torch.full((B, max_s), -100, dtype=torch.long)
    weights = torch.zeros((B, max_s), dtype=torch.float32)

    for i, b in enumerate(batch):
        t = b["w125"].shape[0]
        s = min(max_s, b["l5"].shape[0])
        w125[i, :t] = b["w125"]
        v125[i, :t] = b["v125"]
        l0[i, :s] = b["l0"][:s]
        l5[i, :s] = b["l5"][:s]
        cls[i, :s] = b["cls"][:s]
        weights[i, :s] = b["slot_w"][:s]

    return {"w125": w125, "v125": v125, "l0": l0, "l5": l5, "cls": cls, "weights": weights}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--window-back", type=int, default=8)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--layers", type=int, default=6)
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
    p3b_root = root / "data" / "phase3b"
    ckpt_dir = p3b_root / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    style_prefix_lens = {s: len(tok.encode(f"[tone: {s}] ", add_special_tokens=False)) for s in NON_DEFAULT_STYLES}

    mu0, mu5, std0, std5 = compute_centered_stats_3b(p3b_root)
    if rank == 0:
        print(
            f"Phase 3b centered stats: std_l0={std0:.3f}, std_l5={std5:.3f} (mu_l5_norm={mu5.norm().item():.1f})",
            flush=True,
        )

    emb_pkg = torch.load(str(p3b_root / "active_embeds_3b.pt"), map_location="cpu", weights_only=False)
    active_ids = emb_pkg["active_ids"].tolist()
    tok_to_active = {tid: i for i, tid in enumerate(active_ids)}
    sil_active_idx = tok_to_active[220]
    emb_centered_u = F.normalize(emb_pkg["embeds"].float() - mu0[None, :], dim=-1).to(device)
    del emb_pkg

    sil_shard = torch.load(str(p3b_root / "l5_shards" / "l5_000.pt"), map_location="cpu", weights_only=False)
    sil_l0 = sil_shard["__silence__"]["l0"][0]
    sil_l5 = sil_shard["__silence__"]["l5"][0]
    del sil_shard

    train_ds = Phase3bBusDataset(
        p3b_root, p1_root, "train", tok_to_active, sil_l0, sil_l5, sil_active_idx, style_prefix_lens, rank=rank, world_size=world_size
    )
    val_ds = (
        Phase3bBusDataset(
            p3b_root, p1_root, "val", tok_to_active, sil_l0, sil_l5, sil_active_idx, style_prefix_lens, rank=0, world_size=1
        )
        if rank == 0
        else None
    )

    if ddp:
        t_len = torch.tensor([len(train_ds)], device=device)
        dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
        train_ds.samples = train_ds.samples[: int(t_len.item())]
    if rank == 0:
        print(
            f"Loaded Phase 3b+1 train={len(train_ds)}/rank (x{world_size} = {len(train_ds)*world_size}), "
            f"val={len(val_ds)}, active_vocab={len(active_ids)}",
            flush=True,
        )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_batch_125
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch_125)
        if rank == 0
        else None
    )

    model = LocalCausalL5Transducer125Hz(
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
        print(
            f"LocalCausalL5Transducer125Hz: {n_params / 1e6:.2f}M params "
            f"(layers={args.layers}, d={args.d_model}, window=[-{args.window_back}..+{args.lookahead}])",
            flush=True,
        )

    if ddp:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.04, betas=(0.9, 0.98), eps=1e-6)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(30, int(0.05 * total_steps))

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
            w125 = batch["w125"].to(device, non_blocking=True)
            v125 = batch["v125"].to(device, non_blocking=True)
            t_l0 = batch["l0"].to(device, non_blocking=True)
            t_l5 = batch["l5"].to(device, non_blocking=True)
            cls = batch["cls"].to(device, non_blocking=True)
            wts = batch["weights"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0, h5, d0, d5 = model(w125, v125)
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
                    w125 = batch["w125"].to(device)
                    v125 = batch["v125"].to(device)
                    t_l0 = batch["l0"].to(device)
                    t_l5 = batch["l5"].to(device)
                    cls = batch["cls"].to(device)
                    wts = batch["weights"].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h0, h5, d0, d5 = raw_ref(w125, v125)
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
            is_best = va_c5 > best_val_ccos
            print(
                f"ep {ep:02d}/{args.epochs} ({time.time()-t0:5.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                f"tr loss={tr_loss/denom:.3f} l5_ccos={tr_c5/denom:.4f} lex={100*tr_acc/denom:4.1f}% | "
                f"val loss={va_loss:.3f} l5_ccos={va_c5:.4f} l0_ccos={va_c0:.4f} lex={100*va_acc:4.1f}%"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_val_ccos = va_c5
                dst = ckpt_dir / "best_ears_3b.pt"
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
        print(f"DONE Phase 3b ears training in {time.time()-t0:.1f}s | best val_l5_ccos={best_val_ccos:.4f}", flush=True)


if __name__ == "__main__":
    main()
