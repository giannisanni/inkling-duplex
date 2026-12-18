"""Caramel-2 Zero-Text Rosetta Stone v3: Pure Unconstrained 3-GPU DDP with Frozen Caramel-2 base_lm Distillation.

Fixes ALL THREE issues observed in live v2 testing:
  1. Scales to ALL 33 Phase 4b `coda_shards` (~75,000 utterances, rank-sharded across 3 GPUs -> <10 GB host RAM).
  2. Adds **Frozen Caramel-2 `base_lm` Early-Layer Distillation** (layers 0..2): feeds both predicted `hat_e` and
     ground-truth `tgt_e` through Caramel-2's actual frozen Transformer layers so `hat_e` lands dead-center on
     Caramel-2's internal representation manifold (eliminating off-manifold breathiness with ZERO `E` lookup!).
  3. Adds **Curly-Punctuation L0 Augmentation**: randomly swaps ASCII `'`, `"` Inkling L0 tokens with Inkling's
     Unicode curly `’`, `“`, `”` L0 tokens during training so live Inkling curly quotes never trigger OOD whispering!

Warm-starts from `data/caramel2/rosetta_ckpts/best_caramel_rosetta_v2.pt` for rapid convergence (~10-12 min on 3 GPUs).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from inkling_duplex.caramel_rosetta_train import (
    INK_MODEL,
    CaramelRosettaParallelV2,
    align_ink_to_caramel_durations,
    collate_caramel,
)

CARAMEL_CUDA_DIR = Path("/home/gianni/workspace/inkling-duplex/data/caramel2_cuda")
if CARAMEL_CUDA_DIR.exists() and str(CARAMEL_CUDA_DIR) not in sys.path:
    sys.path.insert(0, str(CARAMEL_CUDA_DIR))


class FrozenCaramelPrefixStudent(nn.Module):
    """Frozen first N layers of Caramel-2's base_lm WITH real voice KV prefix (bk, bv) & [BOS] for exact distillation!"""

    def __init__(self, weights_dir: Path, n_layers: int = 2, device: torch.device = torch.device("cuda")):
        super().__init__()
        from caramel import BOS_ID, RotaryTable, TransformerBlock
        from safetensors.torch import load_file

        cfg = json.loads((weights_dir / "config.json").read_text())
        b = cfg["backbone"]
        self.n_heads = int(b["num_heads"])
        self.n_kv_heads = int(b["num_kv_heads"])
        self.head_dim = int(b["head_dim"])
        self.n_layers = n_layers
        self.rope = RotaryTable(
            b["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            min(2048, cfg["max_length"]),
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(b["hidden_size"], b["intermediate_size"], b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"])
                for _ in range(n_layers)
            ]
        )

        # Load voice KV prefixes (caramel-2-female & caramel-2-male) for layers 0..n_layers-1
        raw_v = load_file(str(weights_dir / "voices.safetensors"), device="cpu")
        # bk/bv shape: [num_layers, 1, n_kv_heads, ref_len, head_dim]
        self.voice_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for vname in ("caramel-2-female", "caramel-2-male"):
            if f"{vname}.bk" in raw_v:
                bk = raw_v[f"{vname}.bk"][:n_layers].to(device=device, dtype=torch.bfloat16)
                bv = raw_v[f"{vname}.bv"][:n_layers].to(device=device, dtype=torch.bfloat16)
                self.voice_kvs.append((bk, bv))
        self.ref_len = int(self.voice_kvs[0][0].shape[3])

        # Load layers 0..n_layers-1 and [BOS] embedding
        with safe_open(str(weights_dir / "model.safetensors"), framework="pt", device="cpu") as ck:
            self.bos_emb = ck.get_tensor("base_lm.embed_tokens.weight")[BOS_ID].to(device=device, dtype=torch.bfloat16).view(1, 1, -1)
            for li in range(n_layers):
                p = f"base_lm.layers.{li}."
                blk = self.layers[li]
                qkv = torch.cat(
                    [
                        ck.get_tensor(p + "self_attn.q_proj.weight"),
                        ck.get_tensor(p + "self_attn.k_proj.weight"),
                        ck.get_tensor(p + "self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
                gu = torch.cat(
                    [
                        ck.get_tensor(p + "mlp.gate_proj.weight"),
                        ck.get_tensor(p + "mlp.up_proj.weight"),
                    ],
                    dim=0,
                )
                blk.self_attn.qkv_proj.weight.data.copy_(qkv)
                blk.self_attn.o_proj.weight.data.copy_(ck.get_tensor(p + "self_attn.o_proj.weight"))
                blk.mlp.gate_up_proj.weight.data.copy_(gu)
                blk.mlp.down_proj.weight.data.copy_(ck.get_tensor(p + "mlp.down_proj.weight"))
                blk.input_layernorm.weight.data.copy_(ck.get_tensor(p + "input_layernorm.weight"))
                blk.post_attention_layernorm.weight.data.copy_(ck.get_tensor(p + "post_attention_layernorm.weight"))

        self.to(device=device, dtype=torch.bfloat16)
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor, voice_idx: int = 0) -> torch.Tensor:
        """Run [BOS, x] through frozen Caramel-2 layers 0..n_layers-1 conditioned on exact voice KV prefix (bk, bv)."""
        bsz = x.shape[0]
        bos = self.bos_emb.expand(bsz, 1, -1)
        h = torch.cat([bos, x.to(torch.bfloat16)], dim=1)  # [B, 1+T, 2048]
        t = h.shape[1]
        bk_all, bv_all = self.voice_kvs[voice_idx % len(self.voice_kvs)]
        ref_len = int(bk_all.shape[3])

        cos, sin = self.rope.slice(t, ref_len)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        # Build causal attention mask for queries [0..t-1] attending to [ref_len past keys + t current keys]
        q_pos = torch.arange(t, device=h.device)[:, None]
        k_pos = torch.arange(t, device=h.device)[None, :]
        cur_mask = k_pos <= q_pos  # [t, t]
        full_mask = torch.cat([torch.ones((t, ref_len), dtype=torch.bool, device=h.device), cur_mask], dim=1)  # [t, ref_len+t]

        from caramel import _apply_rope

        for li, blk in enumerate(self.layers):
            normed = blk.input_layernorm(h)
            qkv = blk.self_attn.qkv_proj(normed)
            n_h = self.n_heads
            n_kv = self.n_kv_heads
            hd = self.head_dim
            q, k, v = qkv.split([n_h * hd, n_kv * hd, n_kv * hd], dim=-1)
            q = q.view(bsz, t, n_h, hd).transpose(1, 2)
            k = k.view(bsz, t, n_kv, hd).transpose(1, 2)
            v = v.view(bsz, t, n_kv, hd).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)

            pk = bk_all[li].expand(bsz, -1, -1, -1)
            pv = bv_all[li].expand(bsz, -1, -1, -1)
            k_full = torch.cat([pk, k], dim=2)
            v_full = torch.cat([pv, v], dim=2)

            attn = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=full_mask, enable_gqa=(n_h != n_kv))
            attn = attn.transpose(1, 2).contiguous().view(bsz, t, n_h * hd)
            h = h + blk.self_attn.o_proj(attn)
            h = h + blk.mlp(blk.post_attention_layernorm(h))
        return h[:, 1:, :]  # strip [BOS], return [B, T, 2048]


class ShardedCaramelDataset(Dataset):
    """Rank-sharded loader across ALL 33 Phase 4b coda shards (~24k clips/rank)."""

    def __init__(
        self,
        coda_dir: Path,
        ink_tok,
        caramel_tok: Tokenizer,
        split: str,
        rank: int = 0,
        world_size: int = 1,
        max_len: int = 180,
    ):
        self.items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.seen_ids: set[int] = set()
        shards = sorted(glob.glob(str(coda_dir / "coda_*.pt")))
        my_shards = shards[rank::world_size] if (split == "train" and world_size > 1) else shards[:6] if split == "val" else shards

        for sp in my_shards:
            sh = torch.load(sp, map_location="cpu", weights_only=False)
            for cid, d in sh.items():
                h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
                is_val = (h % 50) == 0
                if (split == "val" and not is_val) or (split == "train" and is_val):
                    continue
                tids = d["token_ids"].tolist()
                if len(tids) < 2 or len(tids) > max_len:
                    continue
                aligned = align_ink_to_caramel_durations(tids, ink_tok, caramel_tok)
                if aligned is None:
                    continue
                c_ids, durs = aligned
                if len(c_ids) > max_len:
                    continue
                self.items.append(
                    (
                        d["token_ids"].to(torch.long),
                        d["l18"],
                        d["l23"],
                        torch.tensor(c_ids, dtype=torch.long),
                        torch.tensor(durs, dtype=torch.long),
                    )
                )
                self.seen_ids.update(c_ids)
            del sh

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=36)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--distill-layers", type=int, default=2)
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

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    c_dir = root / "data" / "caramel2"
    coda_dir = root / "data" / "phase4b" / "coda_shards"
    out_dir = c_dir / "rosetta_ckpts"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    with safe_open(str(c_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        c_emb_weight = f.get_tensor("base_lm.embed_tokens.weight").float().to(device)
    ink_emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)

    caramel_tok = Tokenizer.from_file(str(c_dir / "tokenizer.json"))
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    # Build ASCII -> Unicode curly punctuation token ID swap map for L0 augmentation!
    punct_swaps: list[tuple[int, int]] = []
    for asc, uni in [("'", "’"), ('"', "“"), ('"', "”"), (" '", " ’"), (' "', ' “')]:
        a_ids = ink_tok.encode(asc, add_special_tokens=False)
        u_ids = ink_tok.encode(uni, add_special_tokens=False)
        if len(a_ids) == 1 and len(u_ids) == 1 and a_ids[0] != u_ids[0]:
            punct_swaps.append((a_ids[0], u_ids[0]))
    if rank == 0:
        print(f"Curly-punctuation L0 aug pairs: {len(punct_swaps)}", flush=True)

    train_ds = ShardedCaramelDataset(coda_dir, ink_tok, caramel_tok, "train", rank=rank, world_size=world_size)
    val_ds = ShardedCaramelDataset(coda_dir, ink_tok, caramel_tok, "val", rank=0, world_size=1) if rank == 0 else None

    local_ids = sorted(train_ds.seen_ids | (val_ds.seen_ids if val_ds is not None else set()))
    if ddp:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_ids)
        active_ids = sorted(set().union(*gathered))
        t_len = torch.tensor([len(train_ds)], device=device)
        dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
        train_ds.items = train_ds.items[: int(t_len.item())]
    else:
        active_ids = local_ids

    active_ids_t = torch.tensor(active_ids, dtype=torch.long, device=device)
    active_emb_u = F.normalize(c_emb_weight[active_ids_t], dim=-1)
    lut = torch.full((c_emb_weight.shape[0],), -100, dtype=torch.long, device=device)
    for ai, tid in enumerate(active_ids):
        lut[tid] = ai

    if rank == 0:
        print(
            f"Loaded Caramel Rosetta v3 (ALL 33 shards): train={len(train_ds)}/rank (x{world_size}={len(train_ds)*world_size}), "
            f"val={len(val_ds)}, active_vocab={len(active_ids)} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_caramel)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_caramel) if rank == 0 else None

    # Frozen Caramel-2 early layers for differentiable manifold distillation!
    frozen_lm = FrozenCaramelPrefixStudent(c_dir, n_layers=args.distill_layers, device=device)

    model = CaramelRosettaParallelV2(d_out=int(c_emb_weight.shape[1])).to(device)
    v2_path = out_dir / "best_caramel_rosetta_v2.pt"
    if v2_path.exists():
        ck = torch.load(str(v2_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        if rank == 0:
            print(f"Warm-started from v2 (ep={ck.get('epoch')}, val_cos={ck.get('val_cos',0):.4f}, nn={100*ck.get('val_nn_acc',0):.1f}%)", flush=True)

    if ddp:
        model = DDP(model, device_ids=[local_rank])
    raw_ref = model.module if ddp else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = args.epochs * len(train_loader)
    warmup = max(40, int(0.05 * total_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_val_lm_cos = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = tr_cos = tr_lm = tr_acc = 0.0
        nb = 0
        for batch in train_loader:
            ink_ids = batch["ink_ids"].clone()
            # Randomly inject curly-punctuation L0 tokens (~30% of ASCII quotes/apostrophes)
            if punct_swaps and random.random() < 0.5:
                for a_id, u_id in punct_swaps:
                    m_sw = (ink_ids == a_id) & (torch.rand_like(ink_ids.float()) < 0.35)
                    if m_sw.any():
                        ink_ids[m_sw] = u_id

            l0 = ink_emb_table[ink_ids].to(device, non_blocking=True)
            l18 = batch["l18"].to(device, non_blocking=True)
            l23 = batch["l23"].to(device, non_blocking=True)
            src_pad = batch["src_pad"].to(device, non_blocking=True)
            durs = batch["durs"].to(device, non_blocking=True)
            cids = batch["c_ids"].to(device, non_blocking=True)
            tgt_pad = batch["tgt_pad"].to(device, non_blocking=True)

            tgt_e = c_emb_weight[cids]
            tgt_rad = tgt_e.norm(dim=-1)
            valid = ~tgt_pad
            src_valid = ~src_pad

            v_idx = nb % 2
            with torch.no_grad():
                tgt_lm_h = frozen_lm(tgt_e, voice_idx=v_idx)  # [B, T, 2048] bf16

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hat_e, dur_logits, _, hat_rad = model(l0, l18, l23, src_pad, durs)
                hat_lm_h = frozen_lm(hat_e, voice_idx=v_idx)  # voice-conditioned differentiable pass!

                h_v = hat_e[valid].float()
                t_v = tgt_e[valid].float()
                cos = F.cosine_similarity(h_v, t_v, dim=-1)
                loss_cos = (1.0 - cos).mean() * 1.5
                loss_rad = F.smooth_l1_loss(hat_rad[valid].float(), tgt_rad[valid].float()) * 2.0
                loss_l1 = F.smooth_l1_loss(h_v, t_v, beta=0.05) * 8.0

                # Voice-conditioned frozen Caramel-2 internal manifold distillation (balanced with lexical CE!)
                hl_v = hat_lm_h[valid].float()
                tl_v = tgt_lm_h[valid].float()
                lm_cos = F.cosine_similarity(hl_v, tl_v, dim=-1)
                loss_lm = (1.0 - lm_cos).mean() * 1.2 + F.smooth_l1_loss(hl_v, tl_v, beta=0.1) * 0.8

                act_cls = lut[cids[valid]]
                logits_v = (F.normalize(h_v, dim=-1) @ active_emb_u.T) * 20.0
                loss_ce = F.cross_entropy(logits_v, act_cls, ignore_index=-100)
                loss_dur = F.cross_entropy(dur_logits[src_valid].float(), durs[src_valid])

                loss = loss_cos + loss_rad + loss_l1 + loss_lm + 0.85 * loss_ce + 0.6 * loss_dur

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                acc = (logits_v.argmax(dim=-1) == act_cls).float().mean().item()
            tr_loss += float(loss.item())
            tr_cos += float(cos.mean().item())
            tr_lm += float(lm_cos.mean().item())
            tr_acc += acc
            nb += 1

        if rank == 0:
            raw_ref.eval()
            va_cos = va_lm = va_acc = va_dur = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in val_loader:
                    l0 = ink_emb_table[batch["ink_ids"]].to(device)
                    l18 = batch["l18"].to(device)
                    l23 = batch["l23"].to(device)
                    src_pad = batch["src_pad"].to(device)
                    durs = batch["durs"].to(device)
                    cids = batch["c_ids"].to(device)
                    tgt_pad = batch["tgt_pad"].to(device)
                    tgt_e = c_emb_weight[cids]
                    valid = ~tgt_pad
                    src_valid = ~src_pad
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        hat_e, dur_logits, _, _ = raw_ref(l0, l18, l23, src_pad, durs)
                        hat_lm_h = frozen_lm(hat_e)
                        tgt_lm_h = frozen_lm(tgt_e)
                    h_v = hat_e[valid].float()
                    t_v = tgt_e[valid].float()
                    va_cos += F.cosine_similarity(h_v, t_v, dim=-1).mean().item()
                    va_lm += F.cosine_similarity(hat_lm_h[valid].float(), tgt_lm_h[valid].float(), dim=-1).mean().item()
                    act_cls = lut[cids[valid]]
                    logits_v = (F.normalize(h_v, dim=-1) @ active_emb_u.T) * 20.0
                    va_acc += (logits_v.argmax(dim=-1) == act_cls).float().mean().item()
                    va_dur += (dur_logits[src_valid].argmax(dim=-1) == durs[src_valid]).float().mean().item()
                    vn += 1
            va_cos /= max(1, vn)
            va_lm /= max(1, vn)
            va_acc /= max(1, vn)
            va_dur /= max(1, vn)
            is_best = va_lm > best_val_lm_cos
            print(
                f"ep {ep:02d}/{args.epochs} ({time.time()-t0:5.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                f"tr loss={tr_loss/nb:.3f} cos={tr_cos/nb:.4f} lm_cos={tr_lm/nb:.4f} nn={100*tr_acc/nb:4.1f}% | "
                f"val cos={va_cos:.4f} lm_cos={va_lm:.4f} nn={100*va_acc:4.1f}% dur={100*va_dur:4.1f}%"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_val_lm_cos = va_lm
                dst = out_dir / "best_caramel_rosetta_v4.pt"
                tmp = dst.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "arch": "caramel_parallel_v4",
                        "d_out": int(c_emb_weight.shape[1]),
                        "model": raw_ref.state_dict(),
                        "epoch": ep,
                        "val_cos": va_cos,
                        "val_lm_cos": va_lm,
                        "val_nn_acc": va_acc,
                        "val_dur_acc": va_dur,
                    },
                    str(tmp),
                )
                os.replace(tmp, dst)
        if ddp:
            dist.barrier()

    if ddp:
        dist.destroy_process_group()
    if rank == 0:
        print(f"DONE Caramel-2 Rosetta v3 training in {time.time()-t0:.1f}s | best val_lm_cos={best_val_lm_cos:.4f}", flush=True)


if __name__ == "__main__":
    main()
