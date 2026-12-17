"""Phase 3c Step 3: 3-GPU Streaming Super-Chunk DDP Training of Wide-Vocab + Trailing-Tone L0+L5 Ears (~60k clips / ~95.8h).

Combines:
  - 18,000 VA-400K spoken questions (reused from data/phase3b/audio_shards + l5_shards)
  -  4,900 Expresso studio expressive clips with TRAILING ` [tone: {style}]` (audio from phase3b, trailing slot_map + L5 from phase3c)
  - 18,000 LibriTTS-R clean-100 wide-vocab studio clips (phase3c)
  - 18,000 Emilia-YODAS spontaneous podcast/tech clips (phase3c)
  -  1,000 fresh DSP acoustic augs (reverb/dry, pitch low/high, 1/3 bursts) with TRAILING acoustic tags (phase3c)

Streams audio+L5 shards in 4 super-chunks per epoch so peak host RAM across ALL 3 DDP ranks stays <8 GB (zero swap!).
Warm-starts from `data/phase3b/ckpts/best_ears_3b.pt` (drop-in 44.9M architecture, zero latency change!).
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from .phase1_train_v2 import compute_v2_loss
from .phase3b_train_ears import LocalCausalL5Transducer125Hz, collate_batch_125


def is_val_id_3c(cid: str) -> bool:
    """Deterministic ~1.5% val split (~900 clips) across all Phase 3c + 3b sources."""
    h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 67) == 0


class ChunkBusDataset(Dataset):
    """Lightweight in-memory dataset for one streaming super-chunk (~4-5k clips/rank -> ~2.5 GB/rank)."""

    def __init__(
        self,
        samples: list[dict],
        l5_map: dict[str, dict],
        tok_to_active: dict[int, int],
        sil_l0: torch.Tensor,
        sil_l5: torch.Tensor,
        sil_active_idx: int,
    ):
        self.samples = samples
        self.l5_map = l5_map
        self.tok_to_active = tok_to_active
        self.sil_l0 = sil_l0
        self.sil_l5 = sil_l5
        self.sil_active_idx = sil_active_idx

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        it = self.samples[idx]
        tgt = self.l5_map[it["id"]]
        w125 = it["w125"]
        v125 = it["v125"]
        slot_map = it["slot_map"].long()
        S = int(slot_map.shape[0])
        n_suffix = int(it["n_suffix"])

        tgt_l0_seq = tgt["l0"]
        tgt_l5_seq = tgt["l5"]
        tok_ids = tgt["token_ids"].tolist()
        L = int(tgt_l5_seq.shape[0])
        suf_start_ti = L - n_suffix if n_suffix > 0 else L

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
                slot_w[s] = 2.5 if (n_suffix > 0 and ti >= suf_start_ti) else 1.0

        return {
            "w125": w125,
            "v125": v125,
            "l0": out_l0,
            "l5": out_l5,
            "cls": active_cls,
            "slot_w": slot_w,
        }


def load_superchunk(
    shard_entries: list[tuple[str, str]],
    split: str,
    tone_eval_ids: set[str],
    exp_trailing: dict[str, dict],
    l5_3b_paths: list[str],
    l5_3c_paths: list[str],
) -> tuple[list[dict], dict[str, dict]]:
    """Load only the audio shards in `shard_entries` and their matching L5 entries."""
    audio_items: list[dict] = []
    wanted_3b: set[str] = set()
    wanted_3c: set[str] = set()

    for tag, sp in shard_entries:
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, d in sh.items():
            if cid in tone_eval_ids:
                continue
            item_is_val = is_val_id_3c(cid)
            if (split == "val" and not item_is_val) or (split == "train" and item_is_val):
                continue
            if tag == "3b" and cid in exp_trailing:
                em = exp_trailing[cid]
                audio_items.append(
                    {
                        "id": cid,
                        "w125": d["whisper_125"],
                        "v125": d["wavlm_125"],
                        "slot_map": em["slot_map"],
                        "n_suffix": int(em["n_suffix"]),
                    }
                )
                wanted_3c.add(cid)
            elif tag == "3b":
                audio_items.append(
                    {
                        "id": cid,
                        "w125": d["whisper_125"],
                        "v125": d["wavlm_125"],
                        "slot_map": d["slot_map"],
                        "n_suffix": 0,
                    }
                )
                wanted_3b.add(cid)
            else:
                audio_items.append(
                    {
                        "id": cid,
                        "w125": d["whisper_125"],
                        "v125": d["wavlm_125"],
                        "slot_map": d["slot_map"],
                        "n_suffix": int(d.get("n_suffix", 0)),
                    }
                )
                wanted_3c.add(cid)
        del sh

    l5_map: dict[str, dict] = {}
    if wanted_3b:
        for lp in l5_3b_paths:
            sh = torch.load(lp, map_location="cpu", weights_only=False)
            for k, v in sh.items():
                if k in wanted_3b:
                    l5_map[k] = v
            del sh
            if len(l5_map) >= len(wanted_3b):
                break

    if wanted_3c:
        got_3c = 0
        for lp in l5_3c_paths:
            sh = torch.load(lp, map_location="cpu", weights_only=False)
            for k, v in sh.items():
                if k in wanted_3c:
                    l5_map[k] = v
                    got_3c += 1
            del sh
            if got_3c >= len(wanted_3c):
                break

    samples = [it for it in audio_items if it["id"] in l5_map]
    return samples, l5_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--window-back", type=int, default=8)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-chunks", type=int, default=4)
    ap.add_argument("--warm-start", type=str, default="data/phase3b/ckpts/best_ears_3b.pt")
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
    p3b_root = root / "data" / "phase3b"
    p3c_root = root / "data" / "phase3c"
    ckpt_dir = p3c_root / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    warm_path = root / args.warm_start
    wckpt = torch.load(str(warm_path), map_location="cpu", weights_only=False)
    mu0, mu5, std0, std5 = wckpt["mu_l0"], wckpt["mu_l5"], float(wckpt["std_l0"]), float(wckpt["std_l5"])
    warm_state = wckpt["model"]
    if rank == 0:
        print(f"Warm-starting from {warm_path.name} (ep={wckpt['epoch']}, val_l5_ccos={wckpt['val_l5_ccos']:.4f})", flush=True)
    del wckpt

    emb_pkg = torch.load(str(p3c_root / "active_embeds_3c.pt"), map_location="cpu", weights_only=False)
    active_ids = emb_pkg["active_ids"].tolist()
    tok_to_active = {tid: i for i, tid in enumerate(active_ids)}
    sil_active_idx = tok_to_active[220]
    emb_centered_u = F.normalize(emb_pkg["embeds"].float() - mu0[None, :], dim=-1).to(device)
    del emb_pkg

    sil_shard = torch.load(str(p3c_root / "l5_shards" / "l5_3c_000.pt"), map_location="cpu", weights_only=False)
    sil_l0 = sil_shard["__silence__"]["l0"][0]
    sil_l5 = sil_shard["__silence__"]["l5"][0]
    del sil_shard

    manifest_3b = json.loads((p3b_root / "manifest_3b.json").read_text())
    tone_eval_ids = {r["id"] for r in manifest_3b if r["split"] == "tone_eval"}
    exp_trailing = torch.load(str(p3c_root / "expresso_trailing_meta.pt"), map_location="cpu", weights_only=False)

    shards_3b = [("3b", p) for p in sorted(glob.glob(str(p3b_root / "audio_shards" / "audio_shard_*.pt")))]
    shards_3c = [("3c", p) for p in sorted(glob.glob(str(p3c_root / "audio_shards" / "audio3c_*.pt")))]
    all_shards = shards_3b + shards_3c
    l5_3b_paths = sorted(glob.glob(str(p3b_root / "l5_shards" / "l5_*.pt")))
    l5_3c_paths = sorted(glob.glob(str(p3c_root / "l5_shards" / "l5_3c_*.pt")))

    # Load compact validation set ONCE on rank 0 (~900 clips, <0.4 GB RAM)
    val_loader = None
    if rank == 0:
        val_samples, val_l5 = load_superchunk(all_shards, "val", tone_eval_ids, exp_trailing, l5_3b_paths, l5_3c_paths)
        val_ds = ChunkBusDataset(val_samples, val_l5, tok_to_active, sil_l0, sil_l5, sil_active_idx)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch_125)
        print(
            f"Loaded val={len(val_ds)} clips | total audio_shards={len(all_shards)} ({len(shards_3b)} 3b + {len(shards_3c)} 3c) | "
            f"active_vocab={len(active_ids)} | streaming {args.n_chunks} super-chunks/epoch",
            flush=True,
        )
    if ddp:
        dist.barrier()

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
    model.load_state_dict(warm_state, strict=True)
    del warm_state

    if ddp:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.04, betas=(0.9, 0.98), eps=1e-6)
    est_steps_per_ep = max(100, int(59000 / (args.batch_size * world_size)))
    total_steps = args.epochs * est_steps_per_ep
    warmup_steps = max(40, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    raw_ref = model.module if ddp else model
    best_val_ccos = -1.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = tr_c5 = tr_c0 = tr_acc = 0.0
        n_b = 0

        # Deterministically shuffle all_shards with same seed across all ranks, then partition into n_chunks super-chunks
        ep_shards = list(all_shards)
        random.Random(1000 + ep).shuffle(ep_shards)
        # Rank's own slice of shards, split into args.n_chunks super-chunks
        my_shards = ep_shards[rank::world_size]
        chunk_groups = [my_shards[c :: args.n_chunks] for c in range(args.n_chunks)]

        for cg in chunk_groups:
            samples, l5_map = load_superchunk(cg, "train", tone_eval_ids, exp_trailing, l5_3b_paths, l5_3c_paths)
            if ddp:
                t_len = torch.tensor([len(samples)], device=device)
                dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
                min_n = int(t_len.item())
                samples = samples[:min_n]
            if len(samples) < args.batch_size:
                del samples, l5_map
                gc.collect()
                continue

            ds = ChunkBusDataset(samples, l5_map, tok_to_active, sil_l0, sil_l5, sil_active_idx)
            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_batch_125
            )
            for batch in loader:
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

            del loader, ds, samples, l5_map
            gc.collect()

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
                f"ep {ep:02d}/{args.epochs} ({time.time()-t0:5.1f}s) steps={n_b} lr={sched.get_last_lr()[0]:.2e} | "
                f"tr loss={tr_loss/denom:.3f} l5_ccos={tr_c5/denom:.4f} lex={100*tr_acc/denom:4.1f}% | "
                f"val loss={va_loss:.3f} l5_ccos={va_c5:.4f} l0_ccos={va_c0:.4f} lex={100*va_acc:4.1f}%"
                f"{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_val_ccos = va_c5
                dst = ckpt_dir / "best_ears_3c.pt"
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
            dist.barrier()

    if ddp:
        dist.destroy_process_group()
    if rank == 0:
        print(f"DONE Phase 3c ears training in {time.time()-t0:.1f}s | best val_l5_ccos={best_val_ccos:.4f}", flush=True)


if __name__ == "__main__":
    main()
