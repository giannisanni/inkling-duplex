"""Fish Speech 1.5 Zero-Text Rosetta Stone Adapter Training (GPU 2).

Maps frozen Inkling-2-Mini post-loop hidden states `(L18, L23)` [T_ink, 4608] directly into
frozen `fishaudio/fish-speech-1.5`'s continuous `1024-d` input embedding space [T_fish, 1024]
via a ~18M nonlinear Cross-Attention Seq2Seq Latent Translator.

At inference time: ZERO text, ZERO tokenizer, ZERO argmax/discrete IDs ever cross from Inkling
to Fish Speech! Continuous `1024-d` vectors are injected directly into Fish Speech's Dual-AR
transformer (`inputs_embeds`), inheriting Fish Speech's 720,000+ hours of pronunciation while
preserving strict zero-text latent-bus integrity!

Trains on our existing `data/phase4b/coda_shards/` (~75k diverse Emilia-YODAS + LibriTTS-R + Jenny clips)
in ~12-15 min on a single RTX 4060 Ti (GPU 2).
"""

from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import math
import os
import time
from pathlib import Path

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

INK_MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
FISH_PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def load_fish_tokenizer(fish_dir: Path) -> tuple[tiktoken.Encoding, dict[str, int]]:
    lines = (fish_dir / "tokenizer.tiktoken").read_text().splitlines()
    ranks = {base64.b64decode(t): int(r) for t, r in (l.split() for l in lines if l)}
    spec = json.loads((fish_dir / "special_tokens.json").read_text())
    enc = tiktoken.Encoding(name="fish15", pat_str=FISH_PAT, mergeable_ranks=ranks, special_tokens=spec)
    return enc, spec


class FishRosettaAdapter(nn.Module):
    """Nonlinear Cross-Attention Seq2Seq Latent Translator: Inkling (L18, L23) -> Fish 1.5 continuous 1024-d embeds."""

    def __init__(
        self,
        d_ink: int = 2304,
        d_fish: int = 1024,
        d_model: int = 768,
        n_enc_layers: int = 4,
        n_dec_layers: int = 4,
        n_heads: int = 8,
        ffn_dim: int = 2048,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_fish = d_fish
        self.d_model = d_model
        self.max_len = max_len

        self.ln18 = nn.LayerNorm(d_ink)
        self.ln23 = nn.LayerNorm(d_ink)
        self.enc_in = nn.Linear(d_ink * 2, d_model)
        self.enc_pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers)
        self.enc_norm = nn.LayerNorm(d_model)

        self.bos_embed = nn.Parameter(torch.randn(1, 1, d_fish) * 0.02)
        self.dec_in = nn.Linear(d_fish, d_model)
        self.dec_pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)

        self.out_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_fish),
        )
        self.out_stop = nn.Linear(d_model, 1)

    def encode(self, l18: torch.Tensor, l23: torch.Tensor, src_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        t = l18.shape[1]
        x = torch.cat([self.ln18(l18), self.ln23(l23)], dim=-1)
        x = self.enc_in(x) + self.enc_pos[:, :t, :]
        h = self.encoder(x, src_key_padding_mask=src_pad_mask)
        return self.enc_norm(h)

    def forward(
        self,
        l18: torch.Tensor,
        l23: torch.Tensor,
        src_pad_mask: torch.Tensor,
        tgt_fish_embeds: torch.Tensor,
        tgt_pad_mask: torch.Tensor,
        noise_std: float = 0.02,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced forward pass with slight Gaussian noise on prev continuous embeds for rollout stability."""
        mem = self.encode(l18, l23, src_pad_mask)
        B, T_tgt, _ = tgt_fish_embeds.shape
        bos = self.bos_embed.expand(B, 1, -1)
        prev = torch.cat([bos, tgt_fish_embeds[:, :-1, :]], dim=1)
        if self.training and noise_std > 0.0:
            prev = prev + torch.randn_like(prev) * noise_std

        y = self.dec_in(prev) + self.dec_pos[:, :T_tgt, :]
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T_tgt, device=y.device, dtype=torch.bool)
        dec_h = self.decoder(
            y,
            mem,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        dec_h = self.dec_norm(dec_h)
        hat_e = self.out_embed(dec_h)
        stop_logits = self.out_stop(dec_h).squeeze(-1)
        return hat_e, stop_logits

    @torch.inference_mode()
    def translate(
        self,
        l18: torch.Tensor,
        l23: torch.Tensor,
        max_steps: int | None = None,
        stop_thresh: float = 0.5,
    ) -> torch.Tensor:
        """Pure continuous zero-text autoregressive rollout: Inkling (L18, L23) -> Fish 1.5 continuous [1, T_fish, 1024]."""
        device = l18.device
        t_ink = l18.shape[1]
        if max_steps is None:
            max_steps = min(self.max_len, max(4, int(t_ink * 1.8) + 8))
        mem = self.encode(l18, l23, src_pad_mask=None)
        prev_seq = self.bos_embed.expand(1, 1, -1)
        outs: list[torch.Tensor] = []

        for step in range(max_steps):
            cur_len = prev_seq.shape[1]
            y = self.dec_in(prev_seq) + self.dec_pos[:, :cur_len, :]
            causal_mask = nn.Transformer.generate_square_subsequent_mask(cur_len, device=device, dtype=torch.bool)
            dec_h = self.dec_norm(self.decoder(y, mem, tgt_mask=causal_mask))
            last_h = dec_h[:, -1:, :]
            next_e = self.out_embed(last_h)  # [1, 1, 1024]
            stop_p = torch.sigmoid(self.out_stop(last_h)).item()
            outs.append(next_e)
            if stop_p >= stop_thresh and step >= max(1, int(t_ink * 0.45)):
                break
            prev_seq = torch.cat([prev_seq, next_e], dim=1)

        return torch.cat(outs, dim=1)


class RosettaCodaDataset(Dataset):
    """Loads subset of Phase 4b coda_shards into RAM (<8 GB) paired with exact Fish 1.5 token IDs."""

    def __init__(
        self,
        coda_dir: Path,
        ink_tok,
        fish_enc: tiktoken.Encoding,
        split: str,
        max_shards: int = 16,
        max_len: int = 160,
    ):
        self.items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.seen_fish_ids: set[int] = set()
        shards = sorted(glob.glob(str(coda_dir / "coda_*.pt")))[:max_shards]
        for sp in shards:
            sh = torch.load(sp, map_location="cpu", weights_only=False)
            for cid, d in sh.items():
                h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
                is_val = (h % 50) == 0
                if (split == "val" and not is_val) or (split == "train" and is_val):
                    continue
                l18 = d["l18"]
                l23 = d["l23"]
                t_ink = int(l18.shape[0])
                if t_ink < 2 or t_ink > max_len:
                    continue
                raw_text = ink_tok.decode(d["token_ids"].tolist(), skip_special_tokens=True)
                if not raw_text.strip():
                    continue
                f_ids = fish_enc.encode(raw_text, allowed_special=set())
                if len(f_ids) < 2 or len(f_ids) > max_len:
                    continue
                self.items.append((l18, l23, torch.tensor(f_ids, dtype=torch.long)))
                self.seen_fish_ids.update(f_ids)
            del sh

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.items[idx]


def collate_rosetta(batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict:
    B = len(batch)
    max_s = max(x[0].shape[0] for x in batch)
    max_t = max(x[2].shape[0] for x in batch)

    l18 = torch.zeros((B, max_s, 2304), dtype=torch.float16)
    l23 = torch.zeros((B, max_s, 2304), dtype=torch.float16)
    src_pad = torch.ones((B, max_s), dtype=torch.bool)

    fish_ids = torch.zeros((B, max_t), dtype=torch.long)
    tgt_pad = torch.ones((B, max_t), dtype=torch.bool)
    stop_tgt = torch.zeros((B, max_t), dtype=torch.float32)

    for i, (a18, a23, fids) in enumerate(batch):
        s = a18.shape[0]
        t = fids.shape[0]
        l18[i, :s] = a18
        l23[i, :s] = a23
        src_pad[i, :s] = False
        fish_ids[i, :t] = fids
        tgt_pad[i, :t] = False
        stop_tgt[i, t - 1] = 1.0

    return {
        "l18": l18,
        "l23": l23,
        "src_pad": src_pad,
        "fish_ids": fish_ids,
        "tgt_pad": tgt_pad,
        "stop_tgt": stop_tgt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-shards", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    fish_dir = root / "data" / "fish15"
    coda_dir = root / "data" / "phase4b" / "coda_shards"
    out_dir = root / "data" / "fish15" / "rosetta_ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Fish 1.5 embeddings & tokenizer...", flush=True)
    fish_sd = torch.load(str(fish_dir / "model.pth"), map_location="cpu", weights_only=True)
    fish_emb_weight = fish_sd["embeddings.weight"].float().to(device)  # [102048, 1024]
    del fish_sd
    fish_enc, _ = load_fish_tokenizer(fish_dir)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    print(f"Loading Phase 4b coda shards (max_shards={args.max_shards})...", flush=True)
    train_ds = RosettaCodaDataset(coda_dir, ink_tok, fish_enc, "train", max_shards=args.max_shards)
    val_ds = RosettaCodaDataset(coda_dir, ink_tok, fish_enc, "val", max_shards=args.max_shards)

    active_fish_ids = sorted(train_ds.seen_fish_ids | val_ds.seen_fish_ids)
    fish_to_active = {tid: i for i, tid in enumerate(active_fish_ids)}
    active_ids_t = torch.tensor(active_fish_ids, dtype=torch.long, device=device)
    active_emb_u = F.normalize(fish_emb_weight[active_ids_t], dim=-1)  # [V_act, 1024]
    print(
        f"Loaded Rosetta dataset: train={len(train_ds)}, val={len(val_ds)}, "
        f"active_fish_vocab={len(active_fish_ids)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, collate_fn=collate_rosetta)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=1, collate_fn=collate_rosetta)

    model = FishRosettaAdapter().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FishRosettaAdapter: {n_params / 1e6:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = args.epochs * len(train_loader)
    warmup = max(50, int(0.05 * total_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    emb_std = float(fish_emb_weight[active_ids_t].std().item())
    print(f"Fish embedding std={emb_std:.4f}", flush=True)

    # Map full fish IDs -> active indices via LUT on GPU
    lut = torch.full((fish_emb_weight.shape[0],), -100, dtype=torch.long, device=device)
    for tid, ai in fish_to_active.items():
        lut[tid] = ai

    best_val_cos = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = tr_cos = tr_acc = 0.0
        nb = 0
        for batch in train_loader:
            l18 = batch["l18"].to(device, non_blocking=True)
            l23 = batch["l23"].to(device, non_blocking=True)
            src_pad = batch["src_pad"].to(device, non_blocking=True)
            fids = batch["fish_ids"].to(device, non_blocking=True)
            tgt_pad = batch["tgt_pad"].to(device, non_blocking=True)
            stop_tgt = batch["stop_tgt"].to(device, non_blocking=True)

            tgt_e = fish_emb_weight[fids]  # [B, T, 1024]
            valid = ~tgt_pad

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hat_e, stop_logits = model(l18, l23, src_pad, tgt_e, tgt_pad, noise_std=emb_std * 0.35)
                h_v = hat_e[valid].float()
                t_v = tgt_e[valid].float()
                cos = F.cosine_similarity(h_v, t_v, dim=-1)
                loss_cos = (1.0 - cos).mean()
                loss_l1 = F.smooth_l1_loss(h_v, t_v, beta=0.05) * 10.0

                # Lexical sharpening InfoNCE against active Fish vocabulary (training-only!)
                act_cls = lut[fids[valid]]
                logits_v = (F.normalize(h_v, dim=-1) @ active_emb_u.T) * 18.0
                loss_ce = F.cross_entropy(logits_v, act_cls, ignore_index=-100)

                loss_stop = F.binary_cross_entropy_with_logits(stop_logits[valid].float(), stop_tgt[valid].float())
                loss = loss_cos + loss_l1 + 0.35 * loss_ce + 0.3 * loss_stop

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                pred_cls = logits_v.argmax(dim=-1)
                acc = (pred_cls == act_cls).float().mean().item()
            tr_loss += float(loss.item())
            tr_cos += float(cos.mean().item())
            tr_acc += acc
            nb += 1

        model.eval()
        va_cos = va_acc = va_stop = 0.0
        vn = 0
        with torch.inference_mode():
            for batch in val_loader:
                l18 = batch["l18"].to(device)
                l23 = batch["l23"].to(device)
                src_pad = batch["src_pad"].to(device)
                fids = batch["fish_ids"].to(device)
                tgt_pad = batch["tgt_pad"].to(device)
                stop_tgt = batch["stop_tgt"].to(device)
                tgt_e = fish_emb_weight[fids]
                valid = ~tgt_pad
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hat_e, stop_logits = model(l18, l23, src_pad, tgt_e, tgt_pad, noise_std=0.0)
                h_v = hat_e[valid].float()
                t_v = tgt_e[valid].float()
                cos = F.cosine_similarity(h_v, t_v, dim=-1).mean().item()
                act_cls = lut[fids[valid]]
                logits_v = (F.normalize(h_v, dim=-1) @ active_emb_u.T) * 18.0
                acc = (logits_v.argmax(dim=-1) == act_cls).float().mean().item()
                sp = ((torch.sigmoid(stop_logits[valid]) > 0.5).float() == stop_tgt[valid]).float().mean().item()
                va_cos += cos
                va_acc += acc
                va_stop += sp
                vn += 1

        va_cos /= max(1, vn)
        va_acc /= max(1, vn)
        va_stop /= max(1, vn)
        is_best = va_cos > best_val_cos
        print(
            f"ep {ep:02d}/{args.epochs} ({time.time()-t0:5.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
            f"tr loss={tr_loss/nb:.3f} cos={tr_cos/nb:.4f} nn_acc={100*tr_acc/nb:4.1f}% | "
            f"val cos={va_cos:.4f} nn_acc={100*va_acc:4.1f}% stop={100*va_stop:4.1f}%"
            f"{' *BEST*' if is_best else ''}",
            flush=True,
        )
        if is_best:
            best_val_cos = va_cos
            dst = out_dir / "best_fish_rosetta.pt"
            tmp = dst.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "val_cos": va_cos,
                    "val_nn_acc": va_acc,
                    "val_stop_acc": va_stop,
                },
                str(tmp),
            )
            os.replace(tmp, dst)

    print(f"DONE Fish 1.5 Rosetta Stone training in {time.time()-t0:.1f}s | best val_cos={best_val_cos:.4f}", flush=True)


if __name__ == "__main__":
    main()
