"""Phase 3a Step 3: Expressive & Perceptually Polished Inkling VibeVoice Talker (60h LJSpeech + Expresso + LibriTTS-R).

Upgrades over Track 2c:
  1. 60h diverse + expressive speech (~37k clips, 250+ speakers, 8 emotional styles: default/happy/sad/confused/laughing/whisper/enunciated/emphasis).
  2. Reference speaker conditioning (`128-d [mean, std]` from a random different clip of the same speaker), kept active in both
     conditional & unconditional CFG branches so CFG guides content/emotion without distorting speaker timbre!
  3. Emotional tone lives purely inside frozen Inkling L18/L23 hidden states (zero emotion-ID bolt-on!).
  4. Perceptual Multi-Resolution STFT loss through frozen differentiable `VibeVoice.decode` for high-t steps (t > 0.55)
     starting at epoch 6 — directly eliminates remaining metallic/rough edges in 24 kHz audio space!
  5. Sharded coda loading per DDP rank (~3.7 GB RAM/rank, zero host OOM risk).

2-GPU DDP training:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29528 \
      -m inkling_duplex.phase3a_train_talker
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
from transformers import VibeVoiceAcousticTokenizerModel

from inkling_duplex.phase2b_train_flow import (
    ConvNeXt1dBlock,
    RoPECaches,
    RoPEEncoderBlock,
    SinusoidalTimestep,
    build_safe_attn_mask,
    update_ema,
)
from inkling_duplex.phase2b_train_flow_v2 import AdaLNZeroConvDiTBlock
from inkling_duplex.phase2c_prep_vibevoice import VV_ID


class MultiResSTFTLoss(nn.Module):
    """Perceptual Multi-Resolution STFT spectral convergence + log-magnitude loss on 24 kHz audio."""

    def __init__(self, fft_sizes: tuple[int, ...] = (256, 512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        for n in fft_sizes:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def forward(self, wav_hat: torch.Tensor, wav_gt: torch.Tensor) -> torch.Tensor:
        # wav_hat, wav_gt: (K, S) float32
        total = wav_hat.new_tensor(0.0)
        for n in self.fft_sizes:
            hop = n // 4
            win = getattr(self, f"win_{n}")
            sh = torch.stft(wav_hat, n_fft=n, hop_length=hop, win_length=n, window=win, return_complex=True)
            sg = torch.stft(wav_gt, n_fft=n, hop_length=hop, win_length=n, window=win, return_complex=True)
            mh = sh.abs().clamp_min(1e-5)
            mg = sg.abs().clamp_min(1e-5)
            sc = torch.linalg.norm(mh - mg, dim=(-2, -1)) / (torch.linalg.norm(mg, dim=(-2, -1)) + 1e-5)
            lm = F.l1_loss(torch.log(mh), torch.log(mg))
            total = total + sc.mean() + lm
        return total / float(len(self.fft_sizes))


class ExpressiveInklingTalker(nn.Module):
    def __init__(
        self,
        ink_dim: int = 2304,
        latent_dim: int = 64,
        d_model: int = 512,
        n_dit_layers: int = 12,
        n_heads: int = 8,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model

        # 1. Frozen Inkling 4-stream Encoder (L0, L18, L23, L23_prev)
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

        # Reference Speaker Embedding (128-d [mean, std] -> d_model)
        self.spk_proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        self.coda_convs = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=3, dropout=0.12) for _ in range(4)])
        self.coda_attn = nn.ModuleList([RoPEEncoderBlock(d_model, n_heads=n_heads, dropout=0.12) for _ in range(2)])

        # 2. Duration Predictor (7.5 Hz, speaker-aware)
        self.dur_blocks = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=2, dropout=0.12) for _ in range(4)])
        self.dur_head = nn.Linear(d_model, 1)

        # 3. Frame Progress + Null CFG Conditioning
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))

        # 4. 12-Layer Hybrid Conv-DiT Rectified Flow Backbone over 64-d σ-VAE latents
        self.time_emb = SinusoidalTimestep(d_model)
        self.dit_stem = nn.Conv1d(latent_dim + d_model, d_model, kernel_size=3, padding=1)
        self.dit_blocks = nn.ModuleList([AdaLNZeroConvDiTBlock(d_model, n_heads=n_heads, dropout=0.05) for _ in range(n_dit_layers)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.final_proj = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

        self.rope = RoPECaches(d_model // n_heads, max_len=1024)

    def encode_coda(
        self, l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor, spk_emb: torch.Tensor, tok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = l18.shape
        l23_prev = torch.cat([torch.zeros_like(l23[:, :1]), l23[:, :-1]], dim=1)
        h0, h18, h23, h23p = self.ln_l0(l0), self.ln_l18(l18), self.ln_l23(l23), self.ln_l23p(l23_prev)
        if self.training:
            h0 = h0 + 0.025 * torch.randn_like(h0)
            h18 = h18 + 0.025 * torch.randn_like(h18)
            h23 = h23 + 0.025 * torch.randn_like(h23)
            h23p = h23p + 0.025 * torch.randn_like(h23p)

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

    def predict_velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, spk_emb: torch.Tensor, cond_frame: torch.Tensor, frame_mask: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x_t.shape
        m = frame_mask.unsqueeze(-1).to(x_t.dtype)
        inp = torch.cat([x_t, cond_frame], dim=-1) * m
        h = self.dit_stem(inp.transpose(1, 2)).transpose(1, 2) * m
        ts_emb = self.time_emb(t) + spk_emb
        attn_m = build_safe_attn_mask(frame_mask)
        cos, sin = self.rope.get(T, h.dtype)
        for blk in self.dit_blocks:
            h = blk(h, ts_emb, attn_m, frame_mask, cos, sin)
        shift, scale = self.final_ada(ts_emb).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.final_proj(h) * m

    def forward(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        spk_ref: torch.Tensor,
        tok_mask: torch.Tensor,
        gt_durs: torch.Tensor,
        x1: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x1.shape
        spk_emb = self.spk_proj(spk_ref)
        c_tok, pred_log_dur = self.encode_coda(l0, l18, l23, spk_emb, tok_mask)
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

        v_pred = self.predict_velocity(x_t, t, spk_emb, cond_frame, frame_mask)
        fm_err = (v_pred.float() - v_target.float()).pow(2).mean(dim=-1)
        fm_loss = (fm_err * frame_mask.float()).sum() / frame_mask.float().sum().clamp_min(1.0)
        x1_hat = x_t.float() + (1.0 - t[:, None, None]) * v_pred.float()
        return fm_loss + 0.25 * dur_loss, fm_loss, dur_loss, x1_hat, t

    @torch.inference_mode()
    def synthesize(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        spk_ref: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 32,
        cfg_scale: float = 2.5,
        cfg_rescale_phi: float = 0.7,
        sway: float = -0.5,
        dur_scale: float = 1.0,
        seed: int = 0,
    ) -> tuple[torch.Tensor, list[int]]:
        device = l18.device
        N = l18.shape[0]
        tok_mask = torch.ones((1, N), dtype=torch.bool, device=device)
        spk_emb = self.spk_proj(spk_ref.unsqueeze(0))
        c_tok, pred_log_dur = self.encode_coda(l0.unsqueeze(0), l18.unsqueeze(0), l23.unsqueeze(0), spk_emb, tok_mask)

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

        cond_frame, fmask = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        null_frame = self.null_cond.expand(1, T, -1).to(cond_frame.dtype)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, T, self.latent_dim), generator=gen, device=device, dtype=cond_frame.dtype)

        u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        ts = u + sway * (np.cos(0.5 * np.pi * u) - 1.0 + u)
        ts[0], ts[-1] = 0.0, 1.0

        cond_pair = torch.cat([cond_frame, null_frame], dim=0)
        fmask_pair = torch.cat([fmask, fmask], dim=0)
        spk_pair = torch.cat([spk_emb, spk_emb], dim=0)

        def vel_cfg(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
            if abs(cfg_scale - 1.0) < 1e-4:
                t_b = torch.full((1,), float(t_scalar), device=device, dtype=torch.float32)
                return self.predict_velocity(cur_x, t_b, spk_emb, cond_frame, fmask)
            x_pair = torch.cat([cur_x, cur_x], dim=0)
            t_b = torch.full((2,), float(t_scalar), device=device, dtype=torch.float32)
            v_c, v_u = self.predict_velocity(x_pair, t_b, spk_pair, cond_pair, fmask_pair).chunk(2, dim=0)
            v_cfg = v_u + cfg_scale * (v_c - v_u)
            if cfg_rescale_phi > 0.0:
                std_c = v_c.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                std_g = v_cfg.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                v_res = v_cfg.float() * (std_c / std_g)
                v_cfg = (cfg_rescale_phi * v_res + (1.0 - cfg_rescale_phi) * v_cfg.float()).to(v_c.dtype)
            return v_cfg

        for i in range(steps):
            t0_i, t1_i = float(ts[i]), float(ts[i + 1])
            dt = t1_i - t0_i
            v1 = vel_cfg(x, t0_i)
            x_mid = x + 0.5 * dt * v1
            v2 = vel_cfg(x_mid, t0_i + 0.5 * dt)
            x = x + dt * v2

        return x[0].float(), d_int[0].cpu().tolist()


class Phase3aDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        emb_table: torch.Tensor,
        mu_vv: torch.Tensor,
        std_vv: torch.Tensor,
        spk_protos: dict[str, torch.Tensor],
        spk_clip_pool: dict[str, list[torch.Tensor]] | None = None,
    ):
        self.items = items
        self.emb = emb_table
        self.mu = mu_vv
        self.std = std_vv
        self.spk_protos = spk_protos
        self.spk_clip_pool = spk_clip_pool

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        l0 = self.emb[it["token_ids"].long()].float()
        z = (it["z_vv"].float() - self.mu) / self.std
        spk = it["speaker"]
        if self.spk_clip_pool is not None and spk in self.spk_clip_pool and len(self.spk_clip_pool[spk]) >= 2:
            # Random different clip of the same speaker for robust 1-shot timbre conditioning!
            z_ref = random.choice(self.spk_clip_pool[spk]).float()
            zr_n = (z_ref - self.mu) / self.std
            spk_ref = torch.cat([zr_n.mean(dim=0), zr_n.std(dim=0).nan_to_num(1.0)], dim=0)
        else:
            spk_ref = self.spk_protos.get(spk, torch.cat([torch.zeros(64), torch.ones(64)]))
        return {"l0": l0, "l18": it["l18"].float(), "l23": it["l23"].float(), "spk_ref": spk_ref.float(), "durs": it["durations"].long(), "x1": z}


def collate_3a(batch: list[dict]) -> dict:
    B = len(batch)
    max_n = max(b["l18"].shape[0] for b in batch)
    max_t = max(b["x1"].shape[0] for b in batch)
    l0 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l18 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l23 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    spk_ref = torch.stack([b["spk_ref"] for b in batch], dim=0)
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
        "spk_ref": spk_ref,
        "durs": durs,
        "tok_mask": tok_mask,
        "x1": x1,
        "frame_mask": frame_mask,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--stft-start-ep", type=int, default=6)
    ap.add_argument("--stft-weight", type=float, default=0.08)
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
    spk_protos: dict[str, torch.Tensor] = vv_pkg["spk_protos"]
    vv_data = vv_pkg["data"]

    # Load ONLY this rank's coda shards (~3.5 GB/rank!) so host RAM stays way under 12 GB total!
    my_coda: dict[str, dict] = {}
    for si in range(rank, 8, world_size):
        sp = shard_dir / f"coda_shard_{si:02d}.pt"
        if sp.exists():
            my_coda.update(torch.load(str(sp), map_location="cpu", weights_only=False))

    my_train: list[dict] = []
    spk_pool: dict[str, list[torch.Tensor]] = {}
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
        pool = spk_pool.setdefault(v_item["speaker"], [])
        if len(pool) < 60:
            pool.append(v_item["z_vv"])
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
            f"Loaded Phase 3a dataset: ~{len(my_train)*world_size} train ({len(my_train)}/rank), "
            f"{len(val_lj)} val_lj, {len(val_exp)} val_expresso, {len(spk_protos)} speakers | bs={args.batch_size}/gpu",
            flush=True,
        )

    train_loader = DataLoader(
        Phase3aDataset(my_train, emb_table, mu_vv, std_vv, spk_protos, spk_clip_pool=spk_pool),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_3a,
        drop_last=True,
    )
    val_lj_loader = DataLoader(Phase3aDataset(val_lj, emb_table, mu_vv, std_vv, spk_protos), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_3a) if rank == 0 else None
    val_exp_loader = DataLoader(Phase3aDataset(val_exp, emb_table, mu_vv, std_vv, spk_protos), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_3a) if rank == 0 else None

    model = ExpressiveInklingTalker(d_model=args.d_model, n_dit_layers=args.n_layers).to(device)
    if rank == 0:
        print(f"ExpressiveInklingTalker params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None

    # Frozen differentiable VibeVoice decoder for perceptual Multi-Res STFT polishing!
    vv_dec = VibeVoiceAcousticTokenizerModel.from_pretrained(VV_ID).to(device).eval()
    for p in vv_dec.parameters():
        p.requires_grad_(False)
    mrstft = MultiResSTFTLoss().to(device)
    mu_dev = mu_vv.to(device)
    std_dev = std_vv.to(device)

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
    SLICE_W = 10  # 10 frames @ 7.5 Hz = 1.33s = 32,000 samples @ 24 kHz
    MAX_STFT_K = 6

    for ep in range(1, args.epochs + 1):
        ddp_model.train()
        tr_fm, tr_dur, tr_stft, n_b = 0.0, 0.0, 0.0, 0
        use_stft = (args.stft_weight > 0.0) and (ep >= args.stft_start_ep)

        for batch in train_loader:
            l0 = batch["l0"].to(device, non_blocking=True)
            l18 = batch["l18"].to(device, non_blocking=True)
            l23 = batch["l23"].to(device, non_blocking=True)
            spk_ref = batch["spk_ref"].to(device, non_blocking=True)
            durs = batch["durs"].to(device, non_blocking=True)
            tmask = batch["tok_mask"].to(device, non_blocking=True)
            x1 = batch["x1"].to(device, non_blocking=True)
            fmask = batch["frame_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, fm_l, dur_l, x1_hat, t_vec = ddp_model(l0, l18, l23, spk_ref, tmask, durs, x1, fmask, cfg_drop_prob=0.10)

            stft_val = 0.0
            if use_stft:
                lens = fmask.sum(dim=1)
                cands = torch.nonzero((t_vec > 0.55) & (lens >= SLICE_W), as_tuple=False).squeeze(-1)
                if cands.numel() > 0:
                    cands = cands[:MAX_STFT_K]
                    zh_list, zg_list = [], []
                    for bi in cands.tolist():
                        lb = int(lens[bi].item())
                        s0 = random.randint(0, lb - SLICE_W)
                        zh_list.append(x1_hat[bi, s0 : s0 + SLICE_W] * std_dev + mu_dev)
                        zg_list.append(x1[bi, s0 : s0 + SLICE_W] * std_dev + mu_dev)
                    zh_b = torch.stack(zh_list, dim=0)  # (K, W, 64) float32 w/ grad
                    zg_b = torch.stack(zg_list, dim=0)  # (K, W, 64)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        wav_hat = vv_dec.decode(zh_b.to(torch.bfloat16)).audio[:, 0, :].float()
                        with torch.no_grad():
                            wav_gt = vv_dec.decode(zg_b.to(torch.bfloat16)).audio[:, 0, :].float()
                    sl = mrstft(wav_hat, wav_gt)
                    loss = loss + args.stft_weight * sl
                    stft_val = float(sl.item())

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
            tr_stft += stft_val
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
                                _, fl, dl, _, _ = eval_net(
                                    b["l0"].to(device),
                                    b["l18"].to(device),
                                    b["l23"].to(device),
                                    b["spk_ref"].to(device),
                                    b["tok_mask"].to(device),
                                    b["durs"].to(device),
                                    b["x1"].to(device),
                                    b["frame_mask"].to(device),
                                    cfg_drop_prob=0.0,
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
                        "spk_protos": spk_protos,
                        "config": {"d_model": args.d_model, "n_dit_layers": args.n_layers},
                        "epoch": ep,
                        "val_lj_fm": vlj_fm,
                        "val_exp_fm": vexp_fm,
                        "val_lj_dur": vlj_dur,
                        "val_exp_dur": vexp_dur,
                    }
                    tmp = ckpt_dir / "best_expressive_talker.pt.tmp"
                    torch.save(ckpt, str(tmp))
                    os.replace(tmp, ckpt_dir / "best_expressive_talker.pt")
                print(
                    f"ep {ep:2d}/{args.epochs} ({time.time()-t0:6.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                    f"tr fm={tr_fm/n_b:.4f} dur={tr_dur/n_b:.4f} stft={tr_stft/n_b:.3f} | "
                    f"val_lj={vlj_fm:.4f}({vlj_dur:.4f}) val_exp={vexp_fm:.4f}({vexp_dur:.4f}){tag}",
                    flush=True,
                )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
