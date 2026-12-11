"""Track 3a-Mel Step 2: Direct Continuous Rectified Flow Talker on Frozen Inkling (L0+L18+L23+L23_prev) -> 100-bin Log-Mel -> Frozen Vocos-24kHz!

Phase-free, high-autocorrelation Log-Mel spectrogram target (93.75 Hz, exact charactr/vocos-mel-24khz features) trained on the
EXACT same 12,628 LJSpeech clips + exact same 200 val clips + exact same frozen NVFP4 Inkling coda states as Track 2b & 2c!

2-GPU DDP training:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29532 \
      -m inkling_duplex.phase3a_mel_train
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
    build_safe_attn_mask,
    update_ema,
)
from inkling_duplex.phase2b_train_flow_v2 import AdaLNZeroConvDiTBlock


class InklingMelFlowTalker(nn.Module):
    def __init__(
        self,
        ink_dim: int = 2304,
        mel_dim: int = 100,
        d_model: int = 512,
        n_dit_layers: int = 12,
        n_heads: int = 8,
    ):
        super().__init__()
        self.mel_dim = mel_dim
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

        # 2. Duration Predictor (93.75 Hz Mel frames)
        self.dur_blocks = nn.ModuleList([ConvNeXt1dBlock(d_model, kernel_size=5, mult=2, dropout=0.15) for _ in range(4)])
        self.dur_head = nn.Linear(d_model, 1)

        # 3. Frame Progress + Null CFG Conditioning
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))

        # 4. 12-Layer Hybrid Conv-DiT Rectified Flow Backbone over 100-bin Log-Mel
        self.time_emb = SinusoidalTimestep(d_model)
        self.dit_stem = nn.Conv1d(mel_dim + d_model, d_model, kernel_size=3, padding=1)
        self.dit_blocks = nn.ModuleList([AdaLNZeroConvDiTBlock(d_model, n_heads=n_heads, dropout=0.05) for _ in range(n_dit_layers)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.final_proj = nn.Linear(d_model, mel_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

        self.rope = RoPECaches(d_model // n_heads, max_len=2048)

    def encode_coda(
        self, l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor, tok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = l18.shape
        l23_prev = torch.cat([torch.zeros_like(l23[:, :1]), l23[:, :-1]], dim=1)
        h0, h18, h23, h23p = self.ln_l0(l0), self.ln_l18(l18), self.ln_l23(l23), self.ln_l23p(l23_prev)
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
                d_b = torch.full_like(d_b, 10)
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
                ld = math.log(d + 1.0) / 5.0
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        fm_err = (v_pred.float() - v_target.float()).pow(2).mean(dim=-1)
        fm_loss = (fm_err * frame_mask.float()).sum() / frame_mask.float().sum().clamp_min(1.0)
        return fm_loss + 0.25 * dur_loss, fm_loss, dur_loss

    @torch.inference_mode()
    def synthesize(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 32,
        cfg_scale: float = 2.0,
        cfg_rescale_phi: float = 0.7,
        sway: float = -0.5,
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
            if int(d_one.sum().item()) < 20:
                d_one = torch.full_like(d_one, 10)
            d_int = d_one.unsqueeze(0)

        cond_frame, fmask = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        null_frame = self.null_cond.expand(1, T, -1).to(cond_frame.dtype)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, T, self.mel_dim), generator=gen, device=device, dtype=cond_frame.dtype)

        u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        ts = u + sway * (np.cos(0.5 * np.pi * u) - 1.0 + u)
        ts[0], ts[-1] = 0.0, 1.0

        cond_pair = torch.cat([cond_frame, null_frame], dim=0)
        fmask_pair = torch.cat([fmask, fmask], dim=0)

        def vel_cfg(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
            if abs(cfg_scale - 1.0) < 1e-4:
                t_b = torch.full((1,), float(t_scalar), device=device, dtype=torch.float32)
                return self.predict_velocity(cur_x, t_b, cond_frame, fmask)
            x_pair = torch.cat([cur_x, cur_x], dim=0)
            t_b = torch.full((2,), float(t_scalar), device=device, dtype=torch.float32)
            v_c, v_u = self.predict_velocity(x_pair, t_b, cond_pair, fmask_pair).chunk(2, dim=0)
            v_cfg = v_u + cfg_scale * (v_c - v_u)
            if cfg_rescale_phi > 0.0:
                sc = v_c.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                sg = v_cfg.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                v_res = v_cfg.float() * (sc / sg)
                v_cfg = (cfg_rescale_phi * v_res + (1.0 - cfg_rescale_phi) * v_cfg.float()).to(v_c.dtype)
            return v_cfg

        for i in range(steps):
            t0_i, t1_i = float(ts[i]), float(ts[i + 1])
            dt = t1_i - t0_i
            v1 = vel_cfg(x, t0_i)
            v2 = vel_cfg(x + 0.5 * dt * v1, t0_i + 0.5 * dt)
            x = x + dt * v2

        return x[0].float(), d_int[0].cpu().tolist()


class MelDataset(Dataset):
    def __init__(self, items: list[dict], emb_table: torch.Tensor, mu_mel: torch.Tensor, std_mel: torch.Tensor):
        self.items = items
        self.emb = emb_table
        self.mu = mu_mel
        self.std = std_mel

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        l0 = self.emb[it["token_ids"].long()].float()
        x1 = (it["mel"].float() - self.mu) / self.std
        return {"l0": l0, "l18": it["l18"].float(), "l23": it["l23"].float(), "durs": it["durations"].long(), "x1": x1}


def collate_mel(batch: list[dict]) -> dict:
    B = len(batch)
    max_n = max(b["l18"].shape[0] for b in batch)
    max_t = max(b["x1"].shape[0] for b in batch)
    l0 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l18 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    l23 = torch.zeros((B, max_n, 2304), dtype=torch.float32)
    durs = torch.zeros((B, max_n), dtype=torch.long)
    tok_mask = torch.zeros((B, max_n), dtype=torch.bool)
    x1 = torch.zeros((B, max_t, 100), dtype=torch.float32)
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
    return {"l0": l0, "l18": l18, "l23": l23, "durs": durs, "tok_mask": tok_mask, "x1": x1, "frame_mask": frame_mask}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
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
    pmel = root / "data" / "phase3a_mel"
    ckpt_dir = pmel / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    if rank > 0:
        time.sleep(2.5 * rank)
    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    mel_pkg = torch.load(str(pmel / "mel_dataset.pt"), map_location="cpu", weights_only=False)
    coda_data = torch.load(str(p2b / "inkling_coda_v2.pt"), map_location="cpu", weights_only=False)
    mu_mel: torch.Tensor = mel_pkg["mu_mel"]
    std_mel: torch.Tensor = mel_pkg["std_mel"]

    train_all, val_all = [], []
    for rid, m_item in sorted(mel_pkg["data"].items()):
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
            "mel": m_item["mel"],
        }
        if m_item["split"] == "train":
            train_all.append(entry)
        elif m_item["split"] == "val":
            val_all.append(entry)
    del mel_pkg, coda_data

    my_train = train_all[rank::world_size]
    if rank == 0:
        print(f"Loaded Phase 3a-Mel (100-bin Vocos-24k) dataset: {len(train_all)} train ({len(my_train)}/rank), {len(val_all)} val | bs={args.batch_size}/gpu", flush=True)

    train_loader = DataLoader(MelDataset(my_train, emb_table, mu_mel, std_mel), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_mel, drop_last=True)
    val_loader = DataLoader(MelDataset(val_all, emb_table, mu_mel, std_mel), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_mel) if rank == 0 else None

    model = InklingMelFlowTalker().to(device)
    if rank == 0:
        print(f"InklingMelFlowTalker params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None

    ddp_model = DDP(model, device_ids=[local_rank]) if world_size > 1 else model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=0.025, betas=(0.9, 0.98))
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
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, fm_l, dur_l = ddp_model(
                    batch["l0"].to(device, non_blocking=True),
                    batch["l18"].to(device, non_blocking=True),
                    batch["l23"].to(device, non_blocking=True),
                    batch["tok_mask"].to(device, non_blocking=True),
                    batch["durs"].to(device, non_blocking=True),
                    batch["x1"].to(device, non_blocking=True),
                    batch["frame_mask"].to(device, non_blocking=True),
                    cfg_drop_prob=0.10,
                )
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

        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            if rank == 0:
                eval_net = ema_model if (ema_model is not None and gstep >= 300) else model
                eval_net.eval()
                v_fm, v_dur, vn = 0.0, 0.0, 0
                with torch.inference_mode():
                    for batch in val_loader:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, fl, dl = eval_net(
                                batch["l0"].to(device),
                                batch["l18"].to(device),
                                batch["l23"].to(device),
                                batch["tok_mask"].to(device),
                                batch["durs"].to(device),
                                batch["x1"].to(device),
                                batch["frame_mask"].to(device),
                                cfg_drop_prob=0.0,
                            )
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
                        "mu_mel": mu_mel,
                        "std_mel": std_mel,
                        "epoch": ep,
                        "val_fm": v_fm,
                        "val_dur": v_dur,
                    }
                    tmp = ckpt_dir / "best_mel_talker.pt.tmp"
                    torch.save(ckpt, str(tmp))
                    os.replace(tmp, ckpt_dir / "best_mel_talker.pt")
                print(
                    f"ep {ep:2d}/{args.epochs} ({time.time()-t0:6.1f}s) lr={sched.get_last_lr()[0]:.2e} | "
                    f"tr fm={tr_fm/n_b:.4f} dur={tr_dur/n_b:.4f} | val fm={v_fm:.4f} dur={v_dur:.4f}{tag}",
                    flush=True,
                )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
