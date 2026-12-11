"""Phase 4b Step 3 & 4: Speaker-Locked Wide-Vocab Causal AR 64ms Mel-Patch Talker (3-GPU DDP).

Upgrades Phase 4 (`CausalARMelPatchTalker`) with TWO major wins:
  1. Persistent Speaker Timbre Lock (`PrefixTimbrePooler` -> injected into EVERY speech token AND EVERY MAR Flow AdaLN layer,
     and kept active in BOTH conditional & unconditional CFG branches -> ZERO speaker drift even on 60s+ poems!).
  2. Multi-root ~150h training corpus combining:
       - Phase 4 studio conversational shards (47.5h Expresso-Conv + Expresso-Read + DailyTalk)
       - Phase 4b wide-vocab + spontaneous shards (Emilia-YODAS DNSMOS>=3.25 + LibriTTS-R clean-100 + Jenny 28h)
  3. Zero-initialized speaker-lock gates allow exact warm-start from Phase 4 `best_stage1.pt` (`strict=False`)!
  4. Dual Stage 2 specialist heads:
       - `--stage 2 --speaker expresso_ex04` -> `data/phase4b/ckpts/best_p4b_ex04.pt`
       - `--stage 2 --speaker jenny`         -> `data/phase4b/ckpts/best_p4b_jenny.pt`
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from inkling_duplex.phase4_prep_data import PATCH_FRAMES
from inkling_duplex.phase4_train_ar_mel import (
    MEL_BINS,
    PATCH_DIM,
    REF_PATCHES,
    AdaLNResMLPBlock,
    CausalARBlock,
    CodaBlock,
    RotaryEmbedding,
    SinusoidalTimeEmb,
    build_causal_valid_mask,
    collate_p4,
)


class PrefixTimbrePooler(nn.Module):
    """Attention-pools a 2.05s studio voice prefix (B, P, 600) into a permanent timbre anchor (B, d_model)."""

    def __init__(self, patch_dim: int = PATCH_DIM, d_model: int = 768):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(patch_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.attn_score = nn.Linear(d_model, 1)
        self.ar_out = nn.Linear(d_model, d_model)
        # Zero-init residual projection so warm-starting from Phase 4 Stage 1 starts identically!
        nn.init.zeros_(self.ar_out.weight)
        nn.init.zeros_(self.ar_out.bias)

    def forward(self, z_prefix: torch.Tensor, prefix_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # z_prefix: (B, P, 600)
        h = self.proj(z_prefix)
        scores = self.attn_score(h).squeeze(-1)  # (B, P)
        if prefix_mask is not None:
            # Guard against all-False mask
            safe_mask = prefix_mask.clone()
            empty = ~safe_mask.any(dim=-1)
            if empty.any():
                safe_mask[empty, 0] = True
            scores = scores.masked_fill(~safe_mask, -1e4)
        w = torch.softmax(scores.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)  # (B, d_model)
        return pooled, self.ar_out(pooled)


class MARMelPatchFlowHeadV2(nn.Module):
    """Per-step 6-layer AdaLN-Zero ResMLP conditioned on AR state h_t + persistent speaker timbre spk_vec."""

    def __init__(self, patch_dim: int = PATCH_DIM, d_ar: int = 768, d_mlp: int = 1024, n_layers: int = 6):
        super().__init__()
        self.x_in = nn.Linear(patch_dim, d_mlp)
        self.c_in = nn.Linear(d_ar, d_mlp)
        self.spk_in = nn.Linear(d_ar, d_mlp)
        nn.init.zeros_(self.spk_in.weight)
        nn.init.zeros_(self.spk_in.bias)
        self.t_emb = SinusoidalTimeEmb(d_mlp)
        self.blocks = nn.ModuleList([AdaLNResMLPBlock(d_mlp) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_mlp, elementwise_affine=False)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_mlp, 2 * d_mlp))
        nn.init.zeros_(self.out_ada[-1].weight)
        nn.init.zeros_(self.out_ada[-1].bias)
        self.out_proj = nn.Linear(d_mlp, patch_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, h_ar: torch.Tensor, spk_vec: torch.Tensor) -> torch.Tensor:
        cond = self.c_in(h_ar) + self.spk_in(spk_vec) + self.t_emb(t)
        h = self.x_in(x_t)
        for blk in self.blocks:
            h = blk(h, cond)
        sh, sc = self.out_ada(cond).chunk(2, dim=-1)
        return self.out_proj(self.out_norm(h) * (1.0 + sc) + sh)


class CausalARMelPatchTalkerV2(nn.Module):
    """Speaker-Locked Streaming 15.625 Hz (64ms/patch) Causal AR + Cross-Attn + MAR Flow Talker."""

    def __init__(
        self,
        d_ink: int = 2304,
        d_model: int = 768,
        n_coda_layers: int = 4,
        n_ar_layers: int = 8,
        n_heads: int = 12,
        d_mlp: int = 1024,
        n_mlp_layers: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_dim = PATCH_DIM

        # 1. Frozen Inkling Coda Encoder (L0 + L18 + L23 + L23_prev)
        self.ln0 = nn.LayerNorm(d_ink)
        self.ln18 = nn.LayerNorm(d_ink)
        self.ln23 = nn.LayerNorm(d_ink)
        self.ln23p = nn.LayerNorm(d_ink)
        self.coda_in = nn.Linear(4 * d_ink, d_model)
        self.coda_blocks = nn.ModuleList([CodaBlock(d_model, n_heads) for _ in range(n_coda_layers)])
        self.coda_norm = nn.LayerNorm(d_model)
        self.dur_head = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model, 1, kernel_size=1),
        )

        # 2. Local Progress + Audio Patch Projections + Persistent Timbre Pooler + CFG Nulls
        self.prog_proj = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.audio_in = nn.Sequential(nn.Linear(PATCH_DIM, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.timbre_pool = PrefixTimbrePooler(PATCH_DIM, d_model)
        self.bos_audio = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.prefix_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.speech_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.null_cond = nn.Parameter(torch.zeros(1, 1, d_model))
        self.null_coda = nn.Parameter(torch.zeros(1, 1, d_model))

        # 3. 8-Layer Causal AR Backbone with Cross-Attention to full Inkling Coda on odd layers
        self.rope = RotaryEmbedding(d_model // n_heads, max_len=2048)
        self.ar_blocks = nn.ModuleList(
            [CausalARBlock(d_model, n_heads, use_cross_attn=(i % 2 == 1)) for i in range(n_ar_layers)]
        )
        self.ar_norm = nn.LayerNorm(d_model)

        # 4. Speaker-Locked Per-Patch MAR Flow Matching Head
        self.flow_head = MARMelPatchFlowHeadV2(PATCH_DIM, d_model, d_mlp, n_mlp_layers)

    def encode_coda(
        self, l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor, tok_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l23_prev = torch.cat([torch.zeros_like(l23[:, :1]), l23[:, :-1]], dim=1)
        x = torch.cat([self.ln0(l0), self.ln18(l18), self.ln23(l23), self.ln23p(l23_prev)], dim=-1)
        x = self.coda_in(x) * tok_mask.unsqueeze(-1).to(x.dtype)
        cos, sin = self.rope.get(x.shape[1], x.dtype)
        for blk in self.coda_blocks:
            x = blk(x, tok_mask, cos, sin)
        x = self.coda_norm(x) * tok_mask.unsqueeze(-1).to(x.dtype)
        pred_log_dur = self.dur_head(x.transpose(1, 2)).squeeze(1)
        return x, pred_log_dur

    def length_regulate(
        self, c_tok: torch.Tensor, durs: torch.Tensor, tok_mask: torch.Tensor, target_T: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, D = c_tok.shape
        device, dtype = c_tok.device, c_tok.dtype
        exp_list, prog_list, lens = [], [], []
        for b in range(B):
            n_val = int(tok_mask[b].sum().item())
            d_b = durs[b, :n_val].long().clamp_min(0)
            tot = int(d_b.sum().item())
            if tot <= 0:
                d_b = torch.ones_like(d_b)
                tot = int(d_b.sum().item())
            exp_c = torch.repeat_interleave(c_tok[b, :n_val], d_b, dim=0)
            d_list = d_b.tolist()
            p0 = np.empty(tot, dtype=np.float32)
            p1 = np.empty(tot, dtype=np.float32)
            p2 = np.empty(tot, dtype=np.float32)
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
            p3 = np.linspace(0.0, 1.0, tot, dtype=np.float32)
            prog = torch.from_numpy(np.stack([p0, p1, p2, p3], axis=-1)).to(device=device, dtype=dtype)
            exp_list.append(exp_c)
            prog_list.append(prog)
            lens.append(tot)

        T_max = target_T if target_T is not None else max(lens)
        cond_out = torch.zeros((B, T_max, D), device=device, dtype=dtype)
        prog_out = torch.zeros((B, T_max, 4), device=device, dtype=dtype)
        fmask = torch.zeros((B, T_max), device=device, dtype=torch.bool)
        for b in range(B):
            tb = min(lens[b], T_max)
            cond_out[b, :tb] = exp_list[b][:tb]
            prog_out[b, :tb] = prog_list[b][:tb]
            fmask[b, :tb] = True
        cond_out = (cond_out + self.prog_proj(prog_out)) * fmask.unsqueeze(-1).to(dtype)
        return cond_out, fmask

    def forward(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        tok_mask: torch.Tensor,
        durs: torch.Tensor,
        z_prefix: torch.Tensor,
        prefix_mask: torch.Tensor,
        z_speech: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_drop_prob: float = 0.15,
        prev_noise_std: float = 0.08,
        flow_mult: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = z_speech.shape
        P = z_prefix.shape[1]
        c_tok, pred_log_dur = self.encode_coda(l0, l18, l23, tok_mask)

        tgt_log_dur = torch.log1p(durs.float())
        dur_loss = F.smooth_l1_loss(pred_log_dur[tok_mask].float(), tgt_log_dur[tok_mask].float(), beta=0.25)

        cond_frame, _ = self.length_regulate(c_tok, durs, tok_mask, target_T=T)

        # Persistent timbre anchor from 2.05s prefix (ALWAYS active even on CFG drop -> speaker lock!)
        spk_raw, spk_ar = self.timbre_pool(z_prefix, prefix_mask)  # (B, D), (B, D)

        drop = (torch.rand((B,), device=z_speech.device) < cfg_drop_prob)
        drop_f = drop[:, None, None]
        cond_frame = torch.where(drop_f, self.null_cond.expand_as(cond_frame).to(cond_frame.dtype), cond_frame)
        c_cross = torch.where(drop_f, self.null_coda.expand_as(c_tok).to(c_tok.dtype), c_tok)

        z_prev_in = z_speech
        if self.training and prev_noise_std > 0.0:
            z_prev_in = z_speech + torch.randn_like(z_speech) * prev_noise_std

        pref_tok = (self.audio_in(z_prefix) + self.prefix_type) * prefix_mask.unsqueeze(-1).to(z_prefix.dtype)
        if T > 1:
            prev_emb = torch.cat([self.bos_audio.expand(B, 1, -1).to(cond_frame.dtype), self.audio_in(z_prev_in[:, :-1])], dim=1)
        else:
            prev_emb = self.bos_audio.expand(B, 1, -1).to(cond_frame.dtype)
        # Inject spk_ar at EVERY speech position (zero RoPE decay!)
        sp_tok = (prev_emb + cond_frame + spk_ar.unsqueeze(1) + self.speech_type) * frame_mask.unsqueeze(-1).to(cond_frame.dtype)

        x = torch.cat([pref_tok, sp_tok], dim=1)
        vmask = torch.cat([prefix_mask, frame_mask], dim=1)
        amask = build_causal_valid_mask(vmask)
        cos, sin = self.rope.get(P + T, x.dtype)

        for blk in self.ar_blocks:
            ckv = blk.project_coda_kv(c_cross) if blk.use_cross else None
            x, _ = blk(x, amask, cos, sin, coda_kv=ckv, coda_mask=tok_mask)
        h_sp = self.ar_norm(x[:, P:, :])

        spk_exp = spk_raw.unsqueeze(1).expand(B, T, -1)
        h_val = h_sp[frame_mask]        # (M, D)
        spk_val = spk_exp[frame_mask]   # (M, D)
        x1_val = z_speech[frame_mask]   # (M, 600)
        M = x1_val.shape[0]

        h_rep = h_val.repeat(flow_mult, 1)
        spk_rep = spk_val.repeat(flow_mult, 1)
        x1_rep = x1_val.repeat(flow_mult, 1)
        t_rep = torch.sigmoid(torch.randn((M * flow_mult,), device=x1_val.device, dtype=torch.float32))
        x0_rep = torch.randn_like(x1_rep)
        t_col = t_rep.unsqueeze(-1).to(x1_rep.dtype)
        x_t = (1.0 - t_col) * x0_rep + t_col * x1_rep
        v_tgt = x1_rep - x0_rep

        v_pred = self.flow_head(x_t, t_rep, h_rep, spk_rep)
        fm_loss = F.mse_loss(v_pred.float(), v_tgt.float())

        x1_hat = (x_t.float() + (1.0 - t_rep.unsqueeze(-1)) * v_pred.float()).view(-1, PATCH_FRAMES, MEL_BINS)
        x1_gt = x1_rep.float().view(-1, PATCH_FRAMES, MEL_BINS)
        diff_loss = F.l1_loss(x1_hat[:, 1:] - x1_hat[:, :-1], x1_gt[:, 1:] - x1_gt[:, :-1])

        total = fm_loss + 0.15 * diff_loss + 0.25 * dur_loss
        return total, fm_loss.detach(), dur_loss.detach()

    @torch.inference_mode()
    def synthesize_stream(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        z_prefix: torch.Tensor,
        gt_durs: torch.Tensor | None = None,
        steps: int = 18,
        cfg_scale: float = 2.5,
        cfg_rescale_phi: float = 0.7,
        sway: float = -0.5,
        dur_scale: float = 1.0,
        seed: int = 0,
    ):
        """KV-cached streaming generator yielding speaker-locked 64ms normalized Mel patches (6, 100)."""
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
                d_one = torch.ones_like(d_one) * 2
            d_int = d_one.unsqueeze(0)

        cond_frame, _ = self.length_regulate(c_tok, d_int, tok_mask)
        T = cond_frame.shape[1]
        dtype = cond_frame.dtype
        null_frame = self.null_cond.expand(1, T, -1).to(dtype)

        P = z_prefix.shape[0]
        zp_1 = z_prefix.unsqueeze(0).to(dtype)
        pm_1 = (zp_1.abs().sum(dim=-1) > 1e-6)
        spk_raw, spk_ar = self.timbre_pool(zp_1, pm_1)
        spk_ar_2 = spk_ar.unsqueeze(1).expand(2, 1, -1)
        spk_raw_2 = spk_raw.expand(2, -1)

        pref_tok = (self.audio_in(zp_1) + self.prefix_type).expand(2, -1, -1)
        c_pair = torch.cat([c_tok, self.null_coda.expand_as(c_tok).to(dtype)], dim=0)
        cmask_pair = tok_mask.expand(2, -1)

        coda_kvs = [blk.project_coda_kv(c_pair) if blk.use_cross else None for blk in self.ar_blocks]
        cos_p, sin_p = self.rope.get(P, dtype, offset=0)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.ar_blocks)
        x = pref_tok
        for i, blk in enumerate(self.ar_blocks):
            x, kv_caches[i] = blk(x, None, cos_p, sin_p, coda_kv=coda_kvs[i], coda_mask=cmask_pair, kv_cache=None)

        u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        ts = u + sway * (np.cos(0.5 * np.pi * u) - 1.0 + u)
        ts[0], ts[-1] = 0.0, 1.0

        gen = torch.Generator(device=device).manual_seed(seed)
        prev_emb = self.bos_audio.expand(2, 1, -1).to(dtype)
        use_cfg = abs(cfg_scale - 1.0) > 1e-4

        for step_t in range(T):
            cf = torch.cat([cond_frame[:, step_t : step_t + 1], null_frame[:, step_t : step_t + 1]], dim=0)
            cur_tok = prev_emb + cf + spk_ar_2 + self.speech_type
            cos_1, sin_1 = self.rope.get(1, dtype, offset=P + step_t)
            x = cur_tok
            for i, blk in enumerate(self.ar_blocks):
                x, kv_caches[i] = blk(x, None, cos_1, sin_1, coda_kv=coda_kvs[i], coda_mask=cmask_pair, kv_cache=kv_caches[i])
            h_pair = self.ar_norm(x[:, 0, :])

            z = torch.randn((1, PATCH_DIM), generator=gen, device=device, dtype=dtype)

            def vel(cur_z: torch.Tensor, t_val: float) -> torch.Tensor:
                if not use_cfg:
                    return self.flow_head(cur_z, torch.tensor([t_val], device=device), h_pair[:1], spk_raw)
                z2 = cur_z.expand(2, -1)
                t2 = torch.full((2,), t_val, device=device)
                vc, vu = self.flow_head(z2, t2, h_pair, spk_raw_2).chunk(2, dim=0)
                vg = vu + cfg_scale * (vc - vu)
                if cfg_rescale_phi > 0.0:
                    sc = vc.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
                    sg = vg.float().std(dim=-1, keepdim=True).clamp_min(1e-5)
                    vr = vg.float() * (sc / sg)
                    vg = (cfg_rescale_phi * vr + (1.0 - cfg_rescale_phi) * vg.float()).to(vc.dtype)
                return vg

            for k in range(steps):
                t0_k, t1_k = float(ts[k]), float(ts[k + 1])
                dt = t1_k - t0_k
                v1 = vel(z, t0_k)
                v2 = vel(z + 0.5 * dt * v1, t0_k + 0.5 * dt)
                z = z + dt * v2

            prev_emb = self.audio_in(z).unsqueeze(1).expand(2, 1, -1)
            yield z[0].float().view(PATCH_FRAMES, MEL_BINS)

    @torch.inference_mode()
    def synthesize(self, *args, **kwargs) -> torch.Tensor:
        patches = list(self.synthesize_stream(*args, **kwargs))
        return torch.cat(patches, dim=0)


class Phase4bShardChunkDataset(Dataset):
    """Low-RAM chunked dataset for 135k+ clips on 32GB hosts: loads only a small slice of shard pairs at a time."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        emb_table: torch.Tensor,
        mu_mel: torch.Tensor,
        std_mel: torch.Tensor,
        spk_refs: dict[str, torch.Tensor],
        splits: set[str],
        speaker_filter: str | None = None,
        slice_rank: int | None = None,
        slice_world: int = 1,
    ):
        self.emb = emb_table
        self.mu = mu_mel
        self.std = std_mel
        self.spk_refs = spk_refs
        self.items: list[dict] = []
        self.by_spk_style: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.by_spk: dict[str, list[int]] = defaultdict(list)

        for mp, cp in pairs:
            m_dict = torch.load(str(mp), map_location="cpu", weights_only=False)
            c_dict = torch.load(str(cp), map_location="cpu", weights_only=False)
            for cid, md in m_dict.items():
                if md["split"] not in splits:
                    continue
                if speaker_filter is not None and md["speaker"] != speaker_filter:
                    continue
                if cid not in c_dict:
                    continue
                cd = c_dict[cid]
                if int(cd["l18"].shape[0]) != int(md["token_ids"].shape[0]):
                    continue
                self.items.append(
                    {
                        "id": cid,
                        "speaker": md["speaker"],
                        "style": md["style"],
                        "token_ids": md["token_ids"],
                        "durations": md["durations"],
                        "mel": md["mel"],
                        "l18": cd["l18"],
                        "l23": cd["l23"],
                    }
                )
            del m_dict, c_dict

        if slice_rank is not None and slice_world > 1:
            self.items = self.items[slice_rank::slice_world]

        for idx, it in enumerate(self.items):
            self.by_spk_style[(it["speaker"], it["style"])].append(idx)
            self.by_spk[it["speaker"]].append(idx)

    def __len__(self) -> int:
        return len(self.items)

    def _sample_prefix(self, idx: int) -> torch.Tensor:
        it = self.items[idx]
        spk = it["speaker"]
        pool = self.by_spk_style.get((spk, it["style"]), [])
        if len(pool) < 2 or random.random() < 0.30:
            pool = self.by_spk.get(spk, [])
        ref_idx = None
        if len(pool) >= 2:
            for _ in range(4):
                cand = pool[random.randrange(len(pool))]
                if cand != idx:
                    ref_idx = cand
                    break
        if ref_idx is not None:
            m = self.items[ref_idx]["mel"].float()
        elif spk in self.spk_refs:
            m = self.spk_refs[spk].float()
        else:
            m = it["mel"].float()
        mn = (m - self.mu) / self.std
        p_all = mn.view(-1, PATCH_DIM)
        n_p = p_all.shape[0]
        if n_p >= REF_PATCHES:
            s = random.randint(0, n_p - REF_PATCHES)
            return p_all[s : s + REF_PATCHES]
        out = torch.zeros((REF_PATCHES, PATCH_DIM), dtype=torch.float32)
        out[:n_p] = p_all
        return out

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        l0 = self.emb[it["token_ids"].long()].float()
        m = (it["mel"].float() - self.mu) / self.std
        z_sp = m.view(-1, PATCH_DIM)
        z_pref = self._sample_prefix(idx)
        return {
            "l0": l0,
            "l18": it["l18"].float(),
            "l23": it["l23"].float(),
            "durs": it["durations"].long(),
            "z_prefix": z_pref,
            "z_speech": z_sp,
        }


def collect_shard_pairs(roots: list[Path]) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for r in roots:
        for mp in sorted(glob.glob(str(r / "mel_shards" / "*.pt"))):
            mname = Path(mp).name
            cp = r / "coda_shards" / f"coda_{mname}"
            if cp.exists():
                pairs.append((Path(mp), cp))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--speaker", type=str, default="expresso_ex04")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--out-name", type=str, default="")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--chunk-shards", type=int, default=4)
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

    root = Path(__file__).resolve().parent.parent
    p4_root = root / "data" / "phase4"
    p4b_root = root / "data" / "phase4b"
    ckpt_dir = p4b_root / "ckpts"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    stats = torch.load(str(p4b_root / "mel_stats_4b.pt"), map_location="cpu", weights_only=False)
    mu_mel = stats["mu_mel"]
    std_mel = stats["std_mel"]
    spk_refs = stats["spk_refs"]
    emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)

    spk_filter = args.speaker if args.stage == 2 else None
    all_pairs = collect_shard_pairs([p4_root, p4b_root])
    if args.stage == 1:
        # Equal shard count per rank (trim remainder 0..2 shards so all DDP ranks have identical chunk count)
        per_rank = len(all_pairs) // world_size
        rank_pairs = all_pairs[rank : per_rank * world_size : world_size]
    else:
        # Stage 2 single speaker: load only matching speaker clips once (tiny RAM ~1.5 GB!)
        s2_roots = [p4b_root] if args.speaker == "jenny" else [p4_root]
        rank_pairs = collect_shard_pairs(s2_roots)

    # Validation dataset on rank 0 only (tiny ~500 clips)
    if rank == 0:
        if args.stage == 2 and args.speaker == "jenny":
            val_ds = Phase4bShardChunkDataset(collect_shard_pairs([p4b_root]), emb_table, mu_mel, std_mel, spk_refs, {"val_jenny"}, "jenny")
        elif args.stage == 2:
            val_ds = Phase4bShardChunkDataset(collect_shard_pairs([p4_root]), emb_table, mu_mel, std_mel, spk_refs, {"val_ex04_conv", "val_ex04_read"}, "expresso_ex04")
        else:
            val_ds = Phase4bShardChunkDataset(all_pairs, emb_table, mu_mel, std_mel, spk_refs, {"val_ex04_conv", "val_ex04_read", "val_jenny"}, None)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_p4)
    else:
        val_ds = None
        val_loader = None

    # For Stage 2, pre-load single-speaker dataset once; for Stage 1, estimate steps/epoch cleanly
    s2_train_ds = None
    if args.stage == 2:
        s2_train_ds = Phase4bShardChunkDataset(rank_pairs, emb_table, mu_mel, std_mel, spk_refs, {"train"}, spk_filter, slice_rank=rank, slice_world=world_size)
        if ddp:
            t_len = torch.tensor([len(s2_train_ds)], device=device)
            dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
            cap = int(t_len.item())
            s2_train_ds.items = s2_train_ds.items[:cap]
            s2_train_ds.by_spk_style.clear()
            s2_train_ds.by_spk.clear()
            for idx, it in enumerate(s2_train_ds.items):
                s2_train_ds.by_spk_style[(it["speaker"], it["style"])].append(idx)
                s2_train_ds.by_spk[it["speaker"]].append(idx)
        est_batches_per_ep = max(1, len(s2_train_ds) // args.batch_size)
    else:
        # ~2,350 train clips per shard on average
        est_batches_per_ep = max(100, int((len(rank_pairs) * 2350) // args.batch_size))

    if rank == 0:
        print(
            f"[Phase4b Stage {args.stage}] total_shard_pairs={len(all_pairs)} | rank_pairs={len(rank_pairs)} | "
            f"val={len(val_ds)} | speaker_filter={spk_filter} | chunk_shards={args.chunk_shards}",
            flush=True,
        )

    model = CausalARMelPatchTalkerV2().to(device)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ic = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ic["state_dict"], strict=False)
        if rank == 0:
            print(
                f"Warm-started from {args.init_ckpt} (prev ep={ic.get('epoch')}, val_fm={ic.get('val_fm'):.4f}) | "
                f"new_params={len(missing)} unexpected={len(unexpected)}",
                flush=True,
            )

    if rank == 0:
        print(f"CausalARMelPatchTalkerV2 params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    if ddp:
        model = DDP(model, device_ids=[local_rank])
    raw_ref = model.module if ddp else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = max(50, args.epochs * est_batches_per_ep)
    warmup = max(30, int(0.05 * total_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    if args.out_name:
        out_ckpt = ckpt_dir / args.out_name
    else:
        out_ckpt = ckpt_dir / ("best_p4b_stage1.pt" if args.stage == 1 else f"best_p4b_{args.speaker}.pt")

    best_val = 1e9
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_fm = tr_dur = 0.0
        nb = 0

        if args.stage == 2:
            loader = DataLoader(s2_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_p4)
            chunk_loaders = [loader]
        else:
            # Shuffle shard order deterministically per epoch across ranks so each chunk has mixed datasets!
            rng = random.Random(1000 + ep * 37 + rank)
            shuf_pairs = list(rank_pairs)
            rng.shuffle(shuf_pairs)
            chunks = [shuf_pairs[i : i + args.chunk_shards] for i in range(0, len(shuf_pairs), args.chunk_shards)]
            chunk_loaders = chunks

        for ci, chunk_item in enumerate(chunk_loaders):
            if args.stage == 1:
                ds_c = Phase4bShardChunkDataset(chunk_item, emb_table, mu_mel, std_mel, spk_refs, {"train"}, None)
                if ddp:
                    t_len = torch.tensor([len(ds_c)], device=device)
                    dist.all_reduce(t_len, op=dist.ReduceOp.MIN)
                    cap = int(t_len.item())
                    ds_c.items = ds_c.items[:cap]
                    ds_c.by_spk_style.clear()
                    ds_c.by_spk.clear()
                    for idx, it in enumerate(ds_c.items):
                        ds_c.by_spk_style[(it["speaker"], it["style"])].append(idx)
                        ds_c.by_spk[it["speaker"]].append(idx)
                loader = DataLoader(ds_c, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_p4)
            else:
                ds_c = None
                loader = chunk_item

            for batch in loader:
                l0 = batch["l0"].to(device, non_blocking=True)
                l18 = batch["l18"].to(device, non_blocking=True)
                l23 = batch["l23"].to(device, non_blocking=True)
                durs = batch["durs"].to(device, non_blocking=True)
                tm = batch["tok_mask"].to(device, non_blocking=True)
                zp = batch["z_prefix"].to(device, non_blocking=True)
                pm = batch["prefix_mask"].to(device, non_blocking=True)
                zs = batch["z_speech"].to(device, non_blocking=True)
                fm_m = batch["frame_mask"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, fm_l, dur_l = model(l0, l18, l23, tm, durs, zp, pm, zs, fm_m)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()
                sched.step()
                tr_fm += float(fm_l.item())
                tr_dur += float(dur_l.item())
                nb += 1

            if ds_c is not None:
                del loader, ds_c

        if rank == 0:
            raw_ref.eval()
            va_fm = va_dur = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in val_loader:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, fm_l, dur_l = raw_ref(
                            batch["l0"].to(device),
                            batch["l18"].to(device),
                            batch["l23"].to(device),
                            batch["tok_mask"].to(device),
                            batch["durs"].to(device),
                            batch["z_prefix"].to(device),
                            batch["prefix_mask"].to(device),
                            batch["z_speech"].to(device),
                            batch["frame_mask"].to(device),
                            cfg_drop_prob=0.0,
                            prev_noise_std=0.0,
                            flow_mult=2,
                        )
                    va_fm += float(fm_l.item())
                    va_dur += float(dur_l.item())
                    vn += 1
            va_fm /= max(1, vn)
            va_dur /= max(1, vn)
            is_best = va_fm < best_val
            print(
                f"P4b-S{args.stage} ep {ep:02d}/{args.epochs} ({time.time()-t0:6.1f}s) batches={nb} lr={sched.get_last_lr()[0]:.2e} | "
                f"tr fm={tr_fm/max(1,nb):.4f} dur={tr_dur/max(1,nb):.4f} | "
                f"val fm={va_fm:.4f} dur={va_dur:.4f}{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_val = va_fm
                tmp = out_ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "arch": "v2_spk_lock",
                        "state_dict": raw_ref.state_dict(),
                        "mu_mel": mu_mel,
                        "std_mel": std_mel,
                        "spk_refs": spk_refs,
                        "ex04_style_refs": stats["ex04_style_refs"],
                        "stage": args.stage,
                        "speaker": spk_filter or "multi",
                        "epoch": ep,
                        "val_fm": va_fm,
                        "val_dur": va_dur,
                    },
                    str(tmp),
                )
                os.replace(tmp, out_ckpt)
        if ddp:
            dist.barrier()

    if ddp:
        dist.destroy_process_group()
    if rank == 0:
        print(f"DONE Phase4b Stage {args.stage} in {time.time()-t0:.1f}s | best val fm={best_val:.4f} -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
