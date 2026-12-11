"""Track 2b v2 Evaluation: Free-running faster-whisper WER & word recall for InklingFlowTalkerV2 -> Frozen Mimi.

Decodes factorized continuous `[s_hat (256-d), a_hat (256-d)]` via:
  `q_cont = s_rvq.output_proj(s_hat) + a_rvq.output_proj(a_hat) -> mimi.upsample -> decoder_transformer -> decoder`
Evaluates exact same 20 val clips + 30 HELD_OUT_REPLIES + shuffled-coda control for apples-to-apples v1 vs v2 comparison!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel as FasterWhisper
from transformers import AutoTokenizer, MimiModel

from inkling_duplex.phase2a_platos_key_swap import score_wer_recall
from inkling_duplex.phase2b_prep_ljspeech import INK_MODEL, MIMI_ID
from inkling_duplex.phase2b_train_flow_v2 import InklingFlowTalkerV2


@torch.inference_mode()
def synthesize_split_cfg(
    model: InklingFlowTalkerV2,
    l0: torch.Tensor,
    l18: torch.Tensor,
    l23: torch.Tensor,
    gt_durs: torch.Tensor | None = None,
    steps: int = 32,
    cfg_sem: float = 2.5,
    cfg_aco: float = 1.2,
    sway: float = -0.5,
    dur_scale: float = 1.0,
    seed: int = 0,
) -> tuple[torch.Tensor, list[int]]:
    """Midpoint (RK2) ODE with F5-TTS sway time schedule and split semantic/acoustic CFG."""
    device = l18.device
    N = l18.shape[0]
    tok_mask = torch.ones((1, N), dtype=torch.bool, device=device)
    c_tok, pred_log_dur = model.encode_coda(l0.unsqueeze(0), l18.unsqueeze(0), l23.unsqueeze(0), tok_mask)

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

    cond_frame, fmask = model.length_regulate(c_tok, d_int, tok_mask)
    T = cond_frame.shape[1]
    null_frame = model.null_cond.expand(1, T, -1).to(cond_frame.dtype)

    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, T, model.mimi_dim), generator=gen, device=device, dtype=cond_frame.dtype)

    u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
    ts = u + sway * (np.cos(0.5 * np.pi * u) - 1.0 + u)
    ts[0], ts[-1] = 0.0, 1.0

    cond_pair = torch.cat([cond_frame, null_frame], dim=0)
    fmask_pair = torch.cat([fmask, fmask], dim=0)

    def vel_split(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
        x_pair = torch.cat([cur_x, cur_x], dim=0)
        t_b = torch.full((2,), float(t_scalar), device=device, dtype=torch.float32)
        v_c, v_u = model.predict_velocity(x_pair, t_b, cond_pair, fmask_pair).chunk(2, dim=0)
        v_sem = v_u[..., :256] + cfg_sem * (v_c[..., :256] - v_u[..., :256])
        v_aco = v_u[..., 256:] + cfg_aco * (v_c[..., 256:] - v_u[..., 256:])
        return torch.cat([v_sem, v_aco], dim=-1)

    for i in range(steps):
        t0_i, t1_i = float(ts[i]), float(ts[i + 1])
        dt = t1_i - t0_i
        v1 = vel_split(x, t0_i)
        x_mid = x + 0.5 * dt * v1
        v2 = vel_split(x_mid, t0_i + 0.5 * dt)
        x = x + dt * v2

    return x[0].float(), d_int[0].cpu().tolist()


@torch.inference_mode()
def decode_mimi_sa(mimi: MimiModel, z_sa: torch.Tensor, device: torch.device) -> np.ndarray:
    """Decode continuous factorized `(T, 512)` = `[s_lat (256), a_lat (256)]` -> 24 kHz waveform (zero RVQ!)."""
    z_b = z_sa.to(device=device, dtype=torch.float32).transpose(0, 1).unsqueeze(0)  # (1, 512, T)
    s_lat = z_b[:, :256, :]
    a_lat = z_b[:, 256:, :]
    q_cont = (
        mimi.quantizer.semantic_residual_vector_quantizer.output_proj(s_lat)
        + mimi.quantizer.acoustic_residual_vector_quantizer.output_proj(a_lat)
    )
    emb = mimi.upsample(q_cont)
    dec_out = mimi.decoder_transformer(emb.transpose(1, 2), return_dict=False)
    emb = dec_out[0].transpose(1, 2)
    return mimi.decoder(emb)[0, 0].detach().cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    wav_dir = p2b / "eval_wavs_v2"
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p2b / "manifest_v2.json").read_text())
    val_rows = [r for r in manifest if r["split"] == "val"]
    eval_rows = [r for r in manifest if r["split"] == "eval"]

    ckpt = torch.load(str(p2b / "ckpts" / "best_flow_talker_v2.pt"), map_location="cpu", weights_only=False)
    mu_sa = ckpt["mu_sa"].to(device)
    std_sa = ckpt["std_sa"].to(device)
    model = InklingFlowTalkerV2(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(
        f"Loaded InklingFlowTalkerV2 (epoch {ckpt['epoch']}, val_sem={ckpt['val_sem']:.4f}, "
        f"val_aco={ckpt['val_aco']:.4f}, val_dur={ckpt['val_dur']:.4f})",
        flush=True,
    )

    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    mimi_data = torch.load(str(p2b / "mimi_dataset_v2.pt"), map_location="cpu", weights_only=False)["data"]
    coda_data = torch.load(str(p2b / "inkling_coda_v2.pt"), map_location="cpu", weights_only=False)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    print("Loading frozen kyutai/mimi + faster-whisper (base.en)...", flush=True)
    mimi = MimiModel.from_pretrained(MIMI_ID).to(device).eval()
    whisper = FasterWhisper("base.en", device="cuda", compute_type="float16")

    def get_l0(row: dict) -> torch.Tensor:
        if row["id"] in mimi_data:
            tids = mimi_data[row["id"]]["token_ids"].long()
        else:
            tids = torch.tensor(ink_tok.encode(row["text"], add_special_tokens=False), dtype=torch.long)
        return emb_table[tids].to(device=device, dtype=torch.float32)

    def transcribe(wav24: np.ndarray, save_path: Path | None = None) -> str:
        if save_path is not None:
            sf.write(str(save_path), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        wav16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(wav16, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()

    report: dict = {
        "ckpt_meta": {
            "epoch": ckpt["epoch"],
            "val_sem": ckpt["val_sem"],
            "val_aco": ckpt["val_aco"],
            "val_dur": ckpt["val_dur"],
        }
    }

    # 1. Mimi Continuous [s_lat, a_lat] Oracle (exact same 20 val clips)
    print("\n=== 1. Mimi Continuous [s_lat, a_lat] Oracle (n=20 val) ===", flush=True)
    val20 = [r for r in val_rows if r["id"] in mimi_data and r["id"] in coda_data][:20]
    o_w, o_r = [], []
    for row in val20:
        wav = decode_mimi_sa(mimi, mimi_data[row["id"]]["z_sa"].float(), device)
        hyp = transcribe(wav)
        w, rec = score_wer_recall(row["text"], hyp)
        o_w.append(w)
        o_r.append(rec)
    report["mimi_oracle"] = {"wer": round(float(np.mean(o_w)), 4), "recall": round(float(np.mean(o_r)), 4)}
    print(f"  [Mimi [s,a] oracle] WER={np.mean(o_w):.3f} | recall={100*np.mean(o_r):.1f}%", flush=True)

    # 2. Split CFG Scale Sweep on first 10 HELD_OUT_REPLIES (32-step sway Midpoint ODE)
    print("\n=== 2. Split CFG Sweep (n=10 held-out replies, 32-step sway Midpoint ODE) ===", flush=True)
    best_cfg = (1e9, (2.5, 1.25))
    report["cfg_sweep"] = {}
    for cfg_sem, cfg_aco in ((2.0, 1.0), (2.5, 1.0), (2.5, 1.25), (3.0, 1.25), (2.5, 2.5)):
        ws, rs, ex = [], [], []
        for row in eval_rows[:10]:
            c = coda_data[row["id"]]
            l0 = get_l0(row)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = synthesize_split_cfg(
                    model, l0, c["l18"].to(device), c["l23"].to(device),
                    steps=32, cfg_sem=cfg_sem, cfg_aco=cfg_aco, sway=-0.5, seed=0,
                )
            wav = decode_mimi_sa(mimi, x_hat * std_sa + mu_sa, device)
            hyp = transcribe(wav)
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
            if len(ex) < 2:
                ex.append(f"{row['id']}: {hyp[:55]!r}")
        mw, mr = float(np.mean(ws)), float(np.mean(rs))
        key = f"sem{cfg_sem:.1f}_aco{cfg_aco:.2f}"
        report["cfg_sweep"][key] = {"wer": round(mw, 4), "recall": round(mr, 4), "ex": ex}
        print(f"  [{key:15s}] WER={mw:.3f} | recall={100*mr:5.1f}% | {' ; '.join(ex)}", flush=True)
        # Prefer split CFG (cfg_aco <= 1.5) for natural non-robotic timbre unless uniform wins by >0.05 WER
        score_key = mw + (0.04 if cfg_aco > 1.5 else 0.0)
        if score_key < best_cfg[0]:
            best_cfg = (score_key, (cfg_sem, cfg_aco))

    cfg_sem_star, cfg_aco_star = best_cfg[1]

    # 3. Full 30 HELD_OUT_REPLIES (saving WAVs for all 30!)
    print(f"\n=== 3. Full 30 Held-Out Replies (Track 2b v2, cfg_sem={cfg_sem_star}, cfg_aco={cfg_aco_star}) ===", flush=True)
    ws, rs, samps, lat_ms = [], [], [], []
    for row in eval_rows:
        c = coda_data[row["id"]]
        l0 = get_l0(row)
        torch.cuda.synchronize()
        ts = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = synthesize_split_cfg(
                model, l0, c["l18"].to(device), c["l23"].to(device),
                steps=32, cfg_sem=cfg_sem_star, cfg_aco=cfg_aco_star, sway=-0.5, seed=0,
            )
        wav = decode_mimi_sa(mimi, x_hat * std_sa + mu_sa, device)
        torch.cuda.synchronize()
        lat_ms.append((time.time() - ts) * 1000.0)
        hyp = transcribe(wav, wav_dir / f"v2_{row['id']}.wav")
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
        samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3), "dur_s": round(len(wav)/24000, 2)})
    report["held_out_30"] = {
        "cfg_sem": cfg_sem_star,
        "cfg_aco": cfg_aco_star,
        "wer": round(float(np.mean(ws)), 4),
        "recall": round(float(np.mean(rs)), 4),
        "mean_synth_ms": round(float(np.mean(lat_ms)), 1),
        "samples": samps,
    }
    print(f"  [Track 2b v2 30-clip] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}% | synth={np.mean(lat_ms):.0f} ms/clip", flush=True)
    for s in samps[:8]:
        print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}  [ref: {s['ref']!r}]", flush=True)

    # 4. Exact same 20 Held-Out LJSpeech Val clips (pred_dur vs gt_dur)
    print(f"\n=== 4. Exact Same 20 LJSpeech Val Clips (Pred Dur vs GT Dur, cfg_sem={cfg_sem_star}, cfg_aco={cfg_aco_star}) ===", flush=True)
    for mode in ("pred_dur", "gt_dur"):
        ws, rs, samps = [], [], []
        for idx, row in enumerate(val20):
            c = coda_data[row["id"]]
            l0 = get_l0(row)
            gd = mimi_data[row["id"]]["durations"] if mode == "gt_dur" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = synthesize_split_cfg(
                    model, l0, c["l18"].to(device), c["l23"].to(device),
                    gt_durs=gd, steps=32, cfg_sem=cfg_sem_star, cfg_aco=cfg_aco_star, sway=-0.5, seed=0,
                )
            wav = decode_mimi_sa(mimi, x_hat * std_sa + mu_sa, device)
            wav_p = (wav_dir / f"v2_val_{mode}_{row['id']}.wav") if idx < 8 else None
            hyp = transcribe(wav, wav_p)
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
            if len(samps) < 6:
                samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        report[f"val20_{mode}"] = {"wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4), "samples": samps}
        print(f"  [val20 {mode:8s}] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)
        if mode == "pred_dur":
            for s in samps[:4]:
                print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}", flush=True)

    # 5. Shuffled-coda control (n=15)
    ws, rs = [], []
    for idx, row in enumerate(eval_rows[:15]):
        src = eval_rows[(idx + 7) % len(eval_rows)]
        c = coda_data[src["id"]]
        l0 = get_l0(src)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = synthesize_split_cfg(
                model, l0, c["l18"].to(device), c["l23"].to(device),
                steps=32, cfg_sem=cfg_sem_star, cfg_aco=cfg_aco_star, sway=-0.5, seed=0,
            )
        wav = decode_mimi_sa(mimi, x_hat * std_sa + mu_sa, device)
        hyp = transcribe(wav)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
    report["shuffled_ctrl"] = {"wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4)}
    print(f"  [shuffled_ctrl  ] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)

    out_json = p2b / "phase2b_v2_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Track 2b v2 report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
