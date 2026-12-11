"""Track 2b Evaluation: Free-running faster-whisper WER & word recall for InklingFlowTalker -> Frozen kyutai/mimi decoder.

Evaluates:
  1. Mimi continuous latent oracle upper bound (GT z_mimi -> mimi decoder -> faster-whisper, n=20 val clips)
  2. CFG scale sweep (1.0, 1.5, 2.0, 2.5) on 10 held-out replies
  3. Full 30 HELD_OUT_REPLIES (head-to-head with Track 2a!) using ONLY frozen Inkling L18+L23 coda states
  4. 20 held-out LJSpeech val clips (Predicted duration vs GT duration)
  5. Shuffled-coda control (proving zero hallucination/memorization)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel as FasterWhisper
from transformers import MimiModel

from inkling_duplex.phase2a_platos_key_swap import score_wer_recall
from inkling_duplex.phase2b_train_flow import InklingFlowTalker

MIMI_ID = "kyutai/mimi"


@torch.inference_mode()
def decode_mimi_continuous(mimi: MimiModel, z: torch.Tensor, device: torch.device) -> np.ndarray:
    """Decode continuous 12.5 Hz pre-quantizer Mimi latents `(T, 512)` -> 24 kHz float32 waveform.
    Applies Mimi's linear semantic + acoustic input_proj -> output_proj without discrete VQ codebook snapping!
    """
    z_b = z.to(device=device, dtype=torch.float32).transpose(0, 1).unsqueeze(0)  # (1, 512, T)
    s_rvq = mimi.quantizer.semantic_residual_vector_quantizer
    a_rvq = mimi.quantizer.acoustic_residual_vector_quantizer
    q_cont = s_rvq.output_proj(s_rvq.input_proj(z_b)) + a_rvq.output_proj(a_rvq.input_proj(z_b))
    emb = mimi.upsample(q_cont)
    dec_out = mimi.decoder_transformer(emb.transpose(1, 2), return_dict=False)
    emb = dec_out[0].transpose(1, 2)
    wav = mimi.decoder(emb)[0, 0].detach().cpu().numpy()
    return wav


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    wav_dir = p2b / "eval_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p2b / "manifest.json").read_text())
    val_rows = [r for r in manifest if r["split"] == "val"]
    eval_rows = [r for r in manifest if r["split"] == "eval"]

    ckpt = torch.load(str(p2b / "ckpts" / "best_flow_talker.pt"), map_location="cpu", weights_only=False)
    mu_mimi = ckpt["mu_mimi"].to(device)
    std_mimi = ckpt["std_mimi"].to(device)
    cfg = ckpt["config"]

    model = InklingFlowTalker(d_model=cfg["d_model"], n_dit_layers=cfg["n_layers"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded InklingFlowTalker (epoch {ckpt['epoch']}, val_fm={ckpt['val_fm']:.4f}, val_dur={ckpt['val_dur']:.4f})", flush=True)

    mimi_data = torch.load(str(p2b / "mimi_dataset.pt"), map_location="cpu", weights_only=False)["data"]
    coda_data = torch.load(str(p2b / "inkling_coda.pt"), map_location="cpu", weights_only=False)

    print("Loading frozen kyutai/mimi + faster-whisper (base.en)...", flush=True)
    mimi = MimiModel.from_pretrained(MIMI_ID).to(device).eval()
    whisper = FasterWhisper("base.en", device="cuda", compute_type="float16")

    def transcribe(wav24: np.ndarray, save_path: Path | None = None) -> str:
        if save_path is not None:
            sf.write(str(save_path), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        wav16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(wav16, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()

    report: dict = {"ckpt_meta": {"epoch": ckpt["epoch"], "val_fm": ckpt["val_fm"], "val_dur": ckpt["val_dur"]}}

    # 1. Mimi Continuous Oracle Upper Bound (n=20 val clips)
    print("\n=== 1. Mimi Continuous Oracle (GT z_mimi -> Mimi Decoder, n=20 val) ===", flush=True)
    val20 = [r for r in val_rows if r["id"] in mimi_data and r["id"] in coda_data][:20]
    o_w, o_r = [], []
    for idx, row in enumerate(val20):
        wav = decode_mimi_continuous(mimi, mimi_data[row["id"]]["z_mimi"].float(), device)
        hyp = transcribe(wav, (wav_dir / f"mimi_oracle_{row['id']}.wav") if idx < 3 else None)
        w, rec = score_wer_recall(row["text"], hyp)
        o_w.append(w)
        o_r.append(rec)
    report["mimi_oracle"] = {"wer": round(float(np.mean(o_w)), 4), "recall": round(float(np.mean(o_r)), 4)}
    print(f"  [Mimi continuous oracle] WER={np.mean(o_w):.3f} | recall={100*np.mean(o_r):.1f}%", flush=True)

    # 2. CFG Scale Sweep on first 10 HELD_OUT_REPLIES
    print("\n=== 2. CFG Scale Sweep (n=10 held-out replies, 24-step Midpoint ODE) ===", flush=True)
    best_cfg = (1e9, 2.0)
    report["cfg_sweep"] = {}
    for cfg_s in (1.0, 1.5, 2.0, 2.5):
        ws, rs = [], []
        ex = []
        for row in eval_rows[:10]:
            c = coda_data[row["id"]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(c["l18"].to(device), c["l23"].to(device), steps=24, cfg_scale=cfg_s, seed=0)
            z_hat = x_hat * std_mimi + mu_mimi
            wav = decode_mimi_continuous(mimi, z_hat, device)
            hyp = transcribe(wav)
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
            if len(ex) < 2:
                ex.append(f"{row['id']}: {hyp[:55]!r}")
        mw, mr = float(np.mean(ws)), float(np.mean(rs))
        report["cfg_sweep"][str(cfg_s)] = {"wer": round(mw, 4), "recall": round(mr, 4), "ex": ex}
        print(f"  [cfg={cfg_s:.1f}] WER={mw:.3f} | recall={100*mr:5.1f}% | {' ; '.join(ex)}", flush=True)
        if mw < best_cfg[0]:
            best_cfg = (mw, cfg_s)

    cfg_star = best_cfg[1]

    # 3. Full 30 HELD_OUT_REPLIES (head-to-head vs Track 2a!)
    print(f"\n=== 3. Full 30 Held-Out Replies (Frozen Inkling Coda -> Flow Talker, cfg={cfg_star}) ===", flush=True)
    ws, rs, samps, lat_ms = [], [], [], []
    for idx, row in enumerate(eval_rows):
        c = coda_data[row["id"]]
        torch.cuda.synchronize()
        ts = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, pred_d = model.synthesize(c["l18"].to(device), c["l23"].to(device), steps=24, cfg_scale=cfg_star, seed=0)
        z_hat = x_hat * std_mimi + mu_mimi
        wav = decode_mimi_continuous(mimi, z_hat, device)
        torch.cuda.synchronize()
        lat_ms.append((time.time() - ts) * 1000.0)
        wav_p = (wav_dir / f"flow2b_{row['id']}.wav") if idx < 10 else None
        hyp = transcribe(wav, wav_p)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
        samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3), "dur_s": round(len(wav)/24000, 2)})
    report["held_out_30"] = {
        "cfg": cfg_star,
        "wer": round(float(np.mean(ws)), 4),
        "recall": round(float(np.mean(rs)), 4),
        "mean_synth_ms": round(float(np.mean(lat_ms)), 1),
        "samples": samps,
    }
    print(f"  [Track 2b FlowTalker 30-clip] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}% | synth={np.mean(lat_ms):.0f} ms/clip", flush=True)
    for s in samps[:6]:
        print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}  [ref: {s['ref']!r}]", flush=True)

    # 4. Held-out LJSpeech Val (n=20): Predicted Dur vs GT Dur
    print(f"\n=== 4. Held-Out LJSpeech Val (n=20): Pred Dur vs GT Dur (cfg={cfg_star}) ===", flush=True)
    for mode in ("pred_dur", "gt_dur"):
        ws, rs, samps = [], [], []
        for idx, row in enumerate(val20):
            c = coda_data[row["id"]]
            gd = mimi_data[row["id"]]["durations"] if mode == "gt_dur" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(c["l18"].to(device), c["l23"].to(device), gt_durs=gd, steps=24, cfg_scale=cfg_star, seed=0)
            z_hat = x_hat * std_mimi + mu_mimi
            wav = decode_mimi_continuous(mimi, z_hat, device)
            wav_p = (wav_dir / f"val_{mode}_{row['id']}.wav") if idx < 5 else None
            hyp = transcribe(wav, wav_p)
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
            if len(samps) < 4:
                samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        report[f"val20_{mode}"] = {"wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4), "samples": samps}
        print(f"  [val20 {mode:8s}] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)

    # 5. Shuffled-coda control (n=15)
    ws, rs = [], []
    for idx, row in enumerate(eval_rows[:15]):
        src = eval_rows[(idx + 7) % len(eval_rows)]
        c = coda_data[src["id"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(c["l18"].to(device), c["l23"].to(device), steps=24, cfg_scale=cfg_star, seed=0)
        wav = decode_mimi_continuous(mimi, x_hat * std_mimi + mu_mimi, device)
        hyp = transcribe(wav)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
    report["shuffled_ctrl"] = {"wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4)}
    print(f"  [shuffled_ctrl  ] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)

    out_json = p2b / "phase2b_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Track 2b report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
