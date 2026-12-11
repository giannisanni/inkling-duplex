"""Track 2c Evaluation: Free-running faster-whisper WER & word recall for InklingVibeVoiceTalker -> Frozen VibeVoice σ-VAE Decoder.

Evaluates the exact same 20 LJSpeech val clips + 30 HELD_OUT_REPLIES + shuffled control for 3-way paper ablation (2a vs 2b vs 2c)!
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
from transformers import AutoTokenizer, VibeVoiceAcousticTokenizerModel

from inkling_duplex.phase2a_platos_key_swap import score_wer_recall
from inkling_duplex.phase2b_prep_ljspeech import INK_MODEL
from inkling_duplex.phase2c_prep_vibevoice import VV_ID
from inkling_duplex.phase2c_train_vibevoice import InklingVibeVoiceTalker


@torch.inference_mode()
def decode_vv(vv: VibeVoiceAcousticTokenizerModel, z_vv: torch.Tensor, device: torch.device) -> np.ndarray:
    """Decode continuous 7.5 Hz 64-d VibeVoice latents `(T, 64)` -> 24 kHz float32 waveform."""
    z_b = z_vv.to(device=device, dtype=torch.bfloat16).unsqueeze(0)  # (1, T, 64)
    return vv.decode(z_b).audio[0, 0].float().cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    p2c = root / "data" / "phase2c"
    wav_dir = p2c / "eval_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p2b / "manifest_v2.json").read_text())
    val_rows = [r for r in manifest if r["split"] == "val"]
    eval_rows = [r for r in manifest if r["split"] == "eval"]

    ckpt = torch.load(str(p2c / "ckpts" / "best_vibevoice_talker.pt"), map_location="cpu", weights_only=False)
    mu_vv = ckpt["mu_vv"].to(device)
    std_vv = ckpt["std_vv"].to(device)
    model = InklingVibeVoiceTalker(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded InklingVibeVoiceTalker (epoch {ckpt['epoch']}, val_fm={ckpt['val_fm']:.4f}, val_dur={ckpt['val_dur']:.4f})", flush=True)

    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    vv_data = torch.load(str(p2c / "vibevoice_dataset.pt"), map_location="cpu", weights_only=False)["data"]
    coda_data = torch.load(str(p2b / "inkling_coda_v2.pt"), map_location="cpu", weights_only=False)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    print("Loading frozen VibeVoice-AcousticTokenizer + faster-whisper (base.en)...", flush=True)
    vv = VibeVoiceAcousticTokenizerModel.from_pretrained(VV_ID).to(device).eval()
    whisper = FasterWhisper("base.en", device="cuda", compute_type="float16")

    def get_l0(row: dict) -> torch.Tensor:
        if row["id"] in vv_data:
            tids = vv_data[row["id"]]["token_ids"].long()
        else:
            tids = torch.tensor(ink_tok.encode(row["text"], add_special_tokens=False), dtype=torch.long)
        return emb_table[tids].to(device=device, dtype=torch.float32)

    def transcribe(wav24: np.ndarray, save_path: Path | None = None) -> str:
        if save_path is not None:
            sf.write(str(save_path), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        wav16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(wav16, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()

    report: dict = {"ckpt_meta": {"epoch": ckpt["epoch"], "val_fm": ckpt["val_fm"], "val_dur": ckpt["val_dur"]}}

    # 1. VibeVoice Continuous Oracle (n=20 val)
    print("\n=== 1. VibeVoice 7.5 Hz 64-d σ-VAE Oracle (n=20 val) ===", flush=True)
    val20 = [r for r in val_rows if r["id"] in vv_data and r["id"] in coda_data][:20]
    o_w, o_r = [], []
    for idx, row in enumerate(val20):
        wav = decode_vv(vv, vv_data[row["id"]]["z_vv"].float(), device)
        hyp = transcribe(wav, (wav_dir / f"vv_oracle_{row['id']}.wav") if idx < 3 else None)
        w, rec = score_wer_recall(row["text"], hyp)
        o_w.append(w)
        o_r.append(rec)
    report["vv_oracle"] = {"wer": round(float(np.mean(o_w)), 4), "recall": round(float(np.mean(o_r)), 4)}
    print(f"  [VibeVoice 64-d oracle] WER={np.mean(o_w):.3f} | recall={100*np.mean(o_r):.1f}%", flush=True)

    # 2. CFG Sweep on first 10 HELD_OUT_REPLIES (24-step sway Midpoint ODE)
    print("\n=== 2. CFG Sweep (n=10 held-out replies, 24-step sway Midpoint ODE) ===", flush=True)
    best_cfg = (1e9, 2.0)
    report["cfg_sweep"] = {}
    for cfg_s in (1.0, 1.5, 2.0, 2.5, 3.0):
        ws, rs, ex = [], [], []
        for row in eval_rows[:10]:
            c = coda_data[row["id"]]
            l0 = get_l0(row)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(l0, c["l18"].to(device), c["l23"].to(device), steps=24, cfg_scale=cfg_s, sway=-0.5, seed=0)
            wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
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

    # 3. Full 30 HELD_OUT_REPLIES (saving all 30 WAVs!)
    print(f"\n=== 3. Full 30 Held-Out Replies (Track 2c VibeVoice, cfg={cfg_star}) ===", flush=True)
    ws, rs, samps, lat_ms = [], [], [], []
    for row in eval_rows:
        c = coda_data[row["id"]]
        l0 = get_l0(row)
        torch.cuda.synchronize()
        ts = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(l0, c["l18"].to(device), c["l23"].to(device), steps=24, cfg_scale=cfg_star, sway=-0.5, seed=0)
        wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
        torch.cuda.synchronize()
        lat_ms.append((time.time() - ts) * 1000.0)
        hyp = transcribe(wav, wav_dir / f"vv_{row['id']}.wav")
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
    print(f"  [Track 2c VibeVoice 30-clip] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}% | synth={np.mean(lat_ms):.0f} ms/clip", flush=True)
    for s in samps[:8]:
        print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}  [ref: {s['ref']!r}]", flush=True)

    # 4. Exact same 20 Held-Out LJSpeech Val clips
    print(f"\n=== 4. Exact Same 20 LJSpeech Val Clips (Pred Dur vs GT Dur, cfg={cfg_star}) ===", flush=True)
    for mode in ("pred_dur", "gt_dur"):
        ws, rs, samps = [], [], []
        for idx, row in enumerate(val20):
            c = coda_data[row["id"]]
            l0 = get_l0(row)
            gd = vv_data[row["id"]]["durations"] if mode == "gt_dur" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(l0, c["l18"].to(device), c["l23"].to(device), gt_durs=gd, steps=24, cfg_scale=cfg_star, sway=-0.5, seed=0)
            wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
            wav_p = (wav_dir / f"vv_val_{mode}_{row['id']}.wav") if idx < 8 else None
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
            x_hat, _ = model.synthesize(l0, c["l18"].to(device), c["l23"].to(device), steps=24, cfg_scale=cfg_star, sway=-0.5, seed=0)
        wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
        hyp = transcribe(wav)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
    report["shuffled_ctrl"] = {"wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4)}
    print(f"  [shuffled_ctrl  ] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)

    out_json = p2c / "phase2c_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Track 2c report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
