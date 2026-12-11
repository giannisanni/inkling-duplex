"""Track 3a-Mel Step 3: Evaluate InklingMelFlowTalker -> Frozen Vocos-24kHz on exact same 20 LJSpeech val + 30 OOD replies!"""

from __future__ import annotations

import json
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel as FasterWhisper
from transformers import AutoTokenizer

from inkling_duplex.phase2a_platos_key_swap import score_wer_recall
from inkling_duplex.phase2b_prep_ljspeech import INK_MODEL
from inkling_duplex.phase3a_mel_train import InklingMelFlowTalker
from inkling_duplex.vocos_24k import Vocos24k


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    pmel = root / "data" / "phase3a_mel"
    wav_dir = pmel / "eval_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p2b / "manifest_v2.json").read_text())
    val20 = [r for r in manifest if r["split"] == "val"][:20]
    eval30 = [r for r in manifest if r["split"] == "eval"]

    ckpt = torch.load(str(pmel / "ckpts" / "best_mel_talker.pt"), map_location="cpu", weights_only=False)
    mu_mel = ckpt["mu_mel"].to(device)
    std_mel = ckpt["std_mel"].to(device)
    model = InklingMelFlowTalker().to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded InklingMelFlowTalker (ep {ckpt['epoch']}, val_fm={ckpt['val_fm']:.4f}, val_dur={ckpt['val_dur']:.4f})", flush=True)

    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    mel_data = torch.load(str(pmel / "mel_dataset.pt"), map_location="cpu", weights_only=False)["data"]
    coda_data = torch.load(str(p2b / "inkling_coda_v2.pt"), map_location="cpu", weights_only=False)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    vocos = Vocos24k.from_pretrained().to(device).eval()
    whisper = FasterWhisper("base.en", device="cuda", compute_type="float16")

    def get_l0(row: dict) -> torch.Tensor:
        if row["id"] in mel_data:
            tids = mel_data[row["id"]]["token_ids"].long()
        else:
            tids = torch.tensor(ink_tok.encode(row["text"], add_special_tokens=False), dtype=torch.long)
        return emb_table[tids].to(device=device, dtype=torch.float32)

    @torch.inference_mode()
    def dec_mel(m_t100: torch.Tensor) -> np.ndarray:
        return vocos.decode_mel(m_t100.transpose(0, 1).unsqueeze(0).to(device))[0].cpu().numpy()

    def transcribe(wav24: np.ndarray, save_path: Path | None = None) -> str:
        if save_path is not None:
            sf.write(str(save_path), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        wav16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(wav16, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()

    report: dict = {"ckpt_meta": {"epoch": ckpt["epoch"], "val_fm": ckpt["val_fm"], "val_dur": ckpt["val_dur"]}}

    # 1. Vocos-24kHz Oracle (n=20 val)
    print("\n=== 1. Vocos-24kHz Log-Mel Oracle (n=20 val) ===", flush=True)
    ow, orr = [], []
    for idx, row in enumerate(val20):
        wav = dec_mel(mel_data[row["id"]]["mel"].float())
        hyp = transcribe(wav, (wav_dir / f"vocos_oracle_{row['id']}.wav") if idx < 3 else None)
        w, rec = score_wer_recall(row["text"], hyp)
        ow.append(w)
        orr.append(rec)
    report["vocos_oracle"] = {"wer": round(float(np.mean(ow)), 4), "recall": round(float(np.mean(orr)), 4)}
    print(f"  [Vocos-24k oracle] WER={np.mean(ow):.3f} | recall={100*np.mean(orr):.1f}%", flush=True)

    # 2. CFG Sweep on 8 LJSpeech val clips
    print("\n=== 2. CFG Sweep (n=8 val, 32-step sway Midpoint ODE, rescale phi=0.7) ===", flush=True)
    best_cfg = (1e9, 2.0)
    for cfg_s in (1.5, 2.0, 2.5):
        ws, rs = [], []
        for row in val20[:8]:
            c = coda_data[row["id"]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(get_l0(row), c["l18"].to(device), c["l23"].to(device), steps=32, cfg_scale=cfg_s, cfg_rescale_phi=0.7, sway=-0.5, seed=0)
            hyp = transcribe(dec_mel(x_hat * std_mel + mu_mel))
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
        mw, mr = float(np.mean(ws)), float(np.mean(rs))
        print(f"  [cfg={cfg_s:.1f}] WER={mw:.3f} | recall={100*mr:5.1f}%", flush=True)
        if mw < best_cfg[0]:
            best_cfg = (mw, cfg_s)
    cfg_star = best_cfg[1]

    # 3. Exact Same 20 LJSpeech Val Clips (pred_dur vs gt_dur)
    print(f"\n=== 3. Exact Same 20 LJSpeech Val Clips (Mel+Vocos, cfg={cfg_star}) ===", flush=True)
    for mode in ("pred_dur", "gt_dur"):
        ws, rs, samps = [], [], []
        for idx, row in enumerate(val20):
            c = coda_data[row["id"]]
            gd = mel_data[row["id"]]["durations"] if mode == "gt_dur" else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(get_l0(row), c["l18"].to(device), c["l23"].to(device), gt_durs=gd, steps=32, cfg_scale=cfg_star, cfg_rescale_phi=0.7, sway=-0.5, seed=0)
            wav = dec_mel(x_hat * std_mel + mu_mel)
            wp = (wav_dir / f"mel_val_{mode}_{row['id']}.wav") if idx < 8 else None
            hyp = transcribe(wav, wp)
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
            if len(samps) < 6:
                samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        report[f"val20_{mode}"] = {"cfg": cfg_star, "wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4), "samples": samps}
        print(f"  [val20 {mode:8s}] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)
        if mode == "pred_dur":
            for s in samps[:4]:
                print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}", flush=True)

    # 4. Full 30 HELD_OUT_REPLIES
    print(f"\n=== 4. Full 30 Held-Out Replies (Mel+Vocos, cfg={cfg_star}) ===", flush=True)
    ws, rs, samps, lat_ms = [], [], [], []
    for idx, row in enumerate(eval30):
        c = coda_data[row["id"]]
        torch.cuda.synchronize()
        ts = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(get_l0(row), c["l18"].to(device), c["l23"].to(device), steps=32, cfg_scale=cfg_star, cfg_rescale_phi=0.7, sway=-0.5, seed=0)
        wav = dec_mel(x_hat * std_mel + mu_mel)
        torch.cuda.synchronize()
        lat_ms.append((time.time() - ts) * 1000.0)
        wp = (wav_dir / f"mel_{row['id']}.wav") if idx < 12 else None
        hyp = transcribe(wav, wp)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
        samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
    report["held_out_30"] = {
        "cfg": cfg_star,
        "wer": round(float(np.mean(ws)), 4),
        "recall": round(float(np.mean(rs)), 4),
        "mean_synth_ms": round(float(np.mean(lat_ms)), 1),
        "samples": samps,
    }
    print(f"  [30-clip Mel+Vocos] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}% | synth={np.mean(lat_ms):.0f} ms/clip", flush=True)
    for s in samps[:8]:
        print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}", flush=True)

    out_json = pmel / "phase3a_mel_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Mel+Vocos report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
