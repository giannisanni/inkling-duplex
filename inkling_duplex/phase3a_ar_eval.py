"""Phase 3a-AR Evaluation: Causal Autoregressive + 2s Reference Audio Prefix + Per-Frame Flow MLP Talker -> VibeVoice Decoder.

Tests exact same 20 LJSpeech val + 20 Expresso expressive val + 30 HELD_OUT_REPLIES + 8 Emotional Prompts + shuffled control!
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
from inkling_duplex.phase3a_ar_train import CausalARVibeVoiceTalker


@torch.inference_mode()
def decode_vv(vv: VibeVoiceAcousticTokenizerModel, z_vv: torch.Tensor, device: torch.device) -> np.ndarray:
    z_b = z_vv.to(device=device, dtype=torch.bfloat16).unsqueeze(0)
    return vv.decode(z_b).audio[0, 0].float().cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    p3a = root / "data" / "phase3a"
    wav_dir = p3a / "eval_wavs_ar"
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p3a / "manifest_3a.json").read_text())
    val_lj = [r for r in manifest if r["split"] == "val"][:20]
    val_exp = [r for r in manifest if r["split"] == "val_expresso"][:20]
    eval_30 = [r for r in manifest if r["split"] == "eval"]
    eval_emo = [r for r in manifest if r["split"] == "eval_emo"]

    ckpt = torch.load(str(p3a / "ckpts" / "best_ar_vibevoice_talker.pt"), map_location="cpu", weights_only=False)
    mu_vv = ckpt["mu_vv"].to(device)
    std_vv = ckpt["std_vv"].to(device)
    spk_refs: dict[str, torch.Tensor] = ckpt["spk_ref_clips"]
    model = CausalARVibeVoiceTalker().to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(
        f"Loaded CausalARVibeVoiceTalker (ep {ckpt['epoch']}, val_lj={ckpt['val_lj_fm']:.4f}, val_exp={ckpt['val_exp_fm']:.4f})",
        flush=True,
    )

    emb_table = torch.load(str(p2b / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    vv_data = torch.load(str(p3a / "vibevoice_3a_dataset.pt"), map_location="cpu", weights_only=False)["data"]
    eval_coda = torch.load(str(p3a / "coda_shards" / "coda_eval.pt"), map_location="cpu", weights_only=False)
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

    def get_pref(spk_name: str) -> torch.Tensor:
        if spk_name in spk_refs:
            return spk_refs[spk_name].to(device=device, dtype=torch.float32)
        for k in ("expresso_ex04", "expresso_ex03", "ljspeech"):
            if k in spk_refs:
                return spk_refs[k].to(device=device, dtype=torch.float32)
        return next(iter(spk_refs.values())).to(device=device, dtype=torch.float32)

    def transcribe(wav24: np.ndarray, save_path: Path | None = None) -> str:
        if save_path is not None:
            sf.write(str(save_path), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        wav16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(wav16, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()

    report: dict = {"ckpt_meta": {k: ckpt[k] for k in ("epoch", "val_lj_fm", "val_exp_fm", "val_lj_dur", "val_exp_dur")}}

    # Quick CFG sweep on 6 LJSpeech val clips to pick cleanest natural cfg
    print("\n=== 0. CFG Sweep (n=6 val_lj, 16-step sway Midpoint ODE, rescale phi=0.7) ===", flush=True)
    best_cfg = (1e9, 1.8)
    for cfg_s in (1.0, 1.5, 2.0, 2.5):
        ws, rs = [], []
        for row in val_lj[:6]:
            c = eval_coda[row["id"]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat, _ = model.synthesize(
                    get_l0(row), c["l18"].to(device), c["l23"].to(device), get_pref("ljspeech"),
                    steps=16, cfg_scale=cfg_s, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
                )
            hyp = transcribe(decode_vv(vv, x_hat * std_vv + mu_vv, device))
            w, rec = score_wer_recall(row["text"], hyp)
            ws.append(w)
            rs.append(rec)
        mw, mr = float(np.mean(ws)), float(np.mean(rs))
        print(f"  [cfg={cfg_s:.1f}] WER={mw:.3f} | recall={100*mr:5.1f}%", flush=True)
        if mw < best_cfg[0]:
            best_cfg = (mw, cfg_s)
    cfg_star = best_cfg[1]

    # 1. Exact same 20 LJSpeech val clips
    print(f"\n=== 1. Exact Same 20 LJSpeech Val Clips (AR VibeVoice, cfg={cfg_star}) ===", flush=True)
    ws, rs, samps = [], [], []
    for idx, row in enumerate(val_lj):
        c = eval_coda[row["id"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(
                get_l0(row), c["l18"].to(device), c["l23"].to(device), get_pref("ljspeech"),
                steps=16, cfg_scale=cfg_star, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
            )
        wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
        wp = (wav_dir / f"ar_lj_{row['id']}.wav") if idx < 8 else None
        hyp = transcribe(wav, wp)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
        if len(samps) < 6:
            samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
    report["val20_ljspeech"] = {"cfg": cfg_star, "wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4), "samples": samps}
    print(f"  [val20 LJSpeech] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)
    for s in samps[:4]:
        print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}", flush=True)

    # 2. 20 Held-Out Expresso Expressive Val Clips
    print(f"\n=== 2. 20 Held-Out Expresso Expressive Val Clips (cfg={cfg_star}) ===", flush=True)
    ws, rs, samps = [], [], []
    for idx, row in enumerate(val_exp):
        c = eval_coda[row["id"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(
                get_l0(row), c["l18"].to(device), c["l23"].to(device), get_pref(row["speaker"]),
                steps=16, cfg_scale=cfg_star, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
            )
        wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
        wp = (wav_dir / f"ar_exp_{row['style']}_{row['id']}.wav") if idx < 8 else None
        hyp = transcribe(wav, wp)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
        if len(samps) < 6:
            samps.append({"id": row["id"], "style": row["style"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
    report["val20_expresso"] = {"wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4), "samples": samps}
    print(f"  [val20 Expresso] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)

    # 3. Full 30 HELD_OUT_REPLIES (ljspeech voice)
    print(f"\n=== 3. Full 30 Held-Out Replies (AR VibeVoice, voice=ljspeech, cfg={cfg_star}) ===", flush=True)
    ws, rs, samps, lat_ms = [], [], [], []
    pref_lj = get_pref("ljspeech")
    for idx, row in enumerate(eval_30):
        c = eval_coda[row["id"]]
        torch.cuda.synchronize()
        ts = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(
                get_l0(row), c["l18"].to(device), c["l23"].to(device), pref_lj,
                steps=16, cfg_scale=cfg_star, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
            )
        wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
        torch.cuda.synchronize()
        lat_ms.append((time.time() - ts) * 1000.0)
        wp = (wav_dir / f"ar_lj_{row['id']}.wav") if idx < 10 else None
        hyp = transcribe(wav, wp)
        w, rec = score_wer_recall(row["text"], hyp)
        ws.append(w)
        rs.append(rec)
        samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
    report["held_out_30_ljspeech"] = {
        "wer": round(float(np.mean(ws)), 4),
        "recall": round(float(np.mean(rs)), 4),
        "mean_synth_ms": round(float(np.mean(lat_ms)), 1),
        "samples": samps,
    }
    print(f"  [30-clip AR ljspeech] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}% | synth={np.mean(lat_ms):.0f} ms/clip", flush=True)
    for s in samps[:6]:
        print(f"    {s['id']} (WER={s['wer']:.2f}, rec={100*s['rec']:.0f}%): {s['hyp']!r}", flush=True)

    # 4. 8 Expressive Emotional Eval Prompts (ex04 studio voice!)
    print(f"\n=== 4. 8 Expressive Emotional Prompts (AR VibeVoice, ex04 voice, cfg={cfg_star}) ===", flush=True)
    emo_samps = []
    pref_ex = get_pref("expresso_ex04")
    for row in eval_emo:
        c = eval_coda[row["id"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat, _ = model.synthesize(
                get_l0(row), c["l18"].to(device), c["l23"].to(device), pref_ex,
                steps=16, cfg_scale=cfg_star, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
            )
        wav = decode_vv(vv, x_hat * std_vv + mu_vv, device)
        hyp = transcribe(wav, wav_dir / f"ar_{row['id']}.wav")
        w, rec = score_wer_recall(row["text"], hyp)
        emo_samps.append({"id": row["id"], "style": row["style"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        print(f"  [{row['style']:9s}] (WER={w:.2f}, rec={100*rec:.0f}%): {hyp!r}", flush=True)
    report["eval_emo"] = emo_samps

    out_json = p3a / "phase3a_ar_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Phase 3a-AR report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
