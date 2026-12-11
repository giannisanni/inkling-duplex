"""Phase 4 Step 4b: Evaluate Single Expressive Conversational Voice (CausalARMelPatchTalker -> Vocos-24kHz).

Evaluates KV-cached streaming 64ms Mel-patch synthesis on:
  1. Held-out Expresso ex04 conversational val (20 clips across natural & expressive styles)
  2. Exact same 30 held-out OOD assistant replies (zero reply text!)
  3. 8 Emotional Prompts (happy, sad, confused, laughing, whisper, emphasis, default) driven purely by Inkling L18/L23!
Also measures exact streaming Time-to-First-Audio (TTFA) and real-time factor (RTF) on GPU 2.
"""

from __future__ import annotations

import argparse
import glob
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
from inkling_duplex.phase4_train_ar_mel import CausalARMelPatchTalker, PATCH_DIM, REF_PATCHES
from inkling_duplex.vocos_24k import Vocos24k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="data/phase4/ckpts/best_ex04_voice.pt")
    ap.add_argument("--out-dir", type=str, default="data/phase4/eval_wavs")
    ap.add_argument("--report", type=str, default="data/phase4/phase4_eval_report.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p4 = root / "data" / "phase4"
    wav_dir = root / args.out_dir
    wav_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(root / args.ckpt), map_location="cpu", weights_only=False)
    mu_mel = ckpt["mu_mel"].to(device)
    std_mel = ckpt["std_mel"].to(device)
    style_refs: dict[str, torch.Tensor] = ckpt["ex04_style_refs"]

    model = CausalARMelPatchTalker().to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(
        f"Loaded {Path(args.ckpt).name} (stage={ckpt['stage']}, ep={ckpt['epoch']}, "
        f"val_fm={ckpt['val_fm']:.4f}, val_dur={ckpt['val_dur']:.4f})",
        flush=True,
    )

    emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    eval_coda = torch.load(str(p4 / "coda_shards" / "coda_eval.pt"), map_location="cpu", weights_only=False)
    p3a_coda = torch.load(str(root / "data" / "phase3a" / "coda_shards" / "coda_eval.pt"), map_location="cpu", weights_only=False)
    eval_coda.update(p3a_coda)
    manifest = json.loads((p4 / "manifest_4.json").read_text())
    p3a_manifest = json.loads((root / "data" / "phase3a" / "manifest_3a.json").read_text())
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    # Load 20 held-out ex04 conversational + read val clips
    val_rows = [r for r in manifest if r["split"] in ("val_ex04_conv", "val_ex04_read")][:20]
    val_ids = {r["id"] for r in val_rows}
    val_mels: dict[str, dict] = {}
    val_codas: dict[str, dict] = {}
    for mp in sorted(glob.glob(str(p4 / "mel_shards" / "mel_r*.pt"))):
        sh = torch.load(mp, map_location="cpu", weights_only=False)
        hits = [cid for cid in sh if cid in val_ids]
        if hits:
            csh = torch.load(str(p4 / "coda_shards" / f"coda_{Path(mp).name}"), map_location="cpu", weights_only=False)
            for cid in hits:
                if cid in csh:
                    val_mels[cid] = sh[cid]
                    val_codas[cid] = csh[cid]
            del csh
        del sh

    eval30 = [r for r in manifest if r["split"] == "eval"]
    eval_emo = [r for r in p3a_manifest if r["split"] == "eval_emo"]

    vocos = Vocos24k.from_pretrained().to(device).eval()
    whisper = FasterWhisper("base.en", device="cuda", compute_type="float16")

    def get_ref(style: str) -> torch.Tensor:
        raw = style_refs.get(style)
        if raw is None:
            raw = style_refs.get("default")
        if raw is None:
            raw = next(iter(style_refs.values()))
        mn = (raw.float().to(device) - mu_mel) / std_mel
        return mn.view(REF_PATCHES, PATCH_DIM)

    @torch.inference_mode()
    def synth_one(
        tids: list[int], l18: torch.Tensor, l23: torch.Tensor, style: str, cfg: float = 2.0, steps: int = 14
    ) -> tuple[np.ndarray, float, float]:
        l0 = emb_table[torch.tensor(tids, dtype=torch.long)].to(device=device, dtype=torch.float32)
        pref = get_ref(style)
        ts = time.perf_counter()
        ttfa = 0.0
        patches = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for pi, p in enumerate(
                model.synthesize_stream(l0, l18.to(device).float(), l23.to(device).float(), pref, steps=steps, cfg_scale=cfg, seed=0)
            ):
                if pi == 0:
                    ttfa = (time.perf_counter() - ts) * 1000.0
                patches.append(p)
        mel_n = torch.cat(patches, dim=0)
        mel = (mel_n * std_mel + mu_mel).transpose(0, 1).unsqueeze(0)
        wav24 = vocos.decode_mel(mel)[0].float().cpu().numpy()
        tot_ms = (time.perf_counter() - ts) * 1000.0
        return wav24, ttfa, tot_ms

    def score_wav(wav24: np.ndarray, ref_text: str, save_p: Path | None = None) -> tuple[float, float, str]:
        if save_p is not None:
            sf.write(str(save_p), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        w16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(w16, language="en", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        w, rec = score_wer_recall(ref_text, hyp)
        return w, rec, hyp

    report: dict = {"ckpt": args.ckpt, "epoch": ckpt["epoch"], "val_fm": ckpt["val_fm"]}

    # 1. Quick CFG sweep on 6 held-out ex04 clips
    best_cfg = (1e9, 2.0)
    print("\n=== 1. CFG Sweep (n=6 held-out ex04 conversational clips, 14-step sway ODE) ===", flush=True)
    for cfg in (1.5, 2.0, 2.5):
        ws, rs = [], []
        for r in val_rows[:6]:
            if r["id"] not in val_codas:
                continue
            wav, _, _ = synth_one(val_mels[r["id"]]["token_ids"].tolist(), val_codas[r["id"]]["l18"], val_codas[r["id"]]["l23"], r["style"], cfg=cfg)
            w, rec, _ = score_wav(wav, r["text"])
            ws.append(w)
            rs.append(rec)
        mw, mr = float(np.mean(ws)), float(np.mean(rs))
        print(f"  [cfg={cfg:.1f}] WER={mw:.3f} | recall={100*mr:5.1f}%", flush=True)
        if mw < best_cfg[0]:
            best_cfg = (mw, cfg)
    cfg_star = best_cfg[1]

    # 2. Held-out ex04 conversational + expressive val (n=20)
    print(f"\n=== 2. Held-Out Expresso ex04 Conversational Val (n=20, cfg={cfg_star}) ===", flush=True)
    ws, rs, samps = [], [], []
    for idx, r in enumerate(val_rows):
        if r["id"] not in val_codas:
            continue
        sp = wav_dir / f"ex04_val_{idx:02d}_{r['style']}.wav" if idx < 10 else None
        wav, ttfa, tot = synth_one(val_mels[r["id"]]["token_ids"].tolist(), val_codas[r["id"]]["l18"], val_codas[r["id"]]["l23"], r["style"], cfg=cfg_star)
        w, rec, hyp = score_wav(wav, r["text"], sp)
        ws.append(w)
        rs.append(rec)
        samps.append({"id": r["id"], "style": r["style"], "ref": r["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        if idx < 6:
            print(f"  [{r['style']:9s}] WER={w:.2f} rec={100*rec:3.0f}% | {hyp}", flush=True)
    report["val_ex04"] = {"cfg": cfg_star, "wer": round(float(np.mean(ws)), 4), "recall": round(float(np.mean(rs)), 4), "samples": samps}
    print(f"  [ex04 val20] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}%", flush=True)

    # 3. Full 30 OOD Held-out Assistant Replies
    print(f"\n=== 3. Exact 30 Held-Out OOD Assistant Replies (ex04 AR-Mel, cfg={cfg_star}) ===", flush=True)
    ws, rs, ttfas, tots, samps = [], [], [], [], []
    for idx, r in enumerate(eval30):
        c = eval_coda[r["id"]]
        tids = ink_tok.encode(r["text"], add_special_tokens=False)
        sp = wav_dir / f"p4_{r['id']}.wav" if idx < 12 else None
        wav, ttfa, tot = synth_one(tids, c["l18"], c["l23"], "default", cfg=cfg_star)
        w, rec, hyp = score_wav(wav, r["text"], sp)
        ws.append(w)
        rs.append(rec)
        ttfas.append(ttfa)
        tots.append(tot)
        samps.append({"id": r["id"], "ref": r["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        if idx < 10:
            print(f"  {r['id']} (WER={w:.2f}, rec={100*rec:3.0f}%, ttfa={ttfa:.0f}ms): {hyp}", flush=True)
    report["ood30"] = {
        "wer": round(float(np.mean(ws)), 4),
        "recall": round(float(np.mean(rs)), 4),
        "ttfa_ms": round(float(np.mean(ttfas)), 1),
        "synth_ms": round(float(np.mean(tots)), 1),
        "samples": samps,
    }
    print(f"  [30-clip OOD] WER={np.mean(ws):.3f} | recall={100*np.mean(rs):.1f}% | TTFA={np.mean(ttfas):.1f}ms | full={np.mean(tots):.0f}ms", flush=True)

    # 4. 8 Emotional Expressive Prompts (pure Inkling L18/L23 + ex04 style prefix)
    print(f"\n=== 4. 8 Expressive Emotional Prompts (ex04 Single Voice, cfg={cfg_star}) ===", flush=True)
    emo_samps = []
    for r in eval_emo:
        c = eval_coda[r["id"]]
        tids = ink_tok.encode(r["text"], add_special_tokens=False)
        sp = wav_dir / f"p4_emo_{r['style']}_{r['id']}.wav"
        wav, ttfa, tot = synth_one(tids, c["l18"], c["l23"], r["style"], cfg=cfg_star)
        w, rec, hyp = score_wav(wav, r["text"], sp)
        emo_samps.append({"id": r["id"], "style": r["style"], "ref": r["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        print(f"  [{r['style']:9s}] WER={w:.2f} rec={100*rec:3.0f}% | {hyp}", flush=True)
    report["emo8"] = {"wer": round(float(np.mean([s["wer"] for s in emo_samps])), 4), "samples": emo_samps}

    out_rep = root / args.report
    out_rep.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Phase 4 report -> {out_rep} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
