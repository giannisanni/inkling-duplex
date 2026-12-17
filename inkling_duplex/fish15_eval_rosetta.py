"""Held-out Zero-Text Evaluation of Fish Speech 1.5 Rosetta Stone Adapter vs. Shuffled Control vs. Direct Fish 1.5 TTS.

Evaluates 20 unseen validation utterances from `data/phase4b/coda_shards/` (strictly held out via `md5 % 50 == 0`!)
using `faster-whisper` base.en to measure exact WER across 3 conditions:
  1. `fish15_rosetta_zerotext`: Inkling (L18, L23) -> FishRosettaAdapter -> continuous 1024-d embeds -> frozen Fish 1.5 -> Firefly-GAN
  2. `fish15_rosetta_shuffled`: Same pipeline with temporally shuffled Inkling (L18, L23) vectors (causal control!)
  3. `fish15_direct_text`: Direct text -> frozen Fish 1.5 -> Firefly-GAN (upper-bound oracle!)
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import time
from pathlib import Path

import soundfile as sf
import torch
from faster_whisper import WhisperModel
from transformers import AutoTokenizer

from inkling_duplex.fish15_engine import Fish15Engine

INK_MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")


def norm_wer(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", s.lower()).split()


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    r, h = norm_wer(ref), norm_wer(hyp)
    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m], max(1, n)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    fish_dir = root / "data" / "fish15"
    rosetta_v2 = fish_dir / "rosetta_ckpts" / "best_fish_rosetta_v2.pt"
    rosetta_ckpt = rosetta_v2 if rosetta_v2.exists() else (fish_dir / "rosetta_ckpts" / "best_fish_rosetta.pt")
    out_wav_dir = fish_dir / "eval_wavs_v2"
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    eng = Fish15Engine(fish_dir, rosetta_ckpt=rosetta_ckpt, device="cuda")
    voice_ref = "jenny" if "jenny" in eng.voice_refs else None
    ink_emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)

    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    whisper = WhisperModel("base.en", device="cuda", compute_type="float16")

    # Collect 20 strictly held-out val items from shards 12..15 (never even seen in shards 0..11!)
    val_items = []
    for sp in sorted(glob.glob(str(root / "data" / "phase4b" / "coda_shards" / "coda_*.pt")))[12:16]:
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, d in sh.items():
            h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
            if (h % 50) != 0:
                continue
            txt = ink_tok.decode(d["token_ids"].tolist(), skip_special_tokens=True).strip()
            words = txt.split()
            if 6 <= len(words) <= 22:
                l0 = ink_emb_table[d["token_ids"].long()]
                val_items.append((cid, txt, l0, d["l18"], d["l23"]))
                if len(val_items) >= 20:
                    break
        del sh
        if len(val_items) >= 20:
            break

    print(f"\nEvaluating {len(val_items)} strictly unseen utterances across 3 modes (voice_ref={voice_ref})...", flush=True)
    report: dict[str, dict] = {}

    for mode in ["fish15_rosetta_v2_zerotext", "fish15_rosetta_crossclip_ctrl", "fish15_direct_text"]:
        tot_err = tot_words = 0
        rows = []
        for idx, (cid, txt, l0, l18, l23) in enumerate(val_items):
            if mode == "fish15_rosetta_v2_zerotext":
                wav, meta = eng.synthesize_rosetta(l18, l23, l0=l0, voice_ref=voice_ref, shuffle_ctrl=False)
            elif mode == "fish15_rosetta_crossclip_ctrl":
                _, _, c_l0, c_l18, c_l23 = val_items[(idx + 1) % len(val_items)]
                wav, meta = eng.synthesize_rosetta(c_l18, c_l23, l0=c_l0, voice_ref=voice_ref, shuffle_ctrl=False)
            else:
                wav, meta = eng.synthesize_text(txt, voice_ref=voice_ref)

            wpath = out_wav_dir / f"{mode}_{idx:02d}.wav"
            sf.write(str(wpath), wav, 24000, subtype="PCM_16")

            segs, _ = whisper.transcribe(str(wpath), beam_size=1, language="en")
            hyp = " ".join(s.text.strip() for s in segs).strip()
            errs, nw = word_errors(txt, hyp)
            tot_err += errs
            tot_words += nw
            rows.append({"id": cid, "ref": txt, "hyp": hyp, "wer": round(errs / nw, 4), "meta": meta})
            if idx < 5:
                print(f"  [{mode:23s}] {idx:02d} WER={100*errs/nw:5.1f}% | REF: {txt[:55]} | HYP: {hyp[:55]}", flush=True)

        corpus_wer = tot_err / max(1, tot_words)
        mean_wer = sum(r["wer"] for r in rows) / max(1, len(rows))
        report[mode] = {
            "corpus_wer": round(corpus_wer, 4),
            "mean_wer": round(mean_wer, 4),
            "errors": tot_err,
            "words": tot_words,
            "samples": rows,
        }
        print(
            f"\n>>> [{mode:23s}] CORPUS WER = {100*corpus_wer:5.2f}% ({tot_err}/{tot_words}) | MEAN WER = {100*mean_wer:5.2f}%\n",
            flush=True,
        )

    out_json = fish_dir / "fish15_rosetta_eval.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved Fish 1.5 Rosetta eval report -> {out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
