"""Held-out Zero-Text Evaluation of Caramel-2 Rosetta Stone v2 vs. Cross-Clip Control vs. Direct Caramel-2 Oracle."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from transformers import AutoTokenizer

from inkling_duplex.caramel_engine import Caramel2DualEngine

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
    c_dir = root / "data" / "caramel2"
    c_ros_v4 = c_dir / "rosetta_ckpts" / "best_caramel_rosetta_v4.pt"
    c_ros_v3 = c_dir / "rosetta_ckpts" / "best_caramel_rosetta_v3.pt"
    rosetta_ckpt = c_ros_v4 if c_ros_v4.exists() else (c_ros_v3 if c_ros_v3.exists() else (c_dir / "rosetta_ckpts" / "best_caramel_rosetta_v2.pt"))
    out_wav_dir = c_dir / "eval_wavs"
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    eng = Caramel2DualEngine(c_dir, rosetta_ckpt=rosetta_ckpt, device="cuda", graphs=True)
    ink_emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    whisper = WhisperModel("base.en", device="cuda", compute_type="float16")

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

    print(f"\nEvaluating {len(val_items)} strictly unseen utterances across 3 Caramel-2 modes...", flush=True)
    report: dict[str, dict] = {}

    for mode in ["caramel2_rosetta_v4_manifold12", "caramel2_rosetta_v4_raw7", "caramel2_rosetta_crossclip_ctrl", "caramel2_direct_text"]:
        tot_err = tot_words = 0
        ttfas = []
        rows = []
        for idx, (cid, txt, l0, l18, l23) in enumerate(val_items):
            ts = time.time()
            ttfa_ms = 0.0
            chunks = []
            if mode == "caramel2_rosetta_v4_manifold12":
                gen = eng.stream_rosetta(l0, l18, l23, voice="caramel-2-female", tone_style="normal", steps=12, manifold_proj=True, out_sr=24000)
            elif mode == "caramel2_rosetta_v4_raw7":
                gen = eng.stream_rosetta(l0, l18, l23, voice="caramel-2-female", tone_style="normal", steps=7, manifold_proj=False, out_sr=24000)
            elif mode == "caramel2_rosetta_crossclip_ctrl":
                _, _, c_l0, c_l18, c_l23 = val_items[(idx + 1) % len(val_items)]
                gen = eng.stream_rosetta(c_l0, c_l18, c_l23, voice="caramel-2-female", tone_style="normal", steps=12, manifold_proj=True, out_sr=24000)
            else:
                gen = eng.stream_text(txt, voice="caramel-2-female", tone_style="normal", steps=12, out_sr=24000)

            for ch in gen:
                if not chunks:
                    ttfa_ms = (time.time() - ts) * 1000.0
                chunks.append(ch)
            wav = np.concatenate(chunks) if chunks else np.zeros(4800, dtype=np.float32)
            ttfas.append(ttfa_ms)

            wpath = out_wav_dir / f"{mode}_{idx:02d}.wav"
            sf.write(str(wpath), wav, 24000, subtype="PCM_16")
            segs, _ = whisper.transcribe(str(wpath), beam_size=1, language="en")
            hyp = " ".join(s.text.strip() for s in segs).strip()
            errs, nw = word_errors(txt, hyp)
            tot_err += errs
            tot_words += nw
            rows.append({"id": cid, "ref": txt, "hyp": hyp, "wer": round(errs / nw, 4), "ttfa_ms": round(ttfa_ms, 1)})
            if idx < 5:
                print(f"  [{mode:30s}] {idx:02d} WER={100*errs/nw:5.1f}% TTFA={ttfa_ms:5.0f}ms | REF: {txt[:50]} | HYP: {hyp[:50]}", flush=True)

        corpus_wer = tot_err / max(1, tot_words)
        mean_wer = sum(r["wer"] for r in rows) / max(1, len(rows))
        med_ttfa = float(np.median(ttfas[1:])) if len(ttfas) > 1 else ttfas[0]
        report[mode] = {
            "corpus_wer": round(corpus_wer, 4),
            "mean_wer": round(mean_wer, 4),
            "median_ttfa_ms": round(med_ttfa, 1),
            "errors": tot_err,
            "words": tot_words,
            "samples": rows,
        }
        print(
            f"\n>>> [{mode:30s}] CORPUS WER = {100*corpus_wer:5.2f}% ({tot_err}/{tot_words}) | "
            f"MEAN WER = {100*mean_wer:5.2f}% | MED TTFA = {med_ttfa:.0f} ms\n",
            flush=True,
        )

    out_json = c_dir / "caramel2_rosetta_eval.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved Caramel-2 Rosetta eval report -> {out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
