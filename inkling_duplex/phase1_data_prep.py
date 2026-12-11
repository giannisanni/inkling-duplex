"""Prepare 10,000-clip Phase 1 dataset: VoiceAssistant-400K (5k real spoken questions) + LibriSpeech (4k) + DSP acoustic augs (1k)."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

from .data_prep_substrate import add_reverb, clean_text, make_bursts, normalize_peak, save_wav, shift_pitch
from .qa_bank import SPOKEN_QA_ITEMS

SR = 16000


def norm_cmp(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", s.lower()).strip()


def decode_audio_field(field: dict) -> tuple[np.ndarray, int]:
    if field.get("array") is not None:
        wav = np.asarray(field["array"], dtype="float32")
        sr = int(field.get("sampling_rate", SR))
    elif field.get("bytes") is not None:
        wav, sr = sf.read(io.BytesIO(field["bytes"]), dtype="float32")
    elif field.get("path"):
        wav, sr = sf.read(field["path"], dtype="float32")
    else:
        raise ValueError(f"Unsupported audio dict keys: {list(field.keys())}")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return normalize_peak(wav), SR


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_root = root / "data" / "phase1"
    wav_root = out_root / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    # Strictly exclude our 60 held-out QA questions so evaluation stays 100% unseen!
    held_out_qs = {norm_cmp(q) for _, q, _ in SPOKEN_QA_ITEMS}
    # Also exclude the 5 held-out acoustic eval speakers from Phase 0
    ac_eval_path = root / "data" / "phase0_sub" / "acoustic_eval.json"
    held_out_spks = set()
    if ac_eval_path.exists():
        held_out_spks = {int(r["speaker_id"]) for r in json.loads(ac_eval_path.read_text())}
    print(f"Excluding {len(held_out_qs)} held-out QA strings and {len(held_out_spks)} held-out LibriSpeech speakers.")

    manifest: list[dict] = []

    # ------------------------------------------------------------------
    # 1. VoiceAssistant-400K (5,000 real spoken questions via direct parquet shards — ~30s!)
    # ------------------------------------------------------------------
    print("Downloading VA-400K parquet shards directly (target: 5000)...", flush=True)
    n_va = 0
    n_skip = 0
    for shard_i in range(25):
        if n_va >= 5000:
            break
        fname = f"data/train-{shard_i:05d}-of-00853.parquet"
        local_pq = hf_hub_download("worstchan/VoiceAssistant-400K-SLAM-Omni", fname, repo_type="dataset")
        tbl = pq.read_table(local_pq, columns=["question", "question_audio"])
        qs = tbl["question"].to_pylist()
        audios = tbl["question_audio"].to_pylist()
        for qraw, qa in zip(qs, audios):
            if n_va >= 5000:
                break
            qtext = " ".join((qraw or "").strip().split())
            if not qtext or len(qtext.split()) < 3 or len(qtext.split()) > 35:
                n_skip += 1
                continue
            if norm_cmp(qtext) in held_out_qs:
                n_skip += 1
                continue
            if not all(32 <= ord(c) < 127 for c in qtext):
                n_skip += 1
                continue
            if not qa or not qa.get("array"):
                n_skip += 1
                continue
            try:
                wav, _ = decode_audio_field(qa)
            except Exception as e:
                if n_skip < 5:
                    print(f"  [va decode err] {type(e).__name__}: {e}", flush=True)
                n_skip += 1
                continue
            dur = len(wav) / SR
            if dur < 1.0 or dur > 10.0:
                n_skip += 1
                continue

            cid = f"va_{n_va:05d}"
            rel = f"wavs/{cid}.wav"
            save_wav(out_root / rel, wav)
            manifest.append(
                {
                    "id": cid,
                    "source": "va400k",
                    "text": qtext,
                    "align_text": qtext,
                    "acoustic_prefix": "",
                    "wav": rel,
                    "dur": round(dur, 3),
                }
            )
            n_va += 1
            if n_va % 1000 == 0:
                print(f"  VA-400K: {n_va}/5000 (shard {shard_i}, skipped {n_skip}, {time.time()-t0:.1f}s)", flush=True)
        # Keep HF cache clean: delete resolved blob if needed? Small (~100MB/shard), ~1.2GB total, fine on 88GB free.

    print(f"Collected {n_va} VoiceAssistant-400K clips in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. LibriSpeech train.clean.100 (4,000 real human utterances + 500 base for acoustic augs)
    # ------------------------------------------------------------------
    print("Streaming openslr/librispeech_asr train.clean.100 (target: 4000 + 500 aug bases)...", flush=True)
    ls_ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ls_ds = ls_ds.cast_column("audio", Audio(decode=False))

    n_ls = 0
    aug_bases: list[tuple[np.ndarray, str, int]] = []
    for row in ls_ds:
        if n_ls >= 4000 and len(aug_bases) >= 500:
            break
        spk = int(row["speaker_id"])
        if spk in held_out_spks:
            continue
        try:
            wav, _ = decode_audio_field(row["audio"])
        except Exception:
            continue
        dur = len(wav) / SR
        if dur < 1.5 or dur > 10.0:
            continue
        txt = clean_text(row["text"])
        if not txt or len(txt.split()) < 3:
            continue

        if n_ls < 4000:
            cid = f"ls_{n_ls:05d}"
            rel = f"wavs/{cid}.wav"
            save_wav(out_root / rel, wav)
            manifest.append(
                {
                    "id": cid,
                    "source": "librispeech",
                    "text": txt,
                    "align_text": txt,
                    "acoustic_prefix": "",
                    "wav": rel,
                    "dur": round(dur, 3),
                }
            )
            n_ls += 1
            if n_ls % 1000 == 0:
                print(f"  LibriSpeech: {n_ls}/4000 ({time.time()-t0:.1f}s)", flush=True)
        elif len(aug_bases) < 500:
            aug_bases.append((wav, txt, spk))

    print(f"Collected {n_ls} LibriSpeech clips + {len(aug_bases)} acoustic aug bases ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 3. Acoustic & Prosody Augmented clips (500 bases x 2 = 1,000 clips)
    # ------------------------------------------------------------------
    print("Generating 1,000 DSP acoustic/prosody augmented clips...", flush=True)
    n_aug = 0
    for i, (base, txt, _spk) in enumerate(aug_bases):
        # Cycle through 3 minimal-pair dimensions (reverb, pitch, burst count) so all 6 classes are balanced!
        pair_type = i % 3
        if pair_type == 0:
            variants = [
                ("dry", "[dry studio voice] ", base, txt),
                ("reverb", "[echoing indoor room reverb] ", add_reverb(base, seed=2000 + i), txt),
            ]
        elif pair_type == 1:
            variants = [
                ("pitch_low", "[deep low-pitched voice] ", shift_pitch(base, -4.5), txt),
                ("pitch_high", "[high-pitched voice] ", shift_pitch(base, +4.5), txt),
            ]
        else:
            short_txt = " ".join(txt.split()[:4])
            variants = [
                ("burst_1", "[one speech burst] ", make_bursts(base, 1), short_txt),
                ("burst_3", "[three repeated speech bursts] ", make_bursts(base, 3), f"{short_txt} {short_txt} {short_txt}"),
            ]
        for cond, prefix, wav_out, align_t in variants:
            cid = f"aug_{n_aug:05d}_{cond}"
            rel = f"wavs/{cid}.wav"
            dur = save_wav(out_root / rel, wav_out)
            manifest.append(
                {
                    "id": cid,
                    "source": f"aug_{cond}",
                    "text": prefix + align_t,
                    "align_text": align_t,
                    "acoustic_prefix": prefix,
                    "wav": rel,
                    "dur": round(dur, 3),
                }
            )
            n_aug += 1

    # Shuffle deterministically and split 9,700 train / 300 val
    rng = np.random.default_rng(42)
    order = rng.permutation(len(manifest))
    manifest = [manifest[int(i)] for i in order]
    for idx, row in enumerate(manifest):
        row["split"] = "val" if idx < 300 else "train"

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE: {len(manifest)} total Phase 1 clips written to {out_root} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
