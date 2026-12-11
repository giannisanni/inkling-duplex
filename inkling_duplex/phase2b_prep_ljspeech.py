"""Track 2b: Prepare 6,000 clean studio LJSpeech-1.1 clips + 30 held-out replies:
  1. Exact Wav2Vec2-base-960h Viterbi CTC forced word alignment -> trim leading/trailing silence beyond 80ms
  2. Exact Inkling BPE token -> 12.5 Hz frame durations `d_i` (cumulative-sum rounded, sum(d_i) == T)
  3. Exact kyutai/mimi continuous 512-d pre-RVQ encoder latents @ 12.5 Hz (zero quantization!)

Supports multi-GPU parallel extraction via --rank / --world-size, then --merge.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, AutoTokenizer, MimiModel, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc

INK_MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
CTC_ID = os.environ.get("CTC_MODEL", "facebook/wav2vec2-base-960h")
MIMI_ID = "kyutai/mimi"
MIMI_SR = 24000
MIMI_HOP = 1920  # 24000 / 12.5 Hz = 1920 samples per frame (80 ms)
CTC_SR = 16000


def build_manifest(root: Path, n_train: int = 5800, n_val: int = 200) -> list[dict]:
    lj_dir = root / "data" / "phase2" / "LJSpeech-1.1"
    meta_csv = lj_dir / "metadata.csv"
    wav_dir = lj_dir / "wavs"
    assert meta_csv.exists(), f"Missing {meta_csv}"

    candidates: list[dict] = []
    for line in meta_csv.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        clip_id, _raw, norm_txt = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not norm_txt or len(norm_txt) < 15:
            continue
        wp = wav_dir / f"{clip_id}.wav"
        if not wp.exists():
            continue
        info = sf.info(str(wp))
        dur = info.frames / float(info.samplerate)
        if 2.0 <= dur <= 9.0:
            candidates.append({"id": clip_id, "text": norm_txt, "wav": str(wp), "dur": round(dur, 3)})

    rng = random.Random(42)
    rng.shuffle(candidates)
    total = min(len(candidates), n_train + n_val)
    selected = candidates[:total]

    rows: list[dict] = []
    for i, c in enumerate(selected):
        c["split"] = "val" if i < n_val else "train"
        rows.append(c)

    # Also append the exact 30 held-out eval replies from Phase 2a for head-to-head comparison!
    p2a_manifest = root / "data" / "phase2a" / "shared_texts.json"
    if p2a_manifest.exists():
        for r in json.loads(p2a_manifest.read_text()):
            if r["split"] == "eval":
                rows.append({"id": r["id"], "text": r["text"], "wav": None, "dur": 0.0, "split": "eval"})

    out_dir = root / "data" / "phase2b"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(rows, indent=2))
    print(
        f"Built Phase 2b manifest: {sum(r['split']=='train' for r in rows)} train, "
        f"{sum(r['split']=='val' for r in rows)} val, {sum(r['split']=='eval' for r in rows)} eval "
        f"(from {len(candidates)} valid 2-9s LJSpeech clips)",
        flush=True,
    )
    return rows


def map_tokens_to_mimi_durations(
    text: str,
    tok,
    word_spans_sec: list[tuple[str, float, float]],
    trim_start: float,
    n_mimi_frames: int,
) -> tuple[list[int], list[int]] | None:
    """Map Inkling BPE tokens -> exact integer 12.5 Hz frame durations summing to `n_mimi_frames`."""
    tok_ids = tok.encode(text, add_special_tokens=False)
    if not tok_ids:
        return None

    # Reconstruct character spans of each Inkling token in `text`
    pieces = [tok.decode([tid]) for tid in tok_ids]
    tok_char_spans: list[tuple[int, int]] = []
    pos = 0
    for p in pieces:
        # Match against text tolerantly
        idx = text.find(p, pos)
        if idx != -1 and idx <= pos + 3:
            tok_char_spans.append((idx, idx + len(p)))
            pos = idx + len(p)
        else:
            tok_char_spans.append((pos, pos + len(p)))
            pos += len(p)
    total_chars = max(pos, len(text), 1)

    # Locate each CTC-aligned word in `text`
    raw_words = list(re.finditer(r"\S+", text))
    # Filter raw_words the same way word_spans_from_ctc does (non-empty A-Z')
    valid_raw = [m for m in raw_words if re.sub(r"[^A-Z']", "", m.group(0).upper())]
    if len(valid_raw) != len(word_spans_sec):
        return None

    # Build piecewise-linear char_pos -> time_sec (relative to trim_start, clamped to [0, T_sec])
    t_total = n_mimi_frames / 12.5
    anchors_c = [0.0]
    anchors_t = [0.0]
    for m, (_w, ws, we) in zip(valid_raw, word_spans_sec):
        c0, c1 = float(m.start()), float(m.end())
        t0 = max(anchors_t[-1], min(t_total, ws - trim_start))
        t1 = max(t0, min(t_total, we - trim_start))
        if c0 > anchors_c[-1]:
            anchors_c.append(c0)
            anchors_t.append(t0)
        if c1 > anchors_c[-1]:
            anchors_c.append(c1)
            anchors_t.append(t1)
    if anchors_c[-1] < float(total_chars):
        anchors_c.append(float(total_chars))
        anchors_t.append(t_total)
    else:
        anchors_t[-1] = t_total

    ac = np.array(anchors_c, dtype=np.float64)
    at = np.array(anchors_t, dtype=np.float64)

    # Interpolate each token's end time -> cumulative 12.5 Hz frame index
    cum_frames: list[int] = []
    prev_f = 0
    for i, (_c0, c1) in enumerate(tok_char_spans):
        if i == len(tok_char_spans) - 1:
            f_end = n_mimi_frames
        else:
            t_end = float(np.interp(float(c1), ac, at))
            f_end = int(round(t_end * 12.5))
            f_end = max(prev_f, min(n_mimi_frames, f_end))
        cum_frames.append(f_end)
        prev_f = f_end

    durs = [cum_frames[0]] + [cum_frames[i] - cum_frames[i - 1] for i in range(1, len(cum_frames))]
    assert sum(durs) == n_mimi_frames and all(d >= 0 for d in durs)
    return tok_ids, durs


@torch.inference_mode()
def extract_mimi_continuous(mimi: MimiModel, wav24: np.ndarray, device: torch.device) -> torch.Tensor:
    """Encode 24 kHz audio -> continuous 12.5 Hz pre-RVQ Mimi latents `(T, 512)` float16."""
    # Ensure exact multiple of MIMI_HOP (1920)
    n_frames = max(1, int(round(len(wav24) / MIMI_HOP)))
    target_len = n_frames * MIMI_HOP
    if len(wav24) < target_len:
        wav24 = np.pad(wav24, (0, target_len - len(wav24)))
    else:
        wav24 = wav24[:target_len]
    x = torch.from_numpy(wav24.astype(np.float32)).to(device).view(1, 1, -1)
    emb = mimi.encoder(x)
    enc_out = mimi.encoder_transformer(emb.transpose(1, 2), use_cache=False, return_dict=False)
    emb = enc_out[0].transpose(1, 2)
    z = mimi.downsample(emb)  # (1, 512, T_12.5)
    return z[0].transpose(0, 1).detach().cpu().to(torch.float16)  # (T, 512)


@torch.inference_mode()
def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase2b"
    manifest_path = out_dir / "manifest.json"
    if rank == 0 and not manifest_path.exists():
        build_manifest(root)
    else:
        for _ in range(60):
            if manifest_path.exists():
                break
            time.sleep(0.5)
    rows = [r for r in json.loads(manifest_path.read_text()) if r["split"] in ("train", "val")]
    my_rows = rows[rank::world_size]
    print(f"[rank {rank}/{world_size}] Extracting Mimi continuous + CTC durations for {len(my_rows)} clips...", flush=True)

    device = torch.device("cuda")
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()
    mimi = MimiModel.from_pretrained(MIMI_ID).to(device).eval()

    results: dict[str, dict] = {}
    n_fail = 0
    for idx, row in enumerate(my_rows):
        wav_raw, sr = sf.read(row["wav"], dtype="float32")
        if wav_raw.ndim > 1:
            wav_raw = wav_raw.mean(axis=1)
        wav16 = librosa.resample(wav_raw, orig_sr=sr, target_sr=CTC_SR) if sr != CTC_SR else wav_raw
        wav24 = librosa.resample(wav_raw, orig_sr=sr, target_sr=MIMI_SR) if sr != MIMI_SR else wav_raw

        # CTC forced alignment
        inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
        logits = ctc_model(inp).logits[0]  # (T_50hz, V)
        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
        w_spans_50 = word_spans_from_ctc(log_probs, row["text"], ctc_vocab)
        if not w_spans_50:
            n_fail += 1
            continue

        # Convert 50 Hz CTC frames to seconds using exact duration ratio
        sec_per_ctc = (len(wav16) / float(CTC_SR)) / float(log_probs.shape[0])
        w_spans_sec = [(w, s * sec_per_ctc, e * sec_per_ctc) for (w, s, e) in w_spans_50]

        # Trim silence beyond 80ms before first word and 120ms after last word
        dur_sec = len(wav24) / float(MIMI_SR)
        trim_s = max(0.0, w_spans_sec[0][1] - 0.08)
        trim_e = min(dur_sec, w_spans_sec[-1][2] + 0.12)
        s24 = int(round(trim_s * MIMI_SR))
        e24 = int(round(trim_e * MIMI_SR))
        wav24_trim = wav24[s24:e24]
        if len(wav24_trim) < MIMI_HOP * 6:
            n_fail += 1
            continue

        z_mimi = extract_mimi_continuous(mimi, wav24_trim, device)  # (T, 512) fp16
        T = int(z_mimi.shape[0])
        mapped = map_tokens_to_mimi_durations(row["text"], ink_tok, w_spans_sec, trim_s, T)
        if mapped is None:
            n_fail += 1
            continue
        tok_ids, durs = mapped
        results[row["id"]] = {
            "split": row["split"],
            "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
            "durations": torch.tensor(durs, dtype=torch.int16),
            "z_mimi": z_mimi,  # (T, 512) fp16
        }

        if (idx + 1) % 500 == 0 or (idx + 1) == len(my_rows):
            print(
                f"  [rank {rank}] {idx + 1}/{len(my_rows)} ok={len(results)} fail={n_fail} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    dst = out_dir / f"mimi_rank{rank}.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(results, str(tmp))
    os.replace(tmp, dst)
    print(f"[rank {rank}] Saved {len(results)} clips to {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def merge_shards(root: Path, world_size: int) -> None:
    out_dir = root / "data" / "phase2b"
    merged: dict[str, dict] = {}
    for r in range(world_size):
        p = out_dir / f"mimi_rank{r}.pt"
        merged.update(torch.load(str(p), map_location="cpu", weights_only=False))

    # Compute exact channel-wise mean & std over TRAIN split continuous Mimi latents
    s1 = torch.zeros(512, dtype=torch.float64)
    s2 = torch.zeros(512, dtype=torch.float64)
    n_frames = 0
    for item in merged.values():
        if item["split"] == "train":
            z = item["z_mimi"].to(torch.float64)
            s1 += z.sum(dim=0)
            s2 += (z * z).sum(dim=0)
            n_frames += z.shape[0]
    mu = (s1 / n_frames).to(torch.float32)
    var = (s2 / n_frames - (s1 / n_frames) ** 2).clamp_min(1e-6)
    std = var.sqrt().to(torch.float32)

    dst = out_dir / "mimi_dataset.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"mu_mimi": mu, "std_mimi": std, "n_train_frames": n_frames, "data": merged}, str(tmp))
    os.replace(tmp, dst)
    for r in range(world_size):
        (out_dir / f"mimi_rank{r}.pt").unlink(missing_ok=True)
    print(
        f"Merged {len(merged)} clips ({n_frames} train 12.5 Hz frames) -> {dst} ({dst.stat().st_size/1e6:.1f} MB) | "
        f"mu_norm={mu.norm():.4f} std_mean={std.mean():.4f} std_min={std.min():.4f} std_max={std.max():.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.build_manifest:
        build_manifest(root)
    elif args.merge:
        merge_shards(root, args.world_size)
    else:
        run_worker(root, args.rank, args.world_size)


if __name__ == "__main__":
    main()
