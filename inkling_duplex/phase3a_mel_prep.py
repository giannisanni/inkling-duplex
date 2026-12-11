"""Track 3a-Mel Step 1: Extract exact Vocos-24kHz 100-bin Log-Mels (@ 93.75 Hz, hop=256) + exact CTC token durations
for all 12,828 LJSpeech clips (100% apples-to-apples with Track 2b Mimi & Track 2c VibeVoice!).

Runs across all 3 GPUs in ~60 seconds total!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc
from inkling_duplex.phase2b_prep_ljspeech import CTC_ID, CTC_SR, INK_MODEL
from inkling_duplex.vocos_24k import Vocos24k

MEL_SR = 24000
MEL_HOP = 256  # 24000 / 256 = 93.75 Hz (10.67 ms/frame)
MEL_HZ = MEL_SR / float(MEL_HOP)


def map_tokens_to_mel_durations(
    text: str,
    tok,
    word_spans_sec: list[tuple[str, float, float]],
    trim_start: float,
    n_mel_frames: int,
) -> tuple[list[int], list[int]] | None:
    tok_ids = tok.encode(text, add_special_tokens=False)
    if not tok_ids:
        return None
    pieces = [tok.decode([tid]) for tid in tok_ids]
    tok_char_spans: list[tuple[int, int]] = []
    pos = 0
    for p in pieces:
        idx = text.find(p, pos)
        if idx != -1 and idx <= pos + 3:
            tok_char_spans.append((idx, idx + len(p)))
            pos = idx + len(p)
        else:
            tok_char_spans.append((pos, pos + len(p)))
            pos += len(p)
    total_chars = max(pos, len(text), 1)

    raw_words = list(re.finditer(r"\S+", text))
    valid_raw = [m for m in raw_words if re.sub(r"[^A-Z']", "", m.group(0).upper())]
    if len(valid_raw) != len(word_spans_sec):
        return None

    t_total = n_mel_frames / MEL_HZ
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

    cum_frames: list[int] = []
    prev_f = 0
    for i, (_c0, c1) in enumerate(tok_char_spans):
        if i == len(tok_char_spans) - 1:
            f_end = n_mel_frames
        else:
            t_end = float(np.interp(float(c1), ac, at))
            f_end = int(round(t_end * MEL_HZ))
            f_end = max(prev_f, min(n_mel_frames, f_end))
        cum_frames.append(f_end)
        prev_f = f_end

    durs = [cum_frames[0]] + [cum_frames[i] - cum_frames[i - 1] for i in range(1, len(cum_frames))]
    assert sum(durs) == n_mel_frames and all(d >= 0 for d in durs)
    return tok_ids, durs


@torch.inference_mode()
def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    p2b = root / "data" / "phase2b"
    out_dir = root / "data" / "phase3a_mel"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [r for r in json.loads((p2b / "manifest_v2.json").read_text()) if r["split"] in ("train", "val")]
    my_rows = rows[rank::world_size]
    print(f"[rank {rank}/{world_size}] Extracting Vocos 100-bin Log-Mel + CTC durations for {len(my_rows)} LJSpeech clips...", flush=True)

    device = torch.device("cuda")
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()
    vocos = Vocos24k.from_pretrained().to(device).eval()

    results: dict[str, dict] = {}
    n_fail = 0
    for idx, row in enumerate(my_rows):
        wav_raw, sr = sf.read(row["wav"], dtype="float32")
        if wav_raw.ndim > 1:
            wav_raw = wav_raw.mean(axis=1)
        wav16 = librosa.resample(wav_raw, orig_sr=sr, target_sr=CTC_SR) if sr != CTC_SR else wav_raw
        wav24 = librosa.resample(wav_raw, orig_sr=sr, target_sr=MEL_SR) if sr != MEL_SR else wav_raw

        inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
        logits = ctc_model(inp).logits[0]
        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
        w_spans_50 = word_spans_from_ctc(log_probs, row["text"], ctc_vocab)
        if not w_spans_50:
            n_fail += 1
            continue

        sec_per_ctc = (len(wav16) / float(CTC_SR)) / float(log_probs.shape[0])
        w_spans_sec = [(w, s * sec_per_ctc, e * sec_per_ctc) for (w, s, e) in w_spans_50]

        dur_sec = len(wav24) / float(MEL_SR)
        trim_s = max(0.0, w_spans_sec[0][1] - 0.08)
        trim_e = min(dur_sec, w_spans_sec[-1][2] + 0.12)
        s24 = int(round(trim_s * MEL_SR))
        e24 = int(round(trim_e * MEL_SR))
        wav24_trim = wav24[s24:e24]
        if len(wav24_trim) < MEL_HOP * 20:
            n_fail += 1
            continue

        x = torch.from_numpy(wav24_trim.astype(np.float32)).to(device).unsqueeze(0)
        mel = vocos.encode_mel(x)[0].transpose(0, 1).cpu().to(torch.float16)  # (T_mel, 100)
        T = int(mel.shape[0])
        mapped = map_tokens_to_mel_durations(row["text"], ink_tok, w_spans_sec, trim_s, T)
        if mapped is None:
            n_fail += 1
            continue
        tok_ids, durs = mapped
        results[row["id"]] = {
            "split": row["split"],
            "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
            "durations": torch.tensor(durs, dtype=torch.int16),
            "mel": mel,  # (T, 100) fp16
        }

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(my_rows):
            print(f"  [rank {rank}] {idx+1}/{len(my_rows)} ok={len(results)} fail={n_fail} ({time.time()-t0:.1f}s)", flush=True)

    dst = out_dir / f"mel_rank{rank}.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(results, str(tmp))
    os.replace(tmp, dst)
    print(f"[rank {rank}] Saved {len(results)} clips to {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def merge_shards(root: Path, world_size: int) -> None:
    out_dir = root / "data" / "phase3a_mel"
    merged: dict[str, dict] = {}
    for r in range(world_size):
        p = out_dir / f"mel_rank{r}.pt"
        merged.update(torch.load(str(p), map_location="cpu", weights_only=False))
        p.unlink(missing_ok=True)

    s1 = torch.zeros(100, dtype=torch.float64)
    s2 = torch.zeros(100, dtype=torch.float64)
    n_frames = 0
    for item in merged.values():
        if item["split"] == "train":
            m = item["mel"].to(torch.float64)
            s1 += m.sum(dim=0)
            s2 += (m * m).sum(dim=0)
            n_frames += m.shape[0]
    mu = (s1 / n_frames).to(torch.float32)
    std = (s2 / n_frames - (s1 / n_frames) ** 2).clamp_min(1e-6).sqrt().to(torch.float32)

    # Check lag-1 autocorrelation / dt_rms of normalized Mel!
    sample_m = next(iter(merged.values()))["mel"].float()
    mn = (sample_m - mu) / std
    dt_rms = (mn[1:] - mn[:-1]).pow(2).mean().sqrt().item()

    dst = out_dir / "mel_dataset.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"mu_mel": mu, "std_mel": std, "n_train_frames": n_frames, "data": merged}, str(tmp))
    os.replace(tmp, dst)
    print(
        f"Merged {len(merged)} clips ({n_frames} train 93.75Hz Mel frames) -> {dst} ({dst.stat().st_size/1e6:.1f} MB) | "
        f"mu_mean={mu.mean():.3f} std_mean={std.mean():.3f} sample_dt_rms={dt_rms:.3f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.merge:
        merge_shards(root, args.world_size)
    else:
        run_worker(root, args.rank, args.world_size)


if __name__ == "__main__":
    main()
