"""Track 2c: Extract Microsoft VibeVoice 7.5 Hz 64-d continuous σ-VAE latents + exact CTC durations for all 12,828 LJSpeech clips.

Uses exact `manifest_v2.json` (12,628 train + exact same 200 val clips + 30 HELD_OUT_REPLIES) so Track 2b (Mimi 12.5 Hz 512-d)
and Track 2c (VibeVoice 7.5 Hz 64-d σ-VAE) are 100% apples-to-apples on the exact same frozen Inkling L0+L18+L23 coda states!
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
from transformers import AutoProcessor, AutoTokenizer, VibeVoiceAcousticTokenizerModel, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc
from inkling_duplex.phase2b_prep_ljspeech import CTC_ID, CTC_SR, INK_MODEL

VV_ID = "microsoft/VibeVoice-AcousticTokenizer"
VV_SR = 24000
VV_HOP = 3200  # 24000 / 7.5 Hz = 3200 samples per frame (133.3 ms)
VV_HZ = 7.5


def map_tokens_to_vv_durations(
    text: str,
    tok,
    word_spans_sec: list[tuple[str, float, float]],
    trim_start: float,
    n_vv_frames: int,
) -> tuple[list[int], list[int]] | None:
    """Map Inkling BPE tokens -> exact integer 7.5 Hz frame durations summing to `n_vv_frames`."""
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

    t_total = n_vv_frames / VV_HZ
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
            f_end = n_vv_frames
        else:
            t_end = float(np.interp(float(c1), ac, at))
            f_end = int(round(t_end * VV_HZ))
            f_end = max(prev_f, min(n_vv_frames, f_end))
        cum_frames.append(f_end)
        prev_f = f_end

    durs = [cum_frames[0]] + [cum_frames[i] - cum_frames[i - 1] for i in range(1, len(cum_frames))]
    assert sum(durs) == n_vv_frames and all(d >= 0 for d in durs)
    return tok_ids, durs


@torch.inference_mode()
def extract_vv_latents(vv: VibeVoiceAcousticTokenizerModel, wav24: np.ndarray, device: torch.device) -> torch.Tensor:
    """Encode 24 kHz audio -> deterministic continuous 7.5 Hz 64-d σ-VAE mean latents `(T, 64)` fp16."""
    n_frames = max(1, int(round(len(wav24) / VV_HOP)))
    target_len = n_frames * VV_HOP
    if len(wav24) < target_len:
        wav24 = np.pad(wav24, (0, target_len - len(wav24)))
    else:
        wav24 = wav24[:target_len]
    x = torch.from_numpy(wav24.astype(np.float32)).to(device=device, dtype=torch.bfloat16).view(1, 1, -1)
    z = vv.encode(x, sample=False).latents[0]  # (T_7.5, 64)
    return z.detach().cpu().to(torch.float16)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    out_dir = root / "data" / "phase2c"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [r for r in json.loads((p2b / "manifest_v2.json").read_text()) if r["split"] in ("train", "val")]
    my_rows = rows[args.rank :: args.world_size]
    print(f"[Track 2c] Extracting VibeVoice 7.5 Hz 64-d σ-VAE + CTC durations for {len(my_rows)} clips...", flush=True)

    device = torch.device("cuda")
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()
    vv = VibeVoiceAcousticTokenizerModel.from_pretrained(VV_ID).to(device).eval()

    results: dict[str, dict] = {}
    n_fail = 0
    for idx, row in enumerate(my_rows):
        wav_raw, sr = sf.read(row["wav"], dtype="float32")
        if wav_raw.ndim > 1:
            wav_raw = wav_raw.mean(axis=1)
        wav16 = librosa.resample(wav_raw, orig_sr=sr, target_sr=CTC_SR) if sr != CTC_SR else wav_raw
        wav24 = librosa.resample(wav_raw, orig_sr=sr, target_sr=VV_SR) if sr != VV_SR else wav_raw

        inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
        logits = ctc_model(inp).logits[0]
        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
        w_spans_50 = word_spans_from_ctc(log_probs, row["text"], ctc_vocab)
        if not w_spans_50:
            n_fail += 1
            continue

        sec_per_ctc = (len(wav16) / float(CTC_SR)) / float(log_probs.shape[0])
        w_spans_sec = [(w, s * sec_per_ctc, e * sec_per_ctc) for (w, s, e) in w_spans_50]

        dur_sec = len(wav24) / float(VV_SR)
        trim_s = max(0.0, w_spans_sec[0][1] - 0.10)
        trim_e = min(dur_sec, w_spans_sec[-1][2] + 0.14)
        s24 = int(round(trim_s * VV_SR))
        e24 = int(round(trim_e * VV_SR))
        wav24_trim = wav24[s24:e24]
        if len(wav24_trim) < VV_HOP * 4:
            n_fail += 1
            continue

        z_vv = extract_vv_latents(vv, wav24_trim, device)  # (T, 64) fp16
        T = int(z_vv.shape[0])
        mapped = map_tokens_to_vv_durations(row["text"], ink_tok, w_spans_sec, trim_s, T)
        if mapped is None:
            n_fail += 1
            continue
        tok_ids, durs = mapped
        results[row["id"]] = {
            "split": row["split"],
            "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
            "durations": torch.tensor(durs, dtype=torch.int16),
            "z_vv": z_vv,
        }

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(my_rows):
            print(f"  [VV] {idx + 1}/{len(my_rows)} ok={len(results)} fail={n_fail} ({time.time()-t0:.1f}s)", flush=True)

    # Compute train-split channel-wise mean & std over 64-d VibeVoice latents
    s1 = torch.zeros(64, dtype=torch.float64)
    s2 = torch.zeros(64, dtype=torch.float64)
    n_frames = 0
    for item in results.values():
        if item["split"] == "train":
            z = item["z_vv"].to(torch.float64)
            s1 += z.sum(dim=0)
            s2 += (z * z).sum(dim=0)
            n_frames += z.shape[0]
    mu = (s1 / n_frames).to(torch.float32)
    std = (s2 / n_frames - (s1 / n_frames) ** 2).clamp_min(1e-6).sqrt().to(torch.float32)

    dst = out_dir / "vibevoice_dataset.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"mu_vv": mu, "std_vv": std, "n_train_frames": n_frames, "data": results}, str(tmp))
    os.replace(tmp, dst)
    print(
        f"Saved {len(results)} clips ({n_frames} train 7.5 Hz frames) -> {dst} ({dst.stat().st_size/1e6:.1f} MB) | "
        f"std_mean={std.mean():.4f} std_min={std.min():.4f} std_max={std.max():.4f} in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
