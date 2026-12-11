"""3-GPU parallel Phase 1 audio feature extraction:
  - Whisper-large-v3-turbo encoder (25 Hz, 1280-d)
  - WavLM-large mid layers 11..18 (25 Hz, 1024-d)
  - Wav2Vec2-base-960h CTC forced word alignment -> exact 6.25 Hz (160 ms/slot) Inkling token map.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m inkling_duplex.phase1_extract_audio --rank 0 --world-size 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC, WhisperModel

SR = 16000
WHISPER_ID = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
WAVLM_ID = os.environ.get("WAVLM_MODEL", "microsoft/wavlm-large")
CTC_ID = os.environ.get("CTC_MODEL", "facebook/wav2vec2-base-960h")
INK_MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")


def downsample_2x(seq: torch.Tensor) -> torch.Tensor:
    """Downsample 50 Hz (T, D) -> 25 Hz (ceil(T/2), D) by pairwise mean."""
    t, d = seq.shape
    if t == 0:
        return torch.zeros((1, d), dtype=seq.dtype, device=seq.device)
    if t % 2 == 1:
        seq = torch.cat([seq, seq[-1:]], dim=0)
    return seq.view(-1, 2, d).mean(dim=1)


def ctc_viterbi_align(log_probs: np.ndarray, target_ids: list[int], blank_id: int = 0) -> list[tuple[int, int]] | None:
    """Exact Viterbi CTC forced alignment.

    Args:
        log_probs: (T, V) float32 log-probabilities.
        target_ids: list of M non-blank vocab ids.
    Returns:
        List of (start_frame, end_frame_exclusive) for each of the M targets, or None if infeasible.
    """
    T = log_probs.shape[0]
    M = len(target_ids)
    if M == 0 or T < M:
        return None
    L = 2 * M + 1
    S = np.full(L, blank_id, dtype=np.int32)
    S[1::2] = target_ids

    NEG_INF = -1e30
    dp = np.full((T, L), NEG_INF, dtype=np.float32)
    bp = np.zeros((T, L), dtype=np.int16)

    dp[0, 0] = log_probs[0, S[0]]
    if L > 1:
        dp[0, 1] = log_probs[0, S[1]]

    # Precompute skip-allowed mask: S[s] != blank and S[s] != S[s-2]
    can_skip = np.zeros(L, dtype=bool)
    for s in range(2, L):
        if S[s] != blank_id and S[s] != S[s - 2]:
            can_skip[s] = True

    idx_s = np.arange(L)
    for t in range(1, T):
        prev = dp[t - 1]
        # Option 0: stay at s
        best_val = prev.copy()
        best_src = idx_s.copy()

        # Option 1: step from s - 1
        step1 = np.empty(L, dtype=np.float32)
        step1[0] = NEG_INF
        step1[1:] = prev[:-1]
        m1 = step1 > best_val
        best_val[m1] = step1[m1]
        best_src[m1] = idx_s[m1] - 1

        # Option 2: skip from s - 2 (only where can_skip)
        step2 = np.full(L, NEG_INF, dtype=np.float32)
        step2[2:] = prev[:-2]
        m2 = can_skip & (step2 > best_val)
        best_val[m2] = step2[m2]
        best_src[m2] = idx_s[m2] - 2

        dp[t] = best_val + log_probs[t, S]
        bp[t] = best_src

    # Backtrack from best of last blank or last char
    end_s = L - 1 if dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
    if dp[T - 1, end_s] <= NEG_INF / 2:
        return None

    path = np.empty(T, dtype=np.int32)
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    # Extract [start, end) for each odd state s = 2*i + 1
    spans: list[tuple[int, int]] = []
    for i in range(M):
        state = 2 * i + 1
        frames = np.nonzero(path == state)[0]
        if len(frames) == 0:
            return None
        spans.append((int(frames[0]), int(frames[-1]) + 1))
    return spans


def word_spans_from_ctc(log_probs: np.ndarray, text: str, vocab: dict[str, int]) -> list[tuple[str, int, int]] | None:
    """Align words of `text` to 50 Hz CTC frames -> [(word_str, start_50hz, end_50hz), ...]."""
    raw_words = text.strip().split()
    if not raw_words:
        return None
    sep_id = vocab.get("|", 4)
    blank_id = vocab.get("<pad>", 0)

    clean_words: list[tuple[str, list[int]]] = []
    for w in raw_words:
        letters = re.sub(r"[^A-Z']", "", w.upper())
        ids = [vocab[c] for c in letters if c in vocab]
        if ids:
            clean_words.append((w, ids))
    if not clean_words:
        return None

    target_ids: list[int] = []
    word_char_ranges: list[tuple[str, int, int]] = []
    for wi, (w, ids) in enumerate(clean_words):
        start_c = len(target_ids)
        target_ids.extend(ids)
        end_c = len(target_ids)
        word_char_ranges.append((w, start_c, end_c))
        if wi + 1 < len(clean_words):
            target_ids.append(sep_id)

    char_spans = ctc_viterbi_align(log_probs, target_ids, blank_id=blank_id)
    if char_spans is None:
        return None

    word_spans: list[tuple[str, int, int]] = []
    for w, sc, ec in word_char_ranges:
        f_start = char_spans[sc][0]
        f_end = char_spans[ec - 1][1]
        word_spans.append((w, f_start, max(f_start + 1, f_end)))
    return word_spans


def build_slot_to_tok_map(
    text: str,
    align_text: str,
    acoustic_prefix: str,
    word_spans_50hz: list[tuple[str, int, int]] | None,
    n_slots_625: int,
    tok,
) -> tuple[np.ndarray, list[int]]:
    """Build int16 array of length n_slots_625 mapping each 6.25 Hz (160 ms) slot -> index into body_ids (-1 = silence)."""
    body_ids = tok.encode(text, add_special_tokens=False)
    n_toks = len(body_ids)
    slot_map = np.full(n_slots_625, -1, dtype=np.int16)
    if n_toks == 0 or n_slots_625 == 0:
        return slot_map, body_ids

    # Split prefix tokens (if acoustic_prefix) vs spoken tokens
    prefix_len = 0
    if acoustic_prefix:
        prefix_ids = tok.encode(acoustic_prefix, add_special_tokens=False)
        prefix_len = min(len(prefix_ids), n_toks)
        # Put acoustic prefix tokens cleanly into the leading slots [0 .. min(prefix_len, 4))
        n_pre_slots = min(prefix_len, max(1, min(4, n_slots_625 // 3)))
        for s in range(n_pre_slots):
            ti = min(prefix_len - 1, int(s * prefix_len / n_pre_slots))
            slot_map[s] = ti

    speech_tok_start = prefix_len
    speech_tok_count = n_toks - speech_tok_start
    if speech_tok_count <= 0:
        return slot_map, body_ids

    if not word_spans_50hz:
        # Uniform fallback across available slots
        s0 = 4 if prefix_len > 0 and n_slots_625 > 6 else 0
        avail = max(1, n_slots_625 - s0)
        for s in range(s0, n_slots_625):
            rel = (s - s0) / avail
            slot_map[s] = speech_tok_start + min(speech_tok_count - 1, int(rel * speech_tok_count))
        return slot_map, body_ids

    # Map each aligned word to its proportional slice of Inkling tokens
    # Tokenize each word with leading space (matching BPE) to get relative token weights
    word_tok_lens = []
    for wi, (w, _, _) in enumerate(word_spans_50hz):
        piece = w if (wi == 0 and prefix_len == 0) else (" " + w)
        word_tok_lens.append(max(1, len(tok.encode(piece, add_special_tokens=False))))
    total_wlen = sum(word_tok_lens)

    # Distribute speech_tok_count across words preserving order
    cum = 0
    word_tok_bounds: list[tuple[int, int]] = []
    for wi, wl in enumerate(word_tok_lens):
        a = speech_tok_start + int(round(cum * speech_tok_count / total_wlen))
        cum += wl
        b = speech_tok_start + int(round(cum * speech_tok_count / total_wlen))
        b = max(a + 1, min(n_toks, b))
        a = min(a, n_toks - 1)
        word_tok_bounds.append((a, b))
    # Ensure last word reaches n_toks
    if word_tok_bounds:
        last_a, _ = word_tok_bounds[-1]
        word_tok_bounds[-1] = (last_a, n_toks)

    min_speech_slot = 4 if (prefix_len > 0 and n_slots_625 > 8) else 0
    for (_, f_start, f_end), (ta, tb) in zip(word_spans_50hz, word_tok_bounds):
        s_start = max(min_speech_slot, f_start // 8)
        s_end = min(n_slots_625, max(s_start + 1, int(math.ceil(f_end / 8.0))))
        if s_start >= n_slots_625:
            continue
        span_slots = max(1, s_end - s_start)
        tok_span = max(1, tb - ta)
        for s in range(s_start, s_end):
            rel = (s - s_start) / span_slots
            slot_map[s] = ta + min(tok_span - 1, int(rel * tok_span))

    return slot_map, body_ids


@torch.inference_mode()
def encode_eval_sets(data_root: Path, device: torch.device, dtype: torch.dtype, w_fe, w_enc, v_fe, v_model) -> None:
    """Encode all Phase 0 held-out eval WAVs at 25 Hz (Whisper + WavLM-mid) for Phase 1 live evaluation."""
    items: list[tuple[str, Path]] = []
    mac_dir = data_root / "phase0_mac"
    sub_dir = data_root / "phase0_sub"
    for r in json.loads((mac_dir / "qa_manifest.json").read_text()):
        items.append((r["id"], mac_dir / r["wav"]))
    for r in json.loads((mac_dir / "order_manifest.json").read_text()):
        items.append((f"{r['id']}_a", mac_dir / r["wav_a"]))
        items.append((f"{r['id']}_b", mac_dir / r["wav_b"]))
    for r in json.loads((sub_dir / "acoustic_eval.json").read_text()):
        items.append((r["id"], sub_dir / r["wav"]))

    out = {}
    for key, wp in items:
        wav, sr = sf.read(str(wp), dtype="float32")
        assert sr == SR
        dur = len(wav) / SR
        # Whisper 50Hz -> slice valid -> 25Hz
        w_in = w_fe(wav, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype=dtype)
        w_out = w_enc(w_in).last_hidden_state[0]
        n_valid = max(2, min(w_out.shape[0], int(round(dur * 50.0))))
        w_25 = downsample_2x(w_out[:n_valid].float()).cpu().to(torch.float16)

        # WavLM mid layers 11..18 -> 25Hz
        v_in = v_fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(device, dtype=dtype)
        v_hs = v_model(v_in, output_hidden_states=True).hidden_states
        v_mid = torch.stack(v_hs[11:19], dim=0).mean(dim=0)[0].float()
        v_25 = downsample_2x(v_mid).cpu().to(torch.float16)

        t25 = min(w_25.shape[0], v_25.shape[0])
        out[key] = {"w25": w_25[:t25], "v25": v_25[:t25], "dur": round(dur, 3)}

    dst = data_root / "phase1" / "eval_audio_25hz.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(out, str(tmp))
    os.replace(tmp, dst)
    print(f"[rank 0] Saved {len(out)} held-out eval 25Hz clips to {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--shard-size", type=int, default=250)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[rank {args.rank}/{args.world_size}] Device: {device} ({gpu_name})", flush=True)

    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    p1_root = data_root / "phase1"
    shard_dir = p1_root / "audio_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p1_root / "manifest.json").read_text())
    my_rows = manifest[args.rank :: args.world_size]
    print(f"[rank {args.rank}] Assigned {len(my_rows)}/{len(manifest)} clips.", flush=True)

    tok = AutoTokenizer.from_pretrained(INK_MODEL)

    print(f"[rank {args.rank}] Loading Whisper + WavLM + Wav2Vec2-CTC...", flush=True)
    w_fe = AutoFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=dtype).encoder.to(device).eval()

    v_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
    v_model = AutoModel.from_pretrained(WAVLM_ID, dtype=dtype).to(device).eval()

    c_proc = AutoProcessor.from_pretrained(CTC_ID)
    c_model = Wav2Vec2ForCTC.from_pretrained(CTC_ID, dtype=dtype).to(device).eval()
    c_vocab = c_proc.tokenizer.get_vocab()

    if args.rank == 0:
        encode_eval_sets(data_root, device, dtype, w_fe, w_enc, v_fe, v_model)

    t0 = time.time()
    buf = []
    shard_idx = 0
    n_ctc_ok = 0
    n_ctc_fb = 0

    def flush() -> None:
        nonlocal buf, shard_idx
        if not buf:
            return
        dst = shard_dir / f"r{args.rank}_s{shard_idx:03d}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(buf, str(tmp))
        os.replace(tmp, dst)
        buf = []
        shard_idx += 1

    # Process in mini-batches of 8 for fast Whisper encoding, individual WavLM+CTC (variable length)
    bs = 8
    for i in range(0, len(my_rows), bs):
        batch = my_rows[i : i + bs]
        wavs, durs = [], []
        for row in batch:
            w, sr = sf.read(str(p1_root / row["wav"]), dtype="float32")
            assert sr == SR
            wavs.append(w)
            durs.append(len(w) / SR)

        w_in = w_fe(wavs, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype=dtype)
        w_outs = w_enc(w_in).last_hidden_state  # (B, 1500, 1280)

        for j, row in enumerate(batch):
            wav = wavs[j]
            dur = durs[j]
            n_valid = max(2, min(w_outs.shape[1], int(round(dur * 50.0))))
            w_25 = downsample_2x(w_outs[j, :n_valid].float()).cpu().to(torch.float16)

            v_in = v_fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(device, dtype=dtype)
            v_hs = v_model(v_in, output_hidden_states=True).hidden_states
            v_mid = torch.stack(v_hs[11:19], dim=0).mean(dim=0)[0].float()
            v_25 = downsample_2x(v_mid).cpu().to(torch.float16)

            # CTC forced alignment
            c_in = c_proc(wav, sampling_rate=SR, return_tensors="pt").input_values.to(device, dtype=dtype)
            logits = c_model(c_in).logits[0].float()
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
            wspans = word_spans_from_ctc(log_probs, row["align_text"], c_vocab)
            if wspans is not None:
                n_ctc_ok += 1
            else:
                n_ctc_fb += 1

            t25 = min(w_25.shape[0], v_25.shape[0])
            n_slots = int(math.ceil(t25 / 4.0))
            slot_map, body_ids = build_slot_to_tok_map(
                row["text"], row["align_text"], row["acoustic_prefix"], wspans, n_slots, tok
            )
            buf.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "source": row["source"],
                    "w25": w_25[:t25],
                    "v25": v_25[:t25],
                    "slot_to_tok": torch.from_numpy(slot_map),
                    "token_ids": torch.tensor(body_ids, dtype=torch.int32),
                }
            )
            if len(buf) >= args.shard_size:
                flush()

        done = min(i + bs, len(my_rows))
        if done % 400 < bs or done == len(my_rows):
            rate = done / max(1e-3, time.time() - t0)
            print(
                f"[rank {args.rank}] {done}/{len(my_rows)} ({rate:.1f} clips/s, ctc_ok={n_ctc_ok}, fb={n_ctc_fb})",
                flush=True,
            )

    flush()
    print(f"[rank {args.rank}] DONE in {time.time() - t0:.1f}s (ctc_ok={n_ctc_ok}, fb={n_ctc_fb})", flush=True)


if __name__ == "__main__":
    main()
