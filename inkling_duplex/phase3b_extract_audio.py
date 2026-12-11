"""Phase 3b Step 1: GPU-2 Streaming Audio Feature Extraction for Tone-Aware L5 Ears + 25k Uniform VA-400K Scaling.

Extracts 12.5 Hz Whisper-large-v3-turbo (1280-d) + WavLM-large mid-layers 11..18 (1024-d) + exact Viterbi CTC 6.25 Hz
slot-to-Inkling-token maps directly from parquet streams (deleting temp parquets immediately to keep disk lean!):
  - 18,000 uniformly strided VA-400K spoken questions across 60 shards spanning 0..852 (strictly excluding 60 QA eval!)
  - 5,000 Expresso studio expressive clips across all 12 shards (4,800 train + 200 stratified held-out tone eval across
    happy, sad, confused, laughing, whisper, emphasis, default) with `[tone: {style}]` onset-aligned L0+L5 targets!
  - Later combined with existing Phase 1 LibriSpeech (4k) + DSP acoustic augs (1k) = ~28,000 clips total!
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import time
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC, WhisperModel

from inkling_duplex.phase1_data_prep import decode_audio_field, norm_cmp
from inkling_duplex.phase1_extract_audio import CTC_ID, INK_MODEL, SR, WAVLM_ID, WHISPER_ID, word_spans_from_ctc
from inkling_duplex.qa_bank import SPOKEN_QA_ITEMS

VA_REPO = "worstchan/VoiceAssistant-400K-SLAM-Omni"
EXP_REPO = "ylacombe/expresso"
KEEP_STYLES = {"default", "happy", "sad", "confused", "laughing", "whisper", "emphasis"}


def downsample_4x(seq: torch.Tensor) -> torch.Tensor:
    """Downsample 50 Hz (T, D) -> 12.5 Hz (ceil(T/4), D) by 4-frame mean."""
    t, d = seq.shape
    if t == 0:
        return torch.zeros((1, d), dtype=seq.dtype, device=seq.device)
    rem = t % 4
    if rem != 0:
        pad = seq[-1:].expand(4 - rem, d)
        seq = torch.cat([seq, pad], dim=0)
    return seq.view(-1, 4, d).mean(dim=1)


def align_slots_625hz(
    raw_text: str,
    style: str,
    tok,
    word_spans_50: list[tuple[str, int, int]],
    n_slots: int,
) -> tuple[str, list[int], list[int]] | None:
    """Build exact 6.25 Hz (8 frames @ 50 Hz = 160 ms/slot) slot -> token_index map.

    For expressive Expresso clips (`style != 'default'`), prepends `[tone: {style}] ` to the Inkling target text
    and anchors those prefix tokens onto the earliest speech-onset slots so frozen Inkling L0+L5 receives BOTH
    continuous tone direction AND exact spoken words!
    """
    use_tone = style not in ("", "default", "neutral", "enunciated")
    prefix_str = f"[tone: {style}] " if use_tone else ""
    full_text = prefix_str + raw_text

    prefix_ids = tok.encode(prefix_str, add_special_tokens=False) if use_tone else []
    body_ids = tok.encode(raw_text, add_special_tokens=False)
    tok_ids = prefix_ids + body_ids
    if not body_ids:
        return None

    # Map body tokens to character offsets in raw_text
    pieces = [tok.decode([tid]) for tid in body_ids]
    tok_spans: list[tuple[int, int]] = []
    pos = 0
    for p in pieces:
        idx = raw_text.find(p, pos)
        if idx != -1 and idx <= pos + 3:
            tok_spans.append((idx, idx + len(p)))
            pos = idx + len(p)
        else:
            tok_spans.append((pos, pos + len(p)))
            pos += len(p)

    raw_words = list(re.finditer(r"\S+", raw_text))
    valid_raw = [m for m in raw_words if re.sub(r"[^A-Z']", "", m.group(0).upper())]
    if len(valid_raw) != len(word_spans_50):
        return None

    # Assign each body token a 6.25 Hz slot span [s_slot, e_slot)
    slot_map = [-1] * n_slots  # -1 = silence
    body_offset = len(prefix_ids)
    first_speech_slot = n_slots

    for m, (_w, f0, f1) in zip(valid_raw, word_spans_50):
        wc0, wc1 = m.start(), m.end()
        # Find body tokens overlapping this word
        w_toks = [i for i, (tc0, tc1) in enumerate(tok_spans) if tc1 > wc0 and tc0 < wc1]
        if not w_toks:
            continue
        s0 = max(0, min(n_slots - 1, f0 // 8))
        s1 = max(s0 + 1, min(n_slots, (f1 + 7) // 8))
        first_speech_slot = min(first_speech_slot, s0)
        n_s = s1 - s0
        for k in range(n_s):
            ti = w_toks[min(len(w_toks) - 1, int(k * len(w_toks) / max(1, n_s)))]
            slot_map[s0 + k] = body_offset + ti

    # Anchor `[tone: {style}] ` prefix tokens right before/at speech onset (0..len(prefix_ids) slots)
    if prefix_ids:
        # Place prefix tokens in the slots immediately preceding or at onset (guaranteed valid & causal)
        n_p = len(prefix_ids)
        # Compact into up to 2 onset slots if audio starts immediately, or spread across leading silence
        start_p = max(0, first_speech_slot - n_p)
        for pi in range(n_p):
            pos_s = min(n_slots - 1, start_p + pi)
            if slot_map[pos_s] == -1 or pi == 0:
                slot_map[pos_s] = pi

    return full_text, tok_ids, slot_map


@torch.inference_mode()
def extract_clip_feats(
    wav16: np.ndarray,
    raw_text: str,
    style: str,
    device: torch.device,
    w_fe,
    w_enc,
    wl_fe,
    wl_mod,
    ctc_proc,
    ctc_mod,
    ctc_vocab: dict,
    ink_tok,
) -> dict | None:
    dur = len(wav16) / float(SR)
    if not (0.8 <= dur <= 12.0):
        return None

    # 1. Wav2Vec2 CTC alignment (50 Hz)
    c_inp = ctc_proc(wav16, sampling_rate=SR, return_tensors="pt").input_values.to(device)
    logits = ctc_mod(c_inp).logits[0]
    log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    w_spans = word_spans_from_ctc(log_probs, raw_text, ctc_vocab)
    if not w_spans:
        return None

    # 2. Whisper-large-v3-turbo encoder (50 Hz -> 12.5 Hz)
    n50 = int(round(dur * 50.0))
    w_inp = w_fe(wav16, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=torch.bfloat16)
    wh_50 = w_enc(w_inp).last_hidden_state[0, : max(1, n50)]  # (T50, 1280)
    wh_125 = downsample_4x(wh_50).cpu().to(torch.float16)

    # 3. WavLM-large mid-layers 11..18 (50 Hz -> 12.5 Hz)
    wl_inp = wl_fe(wav16, sampling_rate=SR, return_tensors="pt").input_values.to(device=device, dtype=torch.bfloat16)
    wl_hs = wl_mod(wl_inp, output_hidden_states=True).hidden_states
    wl_50 = torch.stack(wl_hs[11:19], dim=0).mean(dim=0)[0]  # (T50', 1024)
    wl_125 = downsample_4x(wl_50).cpu().to(torch.float16)

    # Match exact 12.5 Hz length (even so stride-2 -> 6.25 Hz is exact!)
    t125 = min(wh_125.shape[0], wl_125.shape[0])
    if t125 < 4:
        return None
    if t125 % 2 == 1:
        t125 -= 1
    wh_125 = wh_125[:t125]
    wl_125 = wl_125[:t125]
    n_slots = t125 // 2  # exact 6.25 Hz slots!

    aligned = align_slots_625hz(raw_text, style, ink_tok, w_spans, n_slots)
    if aligned is None:
        return None
    full_text, tok_ids, slot_map = aligned

    return {
        "full_text": full_text,
        "raw_text": raw_text,
        "style": style,
        "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
        "slot_map": torch.tensor(slot_map, dtype=torch.int16),
        "whisper_125": wh_125,  # (T125, 1280) fp16
        "wavlm_125": wl_125,    # (T125, 1024) fp16
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "phase3b"
    shard_dir = out_dir / "audio_shards"
    tone_wav_dir = out_dir / "tone_eval_wavs"
    tmp_dl = out_dir / "_dl"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tone_wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    held_out_qs = {norm_cmp(q) for _, q, _ in SPOKEN_QA_ITEMS}
    print(f"Loading Whisper-turbo, WavLM-large, Wav2Vec2-CTC on GPU ({device})...", flush=True)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    w_fe = AutoFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=torch.bfloat16).encoder.to(device).eval()
    wl_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
    wl_mod = AutoModel.from_pretrained(WAVLM_ID, dtype=torch.bfloat16).to(device).eval()
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_mod = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()

    manifest: list[dict] = []
    cur_shard: dict[str, dict] = {}
    shard_idx = 0

    def flush_shard() -> None:
        nonlocal cur_shard, shard_idx
        if not cur_shard:
            return
        p = shard_dir / f"audio_shard_{shard_idx:02d}.pt"
        tmp = p.with_suffix(".pt.tmp")
        torch.save(cur_shard, str(tmp))
        os.replace(tmp, p)
        print(f"  Flushed {p.name}: {len(cur_shard)} clips ({p.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)
        cur_shard = {}
        shard_idx += 1

    # ------------------------------------------------------------------
    # 1. Expresso (all 12 shards -> ~5,000 clips: 4,800 train + 200 stratified tone_eval!)
    # ------------------------------------------------------------------
    print("\n=== 1. Extracting Expresso Tone-Aware Clips (target ~5,000 across 7 styles) ===", flush=True)
    api = HfApi()
    exp_parqs = sorted([f.rfilename for f in api.dataset_info(EXP_REPO).siblings if f.rfilename.startswith("read/train-") and f.rfilename.endswith(".parquet")])
    style_counts: dict[str, int] = {s: 0 for s in KEEP_STYLES}
    eval_style_counts: dict[str, int] = {s: 0 for s in KEEP_STYLES}
    PER_STYLE_TRAIN_CAP = 700
    PER_STYLE_EVAL_CAP = 30  # ~210 held-out tone eval clips across all 7 styles!

    for p_idx, rfile in enumerate(exp_parqs):
        lp = hf_hub_download(EXP_REPO, rfile, repo_type="dataset", local_dir=str(tmp_dl))
        pf = pq.ParquetFile(lp)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg).to_pylist():
                style = str(r.get("style", "")).lower().strip()
                if style not in KEEP_STYLES:
                    continue
                need_eval = eval_style_counts[style] < PER_STYLE_EVAL_CAP
                need_train = style_counts[style] < PER_STYLE_TRAIN_CAP
                if not need_eval and not need_train:
                    continue
                raw_t = re.sub(r"\[[^\]]*\]", " ", r.get("text") or "")
                raw_t = " ".join(raw_t.strip().split())
                if not raw_t or len(raw_t.split()) < 2 or not all(32 <= ord(c) < 127 for c in raw_t):
                    continue
                try:
                    wav16, _ = decode_audio_field(r["audio"])
                except Exception:
                    continue
                feats = extract_clip_feats(wav16, raw_t, style, device, w_fe, w_enc, wl_fe, wl_mod, ctc_proc, ctc_mod, ctc_vocab, ink_tok)
                if feats is None:
                    continue
                cid = f"exp_{r.get('id', f'{p_idx}_{len(manifest)}')}"
                is_eval = need_eval and ((style_counts[style] + eval_style_counts[style]) % 17 == 0)
                split = "tone_eval" if is_eval else "train"
                if is_eval:
                    eval_style_counts[style] += 1
                    sf.write(str(tone_wav_dir / f"{cid}.wav"), np.clip(wav16, -1.0, 1.0), SR, subtype="PCM_16")
                else:
                    style_counts[style] += 1
                cur_shard[cid] = feats
                manifest.append({"id": cid, "split": split, "source": "expresso", "style": style, "raw_text": raw_t, "full_text": feats["full_text"], "shard": shard_idx})
                if len(cur_shard) >= 2000:
                    flush_shard()
        Path(lp).unlink(missing_ok=True)
        print(f"  Expresso shard {p_idx+1}/{len(exp_parqs)} | train={sum(style_counts.values())} eval={sum(eval_style_counts.values())} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2. Uniformly Strided VA-400K (60 shards across 0..852 -> 18,000 diverse spoken questions!)
    # ------------------------------------------------------------------
    print("\n=== 2. Extracting 18,000 Uniformly Strided VA-400K Questions (60 shards across 0..852) ===", flush=True)
    va_shards = np.linspace(0, 852, 60).round().astype(int).tolist()
    seen_qs = set(held_out_qs)
    n_va = 0
    PER_SHARD_VA = 305

    for si_num, shard_i in enumerate(va_shards):
        if n_va >= 18000:
            break
        fname = f"data/train-{shard_i:05d}-of-00853.parquet"
        lp = hf_hub_download(VA_REPO, fname, repo_type="dataset", local_dir=str(tmp_dl))
        tbl = pq.read_table(lp, columns=["question", "question_audio"])
        qs = tbl["question"].to_pylist()
        audios = tbl["question_audio"].to_pylist()
        idx_order = list(range(len(qs)))
        random.Random(1000 + shard_i).shuffle(idx_order)

        taken = 0
        for j in idx_order:
            if taken >= PER_SHARD_VA or n_va >= 18000:
                break
            qraw, qa = qs[j], audios[j]
            qtext = " ".join((qraw or "").strip().split())
            if not qtext or len(qtext.split()) < 3 or len(qtext.split()) > 35:
                continue
            qnorm = norm_cmp(qtext)
            if not qnorm or qnorm in seen_qs:
                continue
            if not all(32 <= ord(c) < 127 for c in qtext):
                continue
            if not qa or (qa.get("array") is None and qa.get("bytes") is None):
                continue
            try:
                wav16, _ = decode_audio_field(qa)
            except Exception:
                continue
            feats = extract_clip_feats(wav16, qtext, "default", device, w_fe, w_enc, wl_fe, wl_mod, ctc_proc, ctc_mod, ctc_vocab, ink_tok)
            if feats is None:
                continue
            seen_qs.add(qnorm)
            cid = f"va3b_{shard_i:03d}_{j:04d}"
            cur_shard[cid] = feats
            manifest.append({"id": cid, "split": "train", "source": "va400k", "style": "default", "raw_text": qtext, "full_text": feats["full_text"], "shard": shard_idx})
            taken += 1
            n_va += 1
            if len(cur_shard) >= 2000:
                flush_shard()

        Path(lp).unlink(missing_ok=True)
        if (si_num + 1) % 10 == 0 or (si_num + 1) == len(va_shards):
            print(f"  VA-400K shard {si_num+1}/{len(va_shards)} (id={shard_i}) | total_va={n_va} ({time.time()-t0:.1f}s)", flush=True)

    flush_shard()
    (out_dir / "manifest_3b.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"\nPhase 3b audio extraction COMPLETE: {len(manifest)} new clips "
        f"(Expresso train={sum(style_counts.values())}, tone_eval={sum(eval_style_counts.values())}, VA-400K={n_va}) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
