"""Phase 3c Step 1: 3-GPU Parallel Wide-Vocab + Trailing-Tone Audio Feature Extraction.

Builds ~37,000 NEW 12.5 Hz (Whisper-large-v3-turbo 1280-d + WavLM-large L11..18 1024-d + CTC 6.25 Hz slot_map) clips:
  1. parler-tts/libritts_r_filtered (all 18 train.clean.100 parquets -> 18,000 crisp wide-vocab studio clips)
  2. TTS-AGI/emilia-yodas (6 EN tar shards EN-B000000..005, DNSMOS >= 3.25 -> 18,000 spontaneous podcast/tech clips)
  3. 1,000 fresh DSP acoustic augmentations (reverb/dry, pitch low/high, 1/3 bursts) with TRAILING acoustic tags!

Also runs a fast remapper on rank 0 that converts the 4,900 existing Phase 3b Expresso train clips from leading
`[tone: {style}] ` slots to TRAILING ` [tone: {style}]` slots (after utterance prosody, inside causal lookback!)
without duplicating Whisper/WavLM audio tensors on disk.

Deletes every downloaded temp parquet/tar immediately so disk usage stays lean (<15 GB total for Phase 3c).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import shutil
import tarfile
import time
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC, WhisperModel

from inkling_duplex.data_prep_substrate import add_reverb, make_bursts, normalize_peak, shift_pitch
from inkling_duplex.phase1_data_prep import decode_audio_field, norm_cmp
from inkling_duplex.phase1_extract_audio import CTC_ID, INK_MODEL, SR, WAVLM_ID, WHISPER_ID, word_spans_from_ctc
from inkling_duplex.phase3b_extract_audio import downsample_4x
from inkling_duplex.phase4_prep_data import clean_text
from inkling_duplex.qa_bank import SPOKEN_QA_ITEMS

EMILIA_REPO = "TTS-AGI/emilia-yodas"
LIBRITTS_REPO = "parler-tts/libritts_r_filtered"


def decode_audio_16k(raw_or_dict) -> np.ndarray | None:
    try:
        if isinstance(raw_or_dict, (bytes, bytearray)):
            try:
                wav, sr = sf.read(io.BytesIO(raw_or_dict), dtype="float32")
            except Exception:
                wav, sr = librosa.load(io.BytesIO(raw_or_dict), sr=None, mono=True)
                wav = wav.astype(np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SR:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
            return normalize_peak(wav)
        elif isinstance(raw_or_dict, dict):
            wav, _ = decode_audio_field(raw_or_dict)
            return wav
    except Exception:
        return None
    return None


def align_slots_625hz_trailing(
    raw_text: str,
    trailing_tag: str,
    tok,
    word_spans_50: list[tuple[str, int, int]],
    n_slots: int,
) -> tuple[str, list[int], list[int], int] | None:
    """Build exact 6.25 Hz (160 ms/slot) slot -> token_index map with optional TRAILING tag.

    If `trailing_tag` is non-empty (e.g. ` [tone: whisper]` or ` [echoing indoor room reverb]`),
    appends the tag tokens at the END of `token_ids` and anchors them onto the final slots of the
    clip (after utterance prosody has unfolded inside the causal lookback window).
    Returns `(full_text, tok_ids, slot_map, n_suffix_tokens)`.
    """
    full_text = raw_text + trailing_tag if trailing_tag else raw_text
    body_ids = tok.encode(raw_text, add_special_tokens=False)
    suffix_ids = tok.encode(trailing_tag, add_special_tokens=False) if trailing_tag else []
    tok_ids = body_ids + suffix_ids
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

    slot_map = [-1] * n_slots
    last_speech_slot = 0

    for m, (_w, f0, f1) in zip(valid_raw, word_spans_50):
        wc0, wc1 = m.start(), m.end()
        w_toks = [i for i, (tc0, tc1) in enumerate(tok_spans) if tc1 > wc0 and tc0 < wc1]
        if not w_toks:
            continue
        s0 = max(0, min(n_slots - 1, f0 // 8))
        s1 = max(s0 + 1, min(n_slots, (f1 + 7) // 8))
        last_speech_slot = max(last_speech_slot, s1 - 1)
        n_s = s1 - s0
        for k in range(n_s):
            ti = w_toks[min(len(w_toks) - 1, int(k * len(w_toks) / max(1, n_s)))]
            slot_map[s0 + k] = ti

    # Anchor trailing tag tokens onto the trailing slots after speech (or last slots of clip)
    if suffix_ids:
        n_suf = len(suffix_ids)
        body_len = len(body_ids)
        # Prefer placing right after last_speech_slot if room, else pack into final min(n_suf, max(2, n_slots//4)) slots
        if last_speech_slot + 1 + n_suf <= n_slots:
            start_s = last_speech_slot + 1
            for si in range(n_suf):
                slot_map[start_s + si] = body_len + si
        else:
            # Always place at least the last 2 slots (or n_suf slots if clip is long enough) at the tail
            tail_n = min(n_suf, max(2, n_slots // 4))
            start_s = max(0, n_slots - tail_n)
            for k in range(tail_n):
                si = min(n_suf - 1, int(k * n_suf / max(1, tail_n)))
                slot_map[start_s + k] = body_len + si

    return full_text, tok_ids, slot_map, len(suffix_ids)


@torch.inference_mode()
def extract_clip_feats(
    wav16: np.ndarray,
    raw_text: str,
    trailing_tag: str,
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
    wh_50 = w_enc(w_inp).last_hidden_state[0, : max(1, n50)]
    wh_125 = downsample_4x(wh_50).cpu().to(torch.float16)

    # 3. WavLM-large mid-layers 11..18 (50 Hz -> 12.5 Hz)
    wl_inp = wl_fe(wav16, sampling_rate=SR, return_tensors="pt").input_values.to(device=device, dtype=torch.bfloat16)
    wl_hs = wl_mod(wl_inp, output_hidden_states=True).hidden_states
    wl_50 = torch.stack(wl_hs[11:19], dim=0).mean(dim=0)[0]
    wl_125 = downsample_4x(wl_50).cpu().to(torch.float16)

    t125 = min(wh_125.shape[0], wl_125.shape[0])
    if t125 < 4:
        return None
    if t125 % 2 == 1:
        t125 -= 1
    wh_125 = wh_125[:t125]
    wl_125 = wl_125[:t125]
    n_slots = t125 // 2

    aligned = align_slots_625hz_trailing(raw_text, trailing_tag, ink_tok, w_spans, n_slots)
    if aligned is None:
        return None
    full_text, tok_ids, slot_map, n_suffix = aligned

    return {
        "full_text": full_text,
        "raw_text": raw_text,
        "style": style,
        "n_suffix": n_suffix,
        "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
        "slot_map": torch.tensor(slot_map, dtype=torch.int16),
        "whisper_125": wh_125,
        "wavlm_125": wl_125,
    }


def remap_expresso_trailing(root: Path, ink_tok) -> None:
    """Remap existing Phase 3b Expresso train clips from leading `[tone: {style}] ` to TRAILING ` [tone: {style}]`.

    Saves lightweight metadata (token_ids, slot_map, full_text, n_suffix) to `data/phase3c/expresso_trailing_meta.pt`
    so we reuse `data/phase3b/audio_shards/` directly without duplicating Whisper/WavLM tensors on disk!
    """
    t0 = time.time()
    p3b_root = root / "data" / "phase3b"
    p3c_root = root / "data" / "phase3c"
    p3c_root.mkdir(parents=True, exist_ok=True)

    manifest_3b = json.loads((p3b_root / "manifest_3b.json").read_text())
    tone_eval_ids = {r["id"] for r in manifest_3b if r["split"] == "tone_eval"}

    remapped: dict[str, dict] = {}
    n_style = Counter()

    for sp in sorted(glob.glob(str(p3b_root / "audio_shards" / "audio_shard_*.pt"))):
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, d in sh.items():
            if not cid.startswith("exp_") or cid in tone_eval_ids:
                continue
            style = str(d.get("style", "default")).lower().strip()
            raw_text = str(d["raw_text"])
            old_map = d["slot_map"].tolist()
            n_slots = len(old_map)

            use_tone = style not in ("", "default", "neutral", "enunciated")
            old_prefix_str = f"[tone: {style}] " if use_tone else ""
            old_prefix_len = len(ink_tok.encode(old_prefix_str, add_special_tokens=False)) if use_tone else 0

            body_ids = ink_tok.encode(raw_text, add_special_tokens=False)
            trailing_tag = f" [tone: {style}]" if use_tone else ""
            suffix_ids = ink_tok.encode(trailing_tag, add_special_tokens=False) if use_tone else []
            new_tok_ids = body_ids + suffix_ids

            # Shift body token indices back by old_prefix_len and drop old leading prefix slots
            new_map = [-1] * n_slots
            last_speech_slot = 0
            for s, ti in enumerate(old_map):
                if ti >= old_prefix_len:
                    b_ti = ti - old_prefix_len
                    if b_ti < len(body_ids):
                        new_map[s] = b_ti
                        last_speech_slot = max(last_speech_slot, s)

            # Anchor trailing tone tag onto slots after speech offset (or final 2+ slots of clip)
            if suffix_ids:
                n_suf = len(suffix_ids)
                body_len = len(body_ids)
                if last_speech_slot + 1 + n_suf <= n_slots:
                    start_s = last_speech_slot + 1
                    for si in range(n_suf):
                        new_map[start_s + si] = body_len + si
                else:
                    tail_n = min(n_suf, max(2, n_slots // 4))
                    start_s = max(0, n_slots - tail_n)
                    for k in range(tail_n):
                        si = min(n_suf - 1, int(k * n_suf / max(1, tail_n)))
                        new_map[start_s + k] = body_len + si

            remapped[cid] = {
                "full_text": raw_text + trailing_tag,
                "raw_text": raw_text,
                "style": style,
                "n_suffix": len(suffix_ids),
                "token_ids": torch.tensor(new_tok_ids, dtype=torch.int32),
                "slot_map": torch.tensor(new_map, dtype=torch.int16),
            }
            n_style[style] += 1
        del sh

    dst = p3c_root / "expresso_trailing_meta.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(remapped, str(tmp))
    os.replace(tmp, dst)
    print(
        f"[rank 0] Remapped {len(remapped)} Expresso clips to TRAILING tone tags in {time.time()-t0:.1f}s "
        f"({dict(n_style)}) -> {dst.name}",
        flush=True,
    )


def build_task_list() -> list[tuple[str, str, str]]:
    api = HfApi()
    tasks: list[tuple[str, str, str]] = []
    # 1. LibriTTS-R clean-100: all 18 parquets (6 per GPU, cap 1,000 clips/parquet -> 18,000)
    lib_files = sorted(
        x.rfilename
        for x in api.dataset_info(LIBRITTS_REPO).siblings
        if x.rfilename.endswith(".parquet") and "train.clean.100" in x.rfilename
    )
    for f in lib_files:
        tasks.append(("libritts_r", LIBRITTS_REPO, f))
    # 2. Emilia-YODAS EN: 6 tar shards (2 per GPU, cap 3,000 clips/tar -> 18,000)
    for idx in range(6):
        tasks.append(("emilia_en", EMILIA_REPO, f"EN/EN-B{idx:06d}.tar"))
    return tasks


def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase3c"
    shard_dir = out_dir / "audio_shards"
    tmp_dl = out_dir / f"_dl_r{rank}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    held_out_qs = {norm_cmp(q) for _, q, _ in SPOKEN_QA_ITEMS}
    ac_eval_path = root / "data" / "phase0_sub" / "acoustic_eval.json"
    held_out_spks = set()
    if ac_eval_path.exists():
        held_out_spks = {int(r["speaker_id"]) for r in json.loads(ac_eval_path.read_text())}

    device = torch.device("cuda")
    print(f"[rank {rank}/{world_size}] Loading Whisper-turbo, WavLM-large, Wav2Vec2-CTC on {device}...", flush=True)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    if rank == 0:
        remap_expresso_trailing(root, ink_tok)

    w_fe = AutoFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=torch.bfloat16).encoder.to(device).eval()
    wl_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
    wl_mod = AutoModel.from_pretrained(WAVLM_ID, dtype=torch.bfloat16).to(device).eval()
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_mod = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()

    tasks = build_task_list()
    my_tasks = tasks[rank::world_size]
    print(f"[rank {rank}] Assigned {len(my_tasks)}/{len(tasks)} archives.", flush=True)

    cur_shard: dict[str, dict] = {}
    local_shard_idx = 0
    manifest_rows: list[dict] = []
    n_ok = n_skip = 0
    aug_bases: list[tuple[np.ndarray, str]] = []  # Rank 0 collects 500 LibriTTS-R bases for 1,000 DSP augs!

    def flush() -> None:
        nonlocal cur_shard, local_shard_idx
        if not cur_shard:
            return
        name = f"audio3c_r{rank}_{local_shard_idx:02d}.pt"
        p = shard_dir / name
        tmp = p.with_suffix(".pt.tmp")
        torch.save(cur_shard, str(tmp))
        os.replace(tmp, p)
        print(
            f"  [rank {rank}] Flushed {name}: {len(cur_shard)} clips ({p.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)",
            flush=True,
        )
        cur_shard = {}
        local_shard_idx += 1

    def add_clip(cid: str, src: str, wav16: np.ndarray, raw_text: str, trailing_tag: str = "", style: str = "default") -> bool:
        nonlocal n_ok, n_skip
        feats = extract_clip_feats(
            wav16, raw_text, trailing_tag, style, device, w_fe, w_enc, wl_fe, wl_mod, ctc_proc, ctc_mod, ctc_vocab, ink_tok
        )
        if feats is None:
            n_skip += 1
            return False
        cur_shard[cid] = feats
        manifest_rows.append(
            {
                "id": cid,
                "source": src,
                "style": style,
                "raw_text": raw_text,
                "full_text": feats["full_text"],
                "n_suffix": feats["n_suffix"],
                "n_slots": int(feats["slot_map"].shape[0]),
                "shard": f"audio3c_r{rank}_{local_shard_idx:02d}.pt",
            }
        )
        n_ok += 1
        if len(cur_shard) >= 2000:
            flush()
        return True

    for t_i, (src, repo, rfile) in enumerate(my_tasks):
        lp = hf_hub_download(repo, rfile, repo_type="dataset", local_dir=str(tmp_dl))
        if src == "libritts_r":
            pf = pq.ParquetFile(lp)
            want_cols = [c for c in pf.schema_arrow.names if c in ("audio", "text_normalized", "text_original", "speaker_id", "id")]
            pq_ok = 0
            for rg in range(pf.num_row_groups):
                if pq_ok >= 1000:
                    break
                for r in pf.read_row_group(rg, columns=want_cols).to_pylist():
                    if pq_ok >= 1000:
                        break
                    spk = r.get("speaker_id")
                    try:
                        if spk is not None and int(spk) in held_out_spks:
                            continue
                    except Exception:
                        pass
                    raw_t = clean_text(r.get("text_normalized") or r.get("text_original") or "")
                    words = raw_t.split()
                    if len(words) < 3 or len(words) > 40 or not all(32 <= ord(c) < 127 for c in raw_t):
                        continue
                    if norm_cmp(raw_t) in held_out_qs:
                        continue
                    wav16 = decode_audio_16k(r.get("audio"))
                    if wav16 is None:
                        continue
                    dur = len(wav16) / float(SR)
                    if not (1.0 <= dur <= 11.5):
                        continue
                    cid = f"lr3c_{r.get('id', f'r{rank}_{t_i}_{pq_ok}')}"
                    if add_clip(cid, "libritts_r", wav16, raw_t):
                        pq_ok += 1
                        if rank == 0 and len(aug_bases) < 500 and (1.5 <= dur <= 7.0) and len(words) >= 4:
                            aug_bases.append((wav16.copy(), raw_t))
        elif src == "emilia_en":
            tar_ok = 0
            pending_json: dict[str, dict] = {}
            pending_audio: dict[str, bytes] = {}
            with tarfile.open(lp, "r") as tf:
                for member in tf:
                    if tar_ok >= 3000:
                        break
                    if not member.isfile():
                        continue
                    stem, ext = os.path.splitext(os.path.basename(member.name))
                    if ext == ".json":
                        try:
                            meta = json.loads(tf.extractfile(member).read().decode("utf-8", errors="ignore"))
                        except Exception:
                            continue
                        if float(meta.get("dnsmos") or 0.0) < 3.25 or not (1.2 <= float(meta.get("duration") or 0.0) <= 11.5):
                            pending_audio.pop(stem, None)
                            continue
                        if stem in pending_audio:
                            raw_b = pending_audio.pop(stem)
                            raw_t = clean_text(meta.get("text") or "")
                            words = raw_t.split()
                            if 3 <= len(words) <= 40 and all(32 <= ord(c) < 127 for c in raw_t) and norm_cmp(raw_t) not in held_out_qs:
                                wav16 = decode_audio_16k(raw_b)
                                if wav16 is not None and add_clip(f"em3c_{stem}", "emilia_en", wav16, raw_t):
                                    tar_ok += 1
                        else:
                            pending_json[stem] = meta
                    elif ext in (".mp3", ".wav", ".flac", ".ogg"):
                        if stem in pending_json:
                            meta = pending_json.pop(stem)
                            raw_b = tf.extractfile(member).read()
                            raw_t = clean_text(meta.get("text") or "")
                            words = raw_t.split()
                            if 3 <= len(words) <= 40 and all(32 <= ord(c) < 127 for c in raw_t) and norm_cmp(raw_t) not in held_out_qs:
                                wav16 = decode_audio_16k(raw_b)
                                if wav16 is not None and add_clip(f"em3c_{stem}", "emilia_en", wav16, raw_t):
                                    tar_ok += 1
                        elif len(pending_audio) < 64:
                            pending_audio[stem] = tf.extractfile(member).read()

        Path(lp).unlink(missing_ok=True)
        print(
            f"[rank {rank}] Done {t_i+1}/{len(my_tasks)} ({src} {os.path.basename(rfile)}) | "
            f"ok={n_ok} skip={n_skip} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # Rank 0: generate 1,000 fresh DSP acoustic augmentations with TRAILING tags!
    if rank == 0 and aug_bases:
        print(f"[rank 0] Generating {2*len(aug_bases)} fresh DSP acoustic augs with trailing tags...", flush=True)
        n_aug = 0
        for i, (base, txt) in enumerate(aug_bases):
            pair_type = i % 3
            if pair_type == 0:
                variants = [
                    ("dry", " [dry studio voice]", base, txt),
                    ("reverb", " [echoing indoor room reverb]", add_reverb(base, seed=3000 + i), txt),
                ]
            elif pair_type == 1:
                variants = [
                    ("pitch_low", " [deep low-pitched voice]", shift_pitch(base, -4.5), txt),
                    ("pitch_high", " [high-pitched voice]", shift_pitch(base, +4.5), txt),
                ]
            else:
                short_txt = " ".join(txt.split()[:4])
                variants = [
                    ("burst_1", " [one speech burst]", make_bursts(base, 1), short_txt),
                    ("burst_3", " [three repeated speech bursts]", make_bursts(base, 3), f"{short_txt} {short_txt} {short_txt}"),
                ]
            for cond, tag, wav_out, align_t in variants:
                cid = f"aug3c_{n_aug:05d}_{cond}"
                if add_clip(cid, f"aug_{cond}", wav_out, align_t, trailing_tag=tag, style=f"aug_{cond}"):
                    n_aug += 1
        print(f"[rank 0] Generated {n_aug} DSP acoustic augs ({time.time()-t0:.1f}s)", flush=True)

    flush()
    shutil.rmtree(tmp_dl, ignore_errors=True)
    m_path = out_dir / f"manifest_3c_r{rank}.json"
    m_path.write_text(json.dumps(manifest_rows))
    print(f"[rank {rank}] FINISHED: {n_ok} clips saved in {time.time()-t0:.1f}s -> {m_path.name}", flush=True)


def merge_manifests(root: Path, world_size: int) -> None:
    out_dir = root / "data" / "phase3c"
    all_rows = []
    for r in range(world_size):
        p = out_dir / f"manifest_3c_r{r}.json"
        if p.exists():
            all_rows.extend(json.loads(p.read_text()))
    (out_dir / "manifest_3c.json").write_text(json.dumps(all_rows))
    src_counts = Counter(r["source"] for r in all_rows)
    total_hrs = sum(r["n_slots"] for r in all_rows) / 6.25 / 3600.0
    print(f"Merged Phase 3c manifest: {len(all_rows)} NEW clips (~{total_hrs:.1f}h) | {dict(src_counts)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=3)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.merge_only:
        merge_manifests(root, args.world_size)
    else:
        run_worker(root, args.rank, args.world_size)


if __name__ == "__main__":
    main()
