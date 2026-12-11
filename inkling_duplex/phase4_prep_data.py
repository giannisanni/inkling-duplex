"""Phase 4 Step 1: 3-GPU Parallel Studio Conversational & Expressive Log-Mel Dataset Prep.

Streams 100% natural, conversational, expressive studio English audio (ZERO flat 1890s audiobooks!):
  1. nytopop/expresso-conversational (all 36 shards, 48kHz studio improvised dialogues, filtered to natural styles)
  2. ylacombe/expresso (all 12 read shards, 48kHz studio 8-emotion clips across ex01..ex04)
  3. eustlb/dailytalk (all 9 shards, everyday 2-speaker studio English conversations)

Computes exact Vocos-24kHz 100-bin Log-Mel (padded to exact multiple of PATCH_FRAMES=6 -> 15.625 Hz = 64 ms/patch)
+ exact Wav2Vec2-CTC token durations at the 15.625 Hz patch clock! Deletes each temp parquet immediately.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc
from inkling_duplex.phase2b_prep_ljspeech import CTC_ID, CTC_SR, INK_MODEL
from inkling_duplex.phase3a_prep_data import EMOTION_EVAL_PROMPTS
from inkling_duplex.vocos_24k import Vocos24k

MEL_SR = 24000
MEL_HOP = 256
MEL_HZ = MEL_SR / float(MEL_HOP)  # 93.75 Hz
PATCH_FRAMES = 6                  # 6 mel frames = 64 ms/patch -> 15.625 Hz AR clock!
PATCH_HZ = MEL_HZ / float(PATCH_FRAMES)

EXP_CONV_REPO = "nytopop/expresso-conversational"
EXP_READ_REPO = "ylacombe/expresso"
DAILYTALK_REPO = "eustlb/dailytalk"

# Keep natural human conversational & expressive styles; skip cartoonish roleplay (animal/child/singing)
SKIP_STYLES = {"animal", "animaldir", "child", "childdir", "singing"}
STYLE_NORMALIZE = {
    "neutral": "default",
    "essentials": "default",
    "enunciated": "default",
    "projected": "emphasis",
    "sympathetic": "sad",
}


def decode_audio_to_16k_24k(audio_field) -> tuple[np.ndarray, np.ndarray] | None:
    if isinstance(audio_field, dict):
        if audio_field.get("bytes"):
            wav, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
        elif audio_field.get("array") is not None:
            wav = np.asarray(audio_field["array"], dtype=np.float32)
            sr = int(audio_field["sampling_rate"])
        elif audio_field.get("path") and os.path.exists(audio_field["path"]):
            wav, sr = sf.read(audio_field["path"], dtype="float32")
        else:
            return None
    else:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size < int(0.4 * sr):
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None
    # Gentle studio peak normalization to -1.5 dBFS (0.84)
    wav = (wav * (0.84 / peak)).astype(np.float32)
    wav16 = librosa.resample(wav, orig_sr=sr, target_sr=CTC_SR) if sr != CTC_SR else wav
    wav24 = librosa.resample(wav, orig_sr=sr, target_sr=MEL_SR) if sr != MEL_SR else wav
    return wav16, wav24


def clean_text(raw: str) -> str:
    s = re.sub(r"\[[^\]]*\]", " ", raw or "")
    s = re.sub(r"<[^>]*>", " ", s)
    s = " ".join(s.strip().split())
    return s


def map_tokens_to_patch_durations(
    text: str,
    tok,
    word_spans_sec: list[tuple[str, float, float]],
    trim_start: float,
    n_patches: int,
) -> tuple[list[int], list[int]] | None:
    tok_ids = tok.encode(text, add_special_tokens=False)
    if not tok_ids or len(tok_ids) > 120:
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

    t_total = n_patches / PATCH_HZ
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

    cum_p: list[int] = []
    prev_p = 0
    for i, (_c0, c1) in enumerate(tok_char_spans):
        if i == len(tok_char_spans) - 1:
            p_end = n_patches
        else:
            t_end = float(np.interp(float(c1), ac, at))
            p_end = int(round(t_end * PATCH_HZ))
            p_end = max(prev_p, min(n_patches, p_end))
        cum_p.append(p_end)
        prev_p = p_end

    durs = [cum_p[0]] + [cum_p[i] - cum_p[i - 1] for i in range(1, len(cum_p))]
    if sum(durs) != n_patches or any(d < 0 for d in durs):
        return None
    return tok_ids, durs


def assign_split(cid: str, source: str, speaker: str) -> str:
    h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
    if speaker == "expresso_ex04":
        if source == "expresso_conv" and (h % 60) == 0:
            return "val_ex04_conv"
        if source == "expresso_read" and (h % 30) == 0:
            return "val_ex04_read"
    elif (h % 250) == 0:
        return "val_other"
    return "train"


def build_task_list() -> list[tuple[str, str, str]]:
    api = HfApi()
    tasks: list[tuple[str, str, str]] = []
    for f in sorted(x.rfilename for x in api.dataset_info(EXP_CONV_REPO).siblings if x.rfilename.endswith(".parquet")):
        tasks.append(("expresso_conv", EXP_CONV_REPO, f))
    for f in sorted(x.rfilename for x in api.dataset_info(EXP_READ_REPO).siblings if x.rfilename.startswith("read/") and x.rfilename.endswith(".parquet")):
        tasks.append(("expresso_read", EXP_READ_REPO, f))
    for f in sorted(x.rfilename for x in api.dataset_info(DAILYTALK_REPO).siblings if x.rfilename.endswith(".parquet")):
        tasks.append(("dailytalk", DAILYTALK_REPO, f))
    return tasks


@torch.inference_mode()
def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase4"
    shard_dir = out_dir / "mel_shards"
    tmp_dl = out_dir / f"_dl_r{rank}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    tasks = build_task_list()
    my_tasks = tasks[rank::world_size]
    print(f"[rank {rank}/{world_size}] Assigned {len(my_tasks)}/{len(tasks)} parquets across expresso-conv + expresso-read + dailytalk", flush=True)

    device = torch.device("cuda")
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()
    vocos = Vocos24k.from_pretrained().to(device).eval()

    cur_shard: dict[str, dict] = {}
    local_shard_idx = 0
    manifest_rows: list[dict] = []
    n_ok = n_skip = 0

    def flush() -> None:
        nonlocal cur_shard, local_shard_idx
        if not cur_shard:
            return
        name = f"mel_r{rank}_{local_shard_idx:02d}.pt"
        p = shard_dir / name
        tmp = p.with_suffix(".pt.tmp")
        torch.save(cur_shard, str(tmp))
        os.replace(tmp, p)
        print(f"  [rank {rank}] Flushed {name}: {len(cur_shard)} clips ({p.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)
        cur_shard = {}
        local_shard_idx += 1

    for t_i, (src, repo, rfile) in enumerate(my_tasks):
        lp = hf_hub_download(repo, rfile, repo_type="dataset", local_dir=str(tmp_dl))
        pf = pq.ParquetFile(lp)
        # Only read needed columns (skip dailytalk's huge audio_codes column!)
        cols = [c for c in pf.schema_arrow.names if c in ("audio", "text", "speaker_id", "style", "id", "conversation_id", "turn_id")]
        for rg in range(pf.num_row_groups):
            for r_idx, r in enumerate(pf.read_row_group(rg, columns=cols).to_pylist()):
                raw_style = str(r.get("style", "default") or "default").lower().strip()
                if raw_style in SKIP_STYLES:
                    n_skip += 1
                    continue
                style = STYLE_NORMALIZE.get(raw_style, raw_style)

                text = clean_text(r.get("text", ""))
                words = text.split()
                if len(words) < 2 or len(words) > 45 or not all(32 <= ord(c) < 127 for c in text):
                    n_skip += 1
                    continue

                decoded = decode_audio_to_16k_24k(r.get("audio"))
                if decoded is None:
                    n_skip += 1
                    continue
                wav16, wav24 = decoded
                dur_raw = len(wav24) / float(MEL_SR)
                if not (0.7 <= dur_raw <= 13.0):
                    n_skip += 1
                    continue

                if src == "expresso_conv":
                    spk = f"expresso_{r['speaker_id']}"
                    cid = f"ec_{r['id']}"
                elif src == "expresso_read":
                    spk = f"expresso_{r['speaker_id']}"
                    cid = f"er_{r['id']}"
                else:
                    spk = f"dailytalk_s{r['speaker_id']}"
                    cid = f"dt_{r['conversation_id']}_{r['turn_id']}"

                # Wav2Vec2 CTC forced alignment
                inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
                logits = ctc_model(inp).logits[0]
                log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
                w_spans_50 = word_spans_from_ctc(log_probs, text, ctc_vocab)
                if not w_spans_50:
                    n_skip += 1
                    continue

                sec_per_ctc = (len(wav16) / float(CTC_SR)) / float(log_probs.shape[0])
                w_spans_sec = [(w, s * sec_per_ctc, e * sec_per_ctc) for (w, s, e) in w_spans_50]

                trim_s = max(0.0, w_spans_sec[0][1] - 0.08)
                trim_e = min(dur_raw, w_spans_sec[-1][2] + 0.14)
                s24 = int(round(trim_s * MEL_SR))
                e24 = int(round(trim_e * MEL_SR))
                wav24_trim = wav24[s24:e24]
                if len(wav24_trim) < MEL_HOP * (PATCH_FRAMES * 4):
                    n_skip += 1
                    continue

                x = torch.from_numpy(wav24_trim).to(device).unsqueeze(0)
                mel = vocos.encode_mel(x)[0].transpose(0, 1).cpu().to(torch.float16)  # (T_mel, 100)
                rem = mel.shape[0] % PATCH_FRAMES
                if rem != 0:
                    pad_n = PATCH_FRAMES - rem
                    mel = torch.cat([mel, mel[-1:].expand(pad_n, 100)], dim=0)
                n_patches = int(mel.shape[0] // PATCH_FRAMES)
                if n_patches < 4 or n_patches > 220:
                    n_skip += 1
                    continue

                mapped = map_tokens_to_patch_durations(text, ink_tok, w_spans_sec, trim_s, n_patches)
                if mapped is None:
                    n_skip += 1
                    continue
                tok_ids, durs = mapped

                split = assign_split(cid, src, spk)
                cur_shard[cid] = {
                    "split": split,
                    "source": src,
                    "speaker": spk,
                    "style": style,
                    "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
                    "durations": torch.tensor(durs, dtype=torch.int16),
                    "mel": mel,  # (n_patches * 6, 100) fp16
                }
                manifest_rows.append(
                    {
                        "id": cid,
                        "split": split,
                        "source": src,
                        "speaker": spk,
                        "style": style,
                        "text": text,
                        "n_patches": n_patches,
                        "dur_sec": round(n_patches / PATCH_HZ, 2),
                        "mel_shard": f"mel_r{rank}_{local_shard_idx:02d}.pt",
                    }
                )
                n_ok += 1
                if len(cur_shard) >= 2500:
                    flush()

        Path(lp).unlink(missing_ok=True)
        print(f"  [rank {rank}] {t_i+1}/{len(my_tasks)} ({src}:{Path(rfile).name}) | ok={n_ok} skip={n_skip} ({time.time()-t0:.1f}s)", flush=True)

    flush()
    (out_dir / f"manifest_r{rank}.json").write_text(json.dumps(manifest_rows))
    print(f"[rank {rank}] DONE: {n_ok} clips saved in {time.time()-t0:.1f}s", flush=True)


def merge_meta(root: Path, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase4"
    shard_dir = out_dir / "mel_shards"
    all_rows: list[dict] = []
    for r in range(world_size):
        p = out_dir / f"manifest_r{r}.json"
        all_rows.extend(json.loads(p.read_text()))
        p.unlink(missing_ok=True)

    # Append exact 30 OOD replies (from Phase 2b manifest) + 8 emotional eval prompts
    p2b_eval = [r for r in json.loads((root / "data" / "phase2b" / "manifest_v2.json").read_text()) if r["split"] == "eval"]
    for r in p2b_eval:
        all_rows.append({"id": r["id"], "split": "eval", "source": "eval30", "speaker": "expresso_ex04", "style": "default", "text": r["text"], "n_patches": 0, "dur_sec": 0.0, "mel_shard": ""})
    for eid, style, txt in EMOTION_EVAL_PROMPTS:
        all_rows.append({"id": eid, "split": "eval_emo", "source": "eval_emo", "speaker": "expresso_ex04", "style": style, "text": txt, "n_patches": 0, "dur_sec": 0.0, "mel_shard": ""})

    (out_dir / "manifest_4.json").write_text(json.dumps(all_rows, indent=2))

    # Compute global Vocos Mel mean/std across all shards + harvest clean 2.0s (32-patch) studio reference clips per speaker & ex04 style!
    s1 = torch.zeros(100, dtype=torch.float64)
    s2 = torch.zeros(100, dtype=torch.float64)
    n_frames = 0
    spk_refs: dict[str, torch.Tensor] = {}
    ex04_style_refs: dict[str, torch.Tensor] = {}
    REF_FRAMES = 32 * PATCH_FRAMES  # 32 patches = 2.05 seconds!

    for sp in sorted(shard_dir.glob("mel_r*.pt")):
        sh = torch.load(str(sp), map_location="cpu", weights_only=False)
        for cid, item in sh.items():
            if item["split"] == "train":
                m = item["mel"].to(torch.float64)
                s1 += m.sum(dim=0)
                s2 += (m * m).sum(dim=0)
                n_frames += m.shape[0]
                spk = item["speaker"]
                st = item["style"]
                if m.shape[0] >= REF_FRAMES:
                    if spk not in spk_refs and st == "default":
                        spk_refs[spk] = item["mel"][:REF_FRAMES].clone()
                    if spk == "expresso_ex04" and st not in ex04_style_refs:
                        ex04_style_refs[st] = item["mel"][:REF_FRAMES].clone()
        del sh

    mu = (s1 / max(1, n_frames)).to(torch.float32)
    std = (s2 / max(1, n_frames) - (s1 / max(1, n_frames)) ** 2).clamp_min(1e-6).sqrt().to(torch.float32)
    stats_path = out_dir / "mel_stats.pt"
    torch.save(
        {
            "mu_mel": mu,
            "std_mel": std,
            "n_train_frames": n_frames,
            "patch_frames": PATCH_FRAMES,
            "spk_refs": spk_refs,
            "ex04_style_refs": ex04_style_refs,
        },
        str(stats_path),
    )

    c_src = Counter(r["source"] for r in all_rows if r["split"] == "train")
    c_spl = Counter(r["split"] for r in all_rows)
    ex04_tr = sum(1 for r in all_rows if r["split"] == "train" and r["speaker"] == "expresso_ex04")
    ex04_hrs = sum(r["dur_sec"] for r in all_rows if r["split"] == "train" and r["speaker"] == "expresso_ex04") / 3600.0
    tot_hrs = sum(r["dur_sec"] for r in all_rows if r["split"] == "train") / 3600.0
    print(f"\nPhase 4 Merge COMPLETE in {time.time()-t0:.1f}s:", flush=True)
    print(f"  Splits: {dict(c_spl)}", flush=True)
    print(f"  Train sources: {dict(c_src)} | TOTAL = {tot_hrs:.2f} hours", flush=True)
    print(f"  Target Single Voice (expresso_ex04): {ex04_tr} train clips ({ex04_hrs:.2f} hours) | style_refs={sorted(ex04_style_refs.keys())}", flush=True)
    print(f"  Saved stats -> {stats_path} | mu={mu.mean():.3f} std={std.mean():.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.merge:
        merge_meta(root, args.world_size)
    else:
        run_worker(root, args.rank, args.world_size)


if __name__ == "__main__":
    main()
