"""Phase 4b Step 1: 3-GPU Parallel Wide-Vocab + Natural Conversational Log-Mel Prep.

Complements our existing 47.5h Phase 4 studio conversational shards (57,239 Expresso + DailyTalk clips)
with 3 ungated, high-impact datasets aligned to the exact same Vocos-24kHz 64ms Log-Mel patch format:
  1. TTS-AGI/emilia-yodas (6 EN tar shards EN-B000000..005, filtered to DNSMOS >= 3.25 -> ~28k spontaneous podcast/YouTube clips!)
  2. parler-tts/libritts_r_filtered (all 18 train.clean.100 parquets -> ~24k crisp wide-vocab studio clips!)
  3. reach-vb/jenny_tts_dataset (all 10 parquets -> ~20k clips = ~28h of ONE warm natural single female voice `jenny`!)

Deletes every temp tar/parquet immediately after processing to keep disk usage lean.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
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
from transformers import AutoProcessor, AutoTokenizer, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc
from inkling_duplex.phase2b_prep_ljspeech import CTC_ID, CTC_SR, INK_MODEL
from inkling_duplex.phase4_prep_data import (
    MEL_HOP,
    MEL_SR,
    PATCH_FRAMES,
    PATCH_HZ,
    clean_text,
    decode_audio_to_16k_24k,
    map_tokens_to_patch_durations,
)
from inkling_duplex.vocos_24k import Vocos24k

EMILIA_REPO = "TTS-AGI/emilia-yodas"
LIBRITTS_REPO = "parler-tts/libritts_r_filtered"
JENNY_REPO = "reach-vb/jenny_tts_dataset"


def decode_raw_bytes(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    except Exception:
        try:
            wav, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=True)
            wav = wav.astype(np.float32)
        except Exception:
            return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size < int(0.5 * sr):
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None
    wav = (wav * (0.84 / peak)).astype(np.float32)
    wav16 = librosa.resample(wav, orig_sr=sr, target_sr=CTC_SR) if sr != CTC_SR else wav
    wav24 = librosa.resample(wav, orig_sr=sr, target_sr=MEL_SR) if sr != MEL_SR else wav
    return wav16, wav24


def assign_split_4b(cid: str, speaker: str) -> str:
    h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
    if speaker == "jenny":
        if (h % 60) == 0:
            return "val_jenny"
    elif (h % 300) == 0:
        return "val_4b_other"
    return "train"


def build_task_list() -> list[tuple[str, str, str]]:
    api = HfApi()
    tasks: list[tuple[str, str, str]] = []
    # 1. Emilia-YODAS: 6 clean EN tar shards (2 per GPU -> ~25-35k high-DNSMOS real-world clips)
    for idx in range(6):
        tasks.append(("emilia_en", EMILIA_REPO, f"EN/EN-B{idx:06d}.tar"))
    # 2. LibriTTS-R clean-100: all 18 parquets (6 per GPU)
    lib_files = sorted(
        x.rfilename
        for x in api.dataset_info(LIBRITTS_REPO).siblings
        if x.rfilename.endswith(".parquet") and "train.clean.100" in x.rfilename
    )
    for f in lib_files:
        tasks.append(("libritts_r", LIBRITTS_REPO, f))
    # 3. Jenny 30h single-speaker natural female: all 10 parquets
    jen_files = sorted(
        x.rfilename
        for x in api.dataset_info(JENNY_REPO).siblings
        if x.rfilename.endswith(".parquet")
    )
    for f in jen_files:
        tasks.append(("jenny", JENNY_REPO, f))
    return tasks


@torch.inference_mode()
def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase4b"
    shard_dir = out_dir / "mel_shards"
    tmp_dl = out_dir / f"_dl_r{rank}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    tasks = build_task_list()
    my_tasks = tasks[rank::world_size]
    print(f"[rank {rank}/{world_size}] Assigned {len(my_tasks)}/{len(tasks)} archives (Emilia-YODAS + LibriTTS-R + Jenny)", flush=True)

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
        name = f"mel4b_r{rank}_{local_shard_idx:02d}.pt"
        p = shard_dir / name
        tmp = p.with_suffix(".pt.tmp")
        torch.save(cur_shard, str(tmp))
        os.replace(tmp, p)
        print(f"  [rank {rank}] Flushed {name}: {len(cur_shard)} clips ({p.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)
        cur_shard = {}
        local_shard_idx += 1

    def process_clip(src: str, cid: str, spk: str, text_raw: str, wav16: np.ndarray, wav24: np.ndarray) -> None:
        nonlocal n_ok, n_skip
        text = clean_text(text_raw)
        words = text.split()
        if len(words) < 3 or len(words) > 45 or not all(32 <= ord(c) < 127 for c in text):
            n_skip += 1
            return
        dur_raw = len(wav24) / float(MEL_SR)
        if not (0.8 <= dur_raw <= 13.0):
            n_skip += 1
            return

        inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
        logits = ctc_model(inp).logits[0]
        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
        w_spans_50 = word_spans_from_ctc(log_probs, text, ctc_vocab)
        if not w_spans_50:
            n_skip += 1
            return

        sec_per_ctc = (len(wav16) / float(CTC_SR)) / float(log_probs.shape[0])
        w_spans_sec = [(w, s * sec_per_ctc, e * sec_per_ctc) for (w, s, e) in w_spans_50]

        trim_s = max(0.0, w_spans_sec[0][1] - 0.08)
        trim_e = min(dur_raw, w_spans_sec[-1][2] + 0.14)
        s24 = int(round(trim_s * MEL_SR))
        e24 = int(round(trim_e * MEL_SR))
        wav24_trim = wav24[s24:e24]
        if len(wav24_trim) < MEL_HOP * (PATCH_FRAMES * 4):
            n_skip += 1
            return

        x = torch.from_numpy(wav24_trim).to(device).unsqueeze(0)
        mel = vocos.encode_mel(x)[0].transpose(0, 1).cpu().to(torch.float16)
        rem = mel.shape[0] % PATCH_FRAMES
        if rem != 0:
            pad_n = PATCH_FRAMES - rem
            mel = torch.cat([mel, mel[-1:].expand(pad_n, 100)], dim=0)
        n_patches = int(mel.shape[0] // PATCH_FRAMES)
        if n_patches < 4 or n_patches > 220:
            n_skip += 1
            return

        mapped = map_tokens_to_patch_durations(text, ink_tok, w_spans_sec, trim_s, n_patches)
        if mapped is None:
            n_skip += 1
            return
        tok_ids, durs = mapped

        split = assign_split_4b(cid, spk)
        cur_shard[cid] = {
            "split": split,
            "source": src,
            "speaker": spk,
            "style": "default",
            "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
            "durations": torch.tensor(durs, dtype=torch.int16),
            "mel": mel,
        }
        manifest_rows.append(
            {
                "id": cid,
                "split": split,
                "source": src,
                "speaker": spk,
                "style": "default",
                "text": text,
                "n_patches": n_patches,
                "dur_sec": round(n_patches / PATCH_HZ, 2),
                "mel_shard": f"mel4b_r{rank}_{local_shard_idx:02d}.pt",
            }
        )
        n_ok += 1
        if len(cur_shard) >= 2500:
            flush()

    for t_i, (src, repo, rfile) in enumerate(my_tasks):
        lp = hf_hub_download(repo, rfile, repo_type="dataset", local_dir=str(tmp_dl))
        if src == "emilia_en":
            # Stream tar sequentially: pair .json + .mp3 by stem; filter to DNSMOS >= 3.25 & cap 6,500 clips/tar (~39k total across 6 tars)
            tar_ok = 0
            pending_json: dict[str, dict] = {}
            pending_audio: dict[str, bytes] = {}
            with tarfile.open(lp, "r") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    stem, ext = os.path.splitext(os.path.basename(member.name))
                    if ext == ".json":
                        try:
                            meta = json.loads(tf.extractfile(member).read().decode("utf-8", errors="ignore"))
                        except Exception:
                            continue
                        if float(meta.get("dnsmos") or 0.0) < 3.25 or not (1.2 <= float(meta.get("duration") or 0.0) <= 12.5):
                            pending_audio.pop(stem, None)
                            continue
                        if stem in pending_audio:
                            raw_b = pending_audio.pop(stem)
                            dec = decode_raw_bytes(raw_b)
                            if dec is not None:
                                process_clip("emilia_en", f"em_{stem}", f"em_{meta.get('speaker', stem)}", meta.get("text", ""), dec[0], dec[1])
                                tar_ok += 1
                        else:
                            pending_json[stem] = meta
                    elif ext in (".mp3", ".wav", ".flac", ".ogg"):
                        if stem in pending_json:
                            meta = pending_json.pop(stem)
                            raw_b = tf.extractfile(member).read()
                            dec = decode_raw_bytes(raw_b)
                            if dec is not None:
                                process_clip("emilia_en", f"em_{stem}", f"em_{meta.get('speaker', stem)}", meta.get("text", ""), dec[0], dec[1])
                                tar_ok += 1
                        else:
                            # Keep bounded in case audio precedes json
                            if len(pending_audio) < 64:
                                pending_audio[stem] = tf.extractfile(member).read()
                    if tar_ok >= 5500:
                        break
        else:
            pf = pq.ParquetFile(lp)
            want_cols = [c for c in pf.schema_arrow.names if c in ("audio", "text_normalized", "text_original", "speaker_id", "id", "transcription", "file_name")]
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg, columns=want_cols).to_pylist():
                    decoded = decode_audio_to_16k_24k(r.get("audio"))
                    if decoded is None:
                        n_skip += 1
                        continue
                    if src == "libritts_r":
                        txt = r.get("text_normalized") or r.get("text_original") or ""
                        spk = f"libritts_{r['speaker_id']}"
                        cid = f"lr_{r['id']}"
                    else:
                        txt = r.get("transcription") or ""
                        spk = "jenny"
                        fn = str(r.get("file_name") or "").replace("/", "_")
                        cid = f"jn_{fn}"
                    process_clip(src, cid, spk, txt, decoded[0], decoded[1])

        Path(lp).unlink(missing_ok=True)
        print(f"  [rank {rank}] {t_i+1}/{len(my_tasks)} ({src}:{Path(rfile).name}) | ok={n_ok} skip={n_skip} ({time.time()-t0:.1f}s)", flush=True)

    flush()
    (out_dir / f"manifest_4b_r{rank}.json").write_text(json.dumps(manifest_rows))
    print(f"[rank {rank}] DONE: {n_ok} new clips saved in {time.time()-t0:.1f}s", flush=True)


def merge_meta(root: Path, world_size: int) -> None:
    t0 = time.time()
    p4_dir = root / "data" / "phase4"
    out_dir = root / "data" / "phase4b"
    shard_dir = out_dir / "mel_shards"

    all_rows: list[dict] = []
    for r in range(world_size):
        p = out_dir / f"manifest_4b_r{r}.json"
        all_rows.extend(json.loads(p.read_text()))
        p.unlink(missing_ok=True)
    (out_dir / "manifest_4b_new.json").write_text(json.dumps(all_rows, indent=2))

    # Reuse exact Phase 4 mu_mel / std_mel for seamless warm-start from Phase 4 best_stage1.pt,
    # and harvest clean 2.05s (32-patch) speaker reference clips for jenny + all new speakers!
    base_stats = torch.load(str(p4_dir / "mel_stats.pt"), map_location="cpu", weights_only=False)
    spk_refs: dict[str, torch.Tensor] = dict(base_stats["spk_refs"])
    REF_FRAMES = 32 * PATCH_FRAMES

    for sp in sorted(shard_dir.glob("mel4b_r*.pt")):
        sh = torch.load(str(sp), map_location="cpu", weights_only=False)
        for cid, item in sh.items():
            if item["split"] == "train" and item["mel"].shape[0] >= REF_FRAMES:
                spk = item["speaker"]
                if spk not in spk_refs:
                    spk_refs[spk] = item["mel"][:REF_FRAMES].clone()
        del sh

    merged_stats = {
        "mu_mel": base_stats["mu_mel"],
        "std_mel": base_stats["std_mel"],
        "patch_frames": PATCH_FRAMES,
        "spk_refs": spk_refs,
        "ex04_style_refs": base_stats["ex04_style_refs"],
    }
    stats_path = out_dir / "mel_stats_4b.pt"
    torch.save(merged_stats, str(stats_path))

    c_src = Counter(r["source"] for r in all_rows if r["split"] == "train")
    c_spl = Counter(r["split"] for r in all_rows)
    jen_tr = sum(1 for r in all_rows if r["split"] == "train" and r["speaker"] == "jenny")
    jen_hrs = sum(r["dur_sec"] for r in all_rows if r["split"] == "train" and r["speaker"] == "jenny") / 3600.0
    tot_hrs = sum(r["dur_sec"] for r in all_rows if r["split"] == "train") / 3600.0
    print(f"\nPhase 4b Prep Merge COMPLETE in {time.time()-t0:.1f}s:", flush=True)
    print(f"  Splits: {dict(c_spl)}", flush=True)
    print(f"  New train sources: {dict(c_src)} | NEW TOTAL = {tot_hrs:.2f} hours (plus 47.46h Phase 4 = {tot_hrs + 47.46:.2f}h!)", flush=True)
    print(f"  Target Voice #2 (jenny): {jen_tr} train clips ({jen_hrs:.2f} hours) | has_ref={'jenny' in spk_refs}", flush=True)
    print(f"  Total unique speakers with refs: {len(spk_refs)} -> saved {stats_path}", flush=True)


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
