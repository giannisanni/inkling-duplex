"""Phase 3a Step 1: 3-GPU streaming VibeVoice 7.5 Hz 64-d σ-VAE + exact CTC extraction for:
  - ylacombe/expresso (all 12 parquet shards -> ~11h studio expressive speech across 8 styles:
    default, happy, sad, confused, laughing, whisper, enunciated, emphasis)
  - parler-tts/libritts_r_filtered (10 strided shards of clean/train.clean.100 -> ~26h studio 24kHz diverse vocab)
  - Reuses all 12,828 existing LJSpeech clips from data/phase2c/vibevoice_dataset.pt!

Streams 1 parquet shard at a time in RAM and deletes temp HF parquet cache after reading so disk stays tiny (<3 GB).
"""

from __future__ import annotations

import argparse
import io
import json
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
from transformers import AutoProcessor, AutoTokenizer, VibeVoiceAcousticTokenizerModel, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc
from inkling_duplex.phase2b_prep_ljspeech import CTC_ID, CTC_SR, INK_MODEL
from inkling_duplex.phase2c_prep_vibevoice import VV_HOP, VV_ID, VV_SR, extract_vv_latents, map_tokens_to_vv_durations

EXPRESSO_REPO = "ylacombe/expresso"
LIBRITTS_REPO = "parler-tts/libritts_r_filtered"

# Expressive emotional eval prompts to verify tone control directly from frozen Inkling L18/L23!
EMOTION_EVAL_PROMPTS: list[dict] = [
    {"id": "emo_happy_01", "style": "happy", "text": "Congratulations on your well-deserved promotion! I am so excited for you!"},
    {"id": "emo_sad_01", "style": "sad", "text": "I am really sorry to hear you are feeling overwhelmed today."},
    {"id": "emo_confused_01", "style": "confused", "text": "Wait, really? Are you sure that is how the experiment worked?"},
    {"id": "emo_whisper_01", "style": "whisper", "text": "Please close the door quietly before you leave the room."},
    {"id": "emo_laughing_01", "style": "laughing", "text": "Oh that is hilarious, I cannot believe that actually worked on the first try!"},
    {"id": "emo_emphasis_01", "style": "emphasis", "text": "The most important thing is to never lose the intelligence of the frozen backbone."},
    {"id": "emo_default_01", "style": "default", "text": "The capital of France is Paris, and the largest ocean on Earth is the Pacific Ocean."},
    {"id": "emo_happy_02", "style": "happy", "text": "Good morning! Everything looks great on my end, ready whenever you are."},
]


def clean_text(s: str) -> str:
    s = re.sub(r"\[[^\]]*\]", " ", s)  # strip stage brackets like [The moon]
    s = re.sub(r"\s+", " ", s).strip()
    return s


def decode_parquet_audio(audio_dict: dict) -> tuple[np.ndarray, int] | None:
    raw = audio_dict.get("bytes")
    if raw is None:
        return None
    try:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return wav, int(sr)
    except Exception:
        return None


def get_shard_plan() -> list[tuple[str, str, str]]:
    """Deterministic list of (source_tag, repo_id, parquet_rfilename) across Expresso (12) + LibriTTS-R clean-100 (10)."""
    api = HfApi()
    plan: list[tuple[str, str, str]] = []

    exp_info = api.dataset_info(EXPRESSO_REPO)
    exp_parqs = sorted([f.rfilename for f in exp_info.siblings if f.rfilename.startswith("read/train-") and f.rfilename.endswith(".parquet")])
    for p in exp_parqs:
        plan.append(("expresso", EXPRESSO_REPO, p))

    lt_info = api.dataset_info(LIBRITTS_REPO)
    lt_parqs = sorted([f.rfilename for f in lt_info.siblings if f.rfilename.startswith("clean/train.clean.100-") and f.rfilename.endswith(".parquet")])
    # Pick 10 evenly strided shards out of 18 (~17k-18k clips, ~26h clean studio speech!)
    stride_idx = np.linspace(0, len(lt_parqs) - 1, min(10, len(lt_parqs))).round().astype(int).tolist()
    for i in sorted(set(stride_idx)):
        plan.append(("libritts", LIBRITTS_REPO, lt_parqs[i]))

    return plan


@torch.inference_mode()
def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase3a"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_file = out_dir / "shard_plan.json"
    if rank == 0:
        plan = get_shard_plan()
        plan_file.write_text(json.dumps(plan, indent=2))
    else:
        for _ in range(60):
            if plan_file.exists():
                break
            time.sleep(0.5)
    plan = json.loads(plan_file.read_text())
    my_shards = plan[rank::world_size]
    print(f"[rank {rank}/{world_size}] Processing {len(my_shards)} parquet shards (Expresso + LibriTTS-R)...", flush=True)

    device = torch.device("cuda")
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()
    vv = VibeVoiceAcousticTokenizerModel.from_pretrained(VV_ID).to(device).eval()

    results: dict[str, dict] = {}
    meta_rows: list[dict] = []
    n_fail = 0
    tmp_dl = out_dir / f"_dl_rank{rank}"
    tmp_dl.mkdir(parents=True, exist_ok=True)

    for s_idx, (src_tag, repo_id, rfile) in enumerate(my_shards):
        lp = hf_hub_download(repo_id, rfile, repo_type="dataset", local_dir=str(tmp_dl))
        pf = pq.ParquetFile(lp)
        n_ok_shard = 0
        for rg in range(pf.num_row_groups):
            rows = pf.read_row_group(rg).to_pylist()
            for r in rows:
                text = clean_text(r.get("text") if src_tag == "expresso" else (r.get("text_normalized") or ""))
                if not text or len(text) < 8 or len(text) > 260:
                    continue
                dec = decode_parquet_audio(r["audio"])
                if dec is None:
                    n_fail += 1
                    continue
                wav_raw, sr = dec
                dur_raw = len(wav_raw) / float(sr)
                if not (1.2 <= dur_raw <= 11.0):
                    continue

                wav16 = librosa.resample(wav_raw, orig_sr=sr, target_sr=CTC_SR) if sr != CTC_SR else wav_raw
                wav24 = librosa.resample(wav_raw, orig_sr=sr, target_sr=VV_SR) if sr != VV_SR else wav_raw

                inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
                logits = ctc_model(inp).logits[0]
                log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
                w_spans_50 = word_spans_from_ctc(log_probs, text, ctc_vocab)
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
                if len(wav24_trim) < VV_HOP * 4 or len(wav24_trim) > VV_HOP * 85:
                    continue

                z_vv = extract_vv_latents(vv, wav24_trim, device)  # (T, 64) fp16
                T = int(z_vv.shape[0])
                mapped = map_tokens_to_vv_durations(text, ink_tok, w_spans_sec, trim_s, T)
                if mapped is None:
                    n_fail += 1
                    continue
                tok_ids, durs = mapped

                raw_id = str(r.get("id", f"{s_idx}_{n_ok_shard}"))
                cid = f"{src_tag}_{raw_id}"
                spk = f"{src_tag}_{r.get('speaker_id', '0')}"
                style = str(r.get("style", "default")).lower().strip() if src_tag == "expresso" else "default"

                results[cid] = {
                    "source": src_tag,
                    "speaker": spk,
                    "style": style,
                    "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
                    "durations": torch.tensor(durs, dtype=torch.int16),
                    "z_vv": z_vv,
                }
                meta_rows.append({"id": cid, "text": text, "source": src_tag, "speaker": spk, "style": style, "n_frames": T})
                n_ok_shard += 1

        # Remove temp parquet immediately to keep disk usage minimal!
        try:
            Path(lp).unlink(missing_ok=True)
        except Exception:
            pass
        print(
            f"  [rank {rank}] shard {s_idx+1}/{len(my_shards)} ({src_tag}:{Path(rfile).name}) "
            f"+{n_ok_shard} clips (total={len(results)} fail={n_fail}, {time.time()-t0:.1f}s)",
            flush=True,
        )

    dst = out_dir / f"vv_new_rank{rank}.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"data": results, "meta": meta_rows}, str(tmp))
    os.replace(tmp, dst)
    print(f"[rank {rank}] Saved {len(results)} new clips to {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def merge_all(root: Path, world_size: int) -> None:
    p2b = root / "data" / "phase2b"
    p2c = root / "data" / "phase2c"
    p3a = root / "data" / "phase3a"

    merged: dict[str, dict] = {}
    manifest: list[dict] = []

    # 1. Load existing 12,828 LJSpeech clips from Phase 2c (preserving EXACT v1/v2 val split!)
    lj_manifest = {r["id"]: r for r in json.loads((p2b / "manifest_v2.json").read_text())}
    lj_pkg = torch.load(str(p2c / "vibevoice_dataset.pt"), map_location="cpu", weights_only=False)
    for cid, item in lj_pkg["data"].items():
        sp = item["split"]
        merged[cid] = {
            "split": sp,
            "source": "ljspeech",
            "speaker": "ljspeech",
            "style": "default",
            "token_ids": item["token_ids"],
            "durations": item["durations"],
            "z_vv": item["z_vv"],
        }
        manifest.append(
            {
                "id": cid,
                "text": lj_manifest[cid]["text"],
                "split": sp,
                "source": "ljspeech",
                "speaker": "ljspeech",
                "style": "default",
                "n_frames": int(item["z_vv"].shape[0]),
            }
        )

    # 2. Merge new Expresso + LibriTTS-R shards
    new_meta: list[dict] = []
    for r in range(world_size):
        p = p3a / f"vv_new_rank{r}.pt"
        pkg = torch.load(str(p), map_location="cpu", weights_only=False)
        merged.update(pkg["data"])
        new_meta.extend(pkg["meta"])
        p.unlink(missing_ok=True)

    # Hold out 200 stratified Expresso clips for expressive val (val_expresso)!
    exp_rows = [m for m in new_meta if m["source"] == "expresso"]
    rng = random.Random(42)
    rng.shuffle(exp_rows)
    val_exp_ids = {m["id"] for m in exp_rows[:200]}

    for m in new_meta:
        sp = "val_expresso" if m["id"] in val_exp_ids else "train"
        merged[m["id"]]["split"] = sp
        m["split"] = sp
        manifest.append(m)

    # 3. Append the exact 30 HELD_OUT_REPLIES + 8 EMOTION_EVAL_PROMPTS
    for r in lj_manifest.values():
        if r["split"] == "eval":
            manifest.append({"id": r["id"], "text": r["text"], "split": "eval", "source": "eval", "speaker": "ljspeech", "style": "default", "n_frames": 0})
    for e in EMOTION_EVAL_PROMPTS:
        manifest.append({"id": e["id"], "text": e["text"], "split": "eval_emo", "source": "eval_emo", "speaker": "expresso_ex04", "style": e["style"], "n_frames": 0})

    # 4. Compute train-split channel-wise mean/std + per-speaker reference stats (128-d [mean, std])!
    s1 = torch.zeros(64, dtype=torch.float64)
    s2 = torch.zeros(64, dtype=torch.float64)
    n_frames = 0
    spk_clips: dict[str, list[torch.Tensor]] = {}
    for cid, item in merged.items():
        if item["split"] == "train":
            z = item["z_vv"].to(torch.float64)
            s1 += z.sum(dim=0)
            s2 += (z * z).sum(dim=0)
            n_frames += z.shape[0]
            spk_clips.setdefault(item["speaker"], []).append(item["z_vv"])
    mu = (s1 / n_frames).to(torch.float32)
    std = (s2 / n_frames - (s1 / n_frames) ** 2).clamp_min(1e-6).sqrt().to(torch.float32)

    # Precompute clean speaker prototypes (in normalized VibeVoice space) for inference voice selection
    spk_protos: dict[str, torch.Tensor] = {}
    for spk, zlist in spk_clips.items():
        cat = torch.cat([z.float() for z in zlist[:40]], dim=0)
        zn = (cat - mu) / std
        spk_protos[spk] = torch.cat([zn.mean(dim=0), zn.std(dim=0)], dim=0)  # (128,)

    (p3a / "manifest_3a.json").write_text(json.dumps(manifest, indent=2))
    dst = p3a / "vibevoice_3a_dataset.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"mu_vv": mu, "std_vv": std, "n_train_frames": n_frames, "spk_protos": spk_protos, "data": merged}, str(tmp))
    os.replace(tmp, dst)

    # Print clean summary by source & style
    from collections import Counter

    src_c = Counter(m["source"] for m in manifest if m["split"] == "train")
    sty_c = Counter(m["style"] for m in manifest if m["source"] == "expresso")
    tot_h = n_frames / 7.5 / 3600.0
    print(
        f"Merged Phase 3a dataset: {sum(m['split']=='train' for m in manifest)} train ({tot_h:.1f}h, {n_frames} 7.5Hz frames), "
        f"{sum(m['split']=='val' for m in manifest)} val_lj, {sum(m['split']=='val_expresso' for m in manifest)} val_expresso, "
        f"{len(spk_protos)} speakers -> {dst} ({dst.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )
    print(f"  Train by source: {dict(src_c)}", flush=True)
    print(f"  Expresso styles: {dict(sty_c)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.merge:
        merge_all(root, args.world_size)
    else:
        run_worker(root, args.rank, args.world_size)


if __name__ == "__main__":
    main()
