"""Track 2b v2: Prepare full ~12,700 clean studio LJSpeech-1.1 clips (1.5-10.0s, ~22.5h) + 30 held-out replies:
  - Preserves the EXACT same 200 val clip IDs from v1 for apples-to-apples comparison!
  - Extracts lossless factorized 512-d continuous Mimi latents @ 12.5 Hz:
      z_sa = concat([s_rvq.input_proj(z_pre), a_rvq.input_proj(z_pre)], dim=-1)  # [0:256]=WavLM semantic, [256:512]=acoustic
  - Extracts exact Wav2Vec2-base-960h Viterbi CTC forced Inkling token durations `d_i` (sum(d_i) == T).

Runs across all 3 GPUs via --rank / --world-size 3, then --merge.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, AutoTokenizer, MimiModel, Wav2Vec2ForCTC

from inkling_duplex.phase1_extract_audio import word_spans_from_ctc
from inkling_duplex.phase2b_prep_ljspeech import CTC_ID, CTC_SR, INK_MODEL, MIMI_HOP, MIMI_ID, MIMI_SR, map_tokens_to_mimi_durations


def build_manifest_v2(root: Path) -> list[dict]:
    lj_dir = root / "data" / "phase2" / "LJSpeech-1.1"
    meta_csv = lj_dir / "metadata.csv"
    wav_dir = lj_dir / "wavs"
    assert meta_csv.exists(), f"Missing {meta_csv}"

    # Preserve exact v1 val IDs for strict apples-to-apples comparison!
    v1_manifest = root / "data" / "phase2b" / "manifest.json"
    v1_val_ids: set[str] = set()
    v1_eval_rows: list[dict] = []
    if v1_manifest.exists():
        for r in json.loads(v1_manifest.read_text()):
            if r["split"] == "val":
                v1_val_ids.add(r["id"])
            elif r["split"] == "eval":
                v1_eval_rows.append(r)

    val_rows: list[dict] = []
    train_rows: list[dict] = []
    for line in meta_csv.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        clip_id, _raw, norm_txt = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not norm_txt or len(norm_txt) < 10:
            continue
        wp = wav_dir / f"{clip_id}.wav"
        if not wp.exists():
            continue
        info = sf.info(str(wp))
        dur = info.frames / float(info.samplerate)
        if clip_id in v1_val_ids:
            val_rows.append({"id": clip_id, "text": norm_txt, "wav": str(wp), "dur": round(dur, 3), "split": "val"})
        elif 1.5 <= dur <= 10.0:
            train_rows.append({"id": clip_id, "text": norm_txt, "wav": str(wp), "dur": round(dur, 3), "split": "train"})

    rng = random.Random(42)
    rng.shuffle(train_rows)
    # Sort val_rows to match v1 order!
    if v1_manifest.exists():
        v1_order = {r["id"]: i for i, r in enumerate(json.loads(v1_manifest.read_text())) if r["split"] == "val"}
        val_rows.sort(key=lambda r: v1_order.get(r["id"], 999999))

    rows = val_rows + train_rows + v1_eval_rows
    out_dir = root / "data" / "phase2b"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest_v2.json").write_text(json.dumps(rows, indent=2))
    tot_h = sum(r["dur"] for r in train_rows) / 3600.0
    print(
        f"Built Phase 2b v2 manifest: {len(train_rows)} train ({tot_h:.1f}h), "
        f"{len(val_rows)} val (exact v1 val set), {len(v1_eval_rows)} eval",
        flush=True,
    )
    return rows


@torch.inference_mode()
def extract_mimi_sa(mimi: MimiModel, wav24: np.ndarray, device: torch.device) -> torch.Tensor:
    """Encode 24 kHz audio -> lossless factorized continuous Mimi `(T, 512)` = `[s_lat (256), a_lat (256)]` fp16."""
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
    z_pre = mimi.downsample(emb)  # (1, 512, T_12.5)
    s_lat = mimi.quantizer.semantic_residual_vector_quantizer.input_proj(z_pre)  # (1, 256, T)
    a_lat = mimi.quantizer.acoustic_residual_vector_quantizer.input_proj(z_pre)  # (1, 256, T)
    z_sa = torch.cat([s_lat, a_lat], dim=1)  # (1, 512, T)
    return z_sa[0].transpose(0, 1).detach().cpu().to(torch.float16)  # (T, 512)


@torch.inference_mode()
def run_worker(root: Path, rank: int, world_size: int) -> None:
    t0 = time.time()
    out_dir = root / "data" / "phase2b"
    manifest_path = out_dir / "manifest_v2.json"
    rows = [r for r in json.loads(manifest_path.read_text()) if r["split"] in ("train", "val")]
    my_rows = rows[rank::world_size]
    print(f"[rank {rank}/{world_size}] Extracting Mimi [s_lat, a_lat] + CTC durations for {len(my_rows)} clips...", flush=True)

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

        inp = ctc_proc(wav16, sampling_rate=CTC_SR, return_tensors="pt").input_values.to(device)
        logits = ctc_model(inp).logits[0]
        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
        w_spans_50 = word_spans_from_ctc(log_probs, row["text"], ctc_vocab)
        if not w_spans_50:
            n_fail += 1
            continue

        sec_per_ctc = (len(wav16) / float(CTC_SR)) / float(log_probs.shape[0])
        w_spans_sec = [(w, s * sec_per_ctc, e * sec_per_ctc) for (w, s, e) in w_spans_50]

        dur_sec = len(wav24) / float(MIMI_SR)
        trim_s = max(0.0, w_spans_sec[0][1] - 0.08)
        trim_e = min(dur_sec, w_spans_sec[-1][2] + 0.12)
        s24 = int(round(trim_s * MIMI_SR))
        e24 = int(round(trim_e * MIMI_SR))
        wav24_trim = wav24[s24:e24]
        if len(wav24_trim) < MIMI_HOP * 6:
            n_fail += 1
            continue

        z_sa = extract_mimi_sa(mimi, wav24_trim, device)  # (T, 512) fp16
        T = int(z_sa.shape[0])
        mapped = map_tokens_to_mimi_durations(row["text"], ink_tok, w_spans_sec, trim_s, T)
        if mapped is None:
            n_fail += 1
            continue
        tok_ids, durs = mapped
        results[row["id"]] = {
            "split": row["split"],
            "token_ids": torch.tensor(tok_ids, dtype=torch.int32),
            "durations": torch.tensor(durs, dtype=torch.int16),
            "z_sa": z_sa,
        }

        if (idx + 1) % 800 == 0 or (idx + 1) == len(my_rows):
            print(
                f"  [rank {rank}] {idx + 1}/{len(my_rows)} ok={len(results)} fail={n_fail} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    dst = out_dir / f"mimi_v2_rank{rank}.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(results, str(tmp))
    os.replace(tmp, dst)
    print(f"[rank {rank}] Saved {len(results)} clips to {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def merge_shards(root: Path, world_size: int) -> None:
    out_dir = root / "data" / "phase2b"
    merged: dict[str, dict] = {}
    for r in range(world_size):
        p = out_dir / f"mimi_v2_rank{r}.pt"
        merged.update(torch.load(str(p), map_location="cpu", weights_only=False))

    s1 = torch.zeros(512, dtype=torch.float64)
    s2 = torch.zeros(512, dtype=torch.float64)
    n_frames = 0
    for item in merged.values():
        if item["split"] == "train":
            z = item["z_sa"].to(torch.float64)
            s1 += z.sum(dim=0)
            s2 += (z * z).sum(dim=0)
            n_frames += z.shape[0]
    mu = (s1 / n_frames).to(torch.float32)
    var = (s2 / n_frames - (s1 / n_frames) ** 2).clamp_min(1e-6)
    std = var.sqrt().to(torch.float32)

    dst = out_dir / "mimi_dataset_v2.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"mu_sa": mu, "std_sa": std, "n_train_frames": n_frames, "data": merged}, str(tmp))
    os.replace(tmp, dst)
    for r in range(world_size):
        (out_dir / f"mimi_v2_rank{r}.pt").unlink(missing_ok=True)
    print(
        f"Merged {len(merged)} clips ({n_frames} train 12.5 Hz frames) -> {dst} ({dst.stat().st_size/1e6:.1f} MB) | "
        f"s_std={std[:256].mean():.4f} a_std={std[256:].mean():.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.build_manifest:
        build_manifest_v2(root)
    elif args.merge:
        merge_shards(root, args.world_size)
    else:
        run_worker(root, args.rank, args.world_size)


if __name__ == "__main__":
    main()
