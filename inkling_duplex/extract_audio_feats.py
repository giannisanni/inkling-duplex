"""Extract frozen Whisper-large-v3-turbo and WavLM-large temporal-binned features on RTX 4060 Ti (GPU 2)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModel, WhisperModel

SR = 16000
WHISPER_ID = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
WAVLM_ID = os.environ.get("WAVLM_MODEL", "microsoft/wavlm-large")
KS = (1, 4, 8)


def bin_pool(seq: torch.Tensor, k: int) -> torch.Tensor:
    """Split (T, D) valid frames into k contiguous bins and average each bin -> (k, D)."""
    t, d = seq.shape
    if t == 0:
        return torch.zeros((k, d), dtype=seq.dtype, device=seq.device)
    if t < k:
        # Linearly index nearest frame so every bin is populated
        idx = torch.linspace(0, t - 1, steps=k, device=seq.device).round().long()
        return seq[idx]
    edges = np.linspace(0, t, k + 1, dtype=int)
    bins = []
    for i in range(k):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            b = min(t, a + 1)
        bins.append(seq[a:b].mean(dim=0))
    return torch.stack(bins, dim=0)


def collect_all_wavs(data_root: Path) -> list[tuple[str, Path]]:
    """Collect unique (item_key, abs_wav_path) across all Phase 0 manifests."""
    items: list[tuple[str, Path]] = []
    seen = set()

    def add(key: str, p: Path) -> None:
        if key not in seen:
            seen.add(key)
            items.append((key, p))

    mac_dir = data_root / "phase0_mac"
    sub_dir = data_root / "phase0_sub"

    if (mac_dir / "qa_manifest.json").exists():
        for row in json.loads((mac_dir / "qa_manifest.json").read_text()):
            add(row["id"], mac_dir / row["wav"])

    if (mac_dir / "order_manifest.json").exists():
        for row in json.loads((mac_dir / "order_manifest.json").read_text()):
            add(f"{row['id']}_a", mac_dir / row["wav_a"])
            add(f"{row['id']}_b", mac_dir / row["wav_b"])

    for name in ("speech_train.json", "acoustic_train.json", "acoustic_eval.json"):
        mp = sub_dir / name
        if mp.exists():
            for row in json.loads(mp.read_text()):
                add(row["id"], sub_dir / row["wav"])

    return items


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    out_path = data_root / "phase0_audio_feats.pt"

    items = collect_all_wavs(data_root)
    print(f"Found {len(items)} WAV files to encode.")
    if not items:
        raise RuntimeError("No WAV files found. Run synth_qa_mac.py and data_prep_substrate.py first.")

    # 1. Whisper encoder (strictly slicing valid frames before binning!)
    t0 = time.time()
    print(f"Loading Whisper encoder: {WHISPER_ID}")
    w_fe = AutoFeatureExtractor.from_pretrained(WHISPER_ID)
    w_model = WhisperModel.from_pretrained(WHISPER_ID, dtype=dtype).encoder.to(device).eval()

    whisper_feats: dict[int, dict[str, torch.Tensor]] = {k: {} for k in KS}
    batch_size = 16
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        wavs, durs = [], []
        for _, wp in batch:
            w, sr = sf.read(str(wp), dtype="float32")
            assert sr == SR, f"Expected {SR}Hz, got {sr} for {wp}"
            wavs.append(w)
            durs.append(len(w) / SR)
        inp = w_fe(wavs, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype=dtype)
        enc_out = w_model(inp).last_hidden_state  # (B, 1500, D_w)
        for j, (key, _) in enumerate(batch):
            # Whisper encoder frame rate is 50 Hz (20ms/frame); slice off 30s zero-padding!
            n_valid = max(1, min(enc_out.shape[1], int(round(durs[j] * 50.0))))
            seq = enc_out[j, :n_valid].float()
            for k in KS:
                whisper_feats[k][key] = bin_pool(seq, k).cpu().to(torch.float16)
        if (i // batch_size) % 10 == 0:
            print(f"  Whisper: {min(i + batch_size, len(items))}/{len(items)}")

    del w_model
    torch.cuda.empty_cache()
    print(f"Whisper done in {time.time() - t0:.1f}s")

    # 2. WavLM-large (purely self-supervised: save both mid-layers 10..18 mean AND top-layers 19..24 mean)
    t1 = time.time()
    print(f"Loading WavLM: {WAVLM_ID}")
    v_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
    v_model = AutoModel.from_pretrained(WAVLM_ID, dtype=dtype).to(device).eval()

    wavlm_top: dict[int, dict[str, torch.Tensor]] = {k: {} for k in KS}
    wavlm_mid: dict[int, dict[str, torch.Tensor]] = {k: {} for k in KS}

    for i, (key, wp) in enumerate(items):
        w, sr = sf.read(str(wp), dtype="float32")
        assert sr == SR
        inp = v_fe(w, sampling_rate=SR, return_tensors="pt").input_values.to(device, dtype=dtype)
        out = v_model(inp, output_hidden_states=True)
        # hidden_states: tuple of 25 tensors (embed + 24 layers), each (1, T, 1024)
        hs = out.hidden_states
        mid = torch.stack(hs[11:19], dim=0).mean(dim=0)[0].float()  # layers 11..18 (acoustic/prosody)
        top = torch.stack(hs[19:25], dim=0).mean(dim=0)[0].float()  # layers 19..24 (phonetic/semantic)
        for k in KS:
            wavlm_mid[k][key] = bin_pool(mid, k).cpu().to(torch.float16)
            wavlm_top[k][key] = bin_pool(top, k).cpu().to(torch.float16)
        if (i + 1) % 100 == 0 or (i + 1) == len(items):
            print(f"  WavLM: {i + 1}/{len(items)}")

    del v_model
    torch.cuda.empty_cache()
    print(f"WavLM done in {time.time() - t1:.1f}s")

    payload = {
        "whisper_model": WHISPER_ID,
        "wavlm_model": WAVLM_ID,
        "ks": list(KS),
        "whisper": whisper_feats,
        "wavlm_mid": wavlm_mid,
        "wavlm_top": wavlm_top,
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
