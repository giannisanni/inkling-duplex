"""Prepare Phase 0 real-speech (LibriSpeech) and acoustic/prosody minimal-pair datasets on substrate."""

from __future__ import annotations

import io
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from scipy.signal import fftconvolve

SR = 16000


def make_room_ir(sr: int = SR, rt60: float = 0.75, seed: int = 0) -> np.ndarray:
    """Synthetic realistic indoor room impulse response (early reflections + exponential tail)."""
    rng = np.random.default_rng(seed)
    length = int(sr * rt60)
    t = np.arange(length) / sr
    decay = np.exp(-6.9078 * t / rt60)
    noise = rng.standard_normal(length) * decay
    ir = np.zeros(length, dtype=np.float32)
    ir[0] = 1.0
    # Early reflections at 15ms, 32ms, 58ms, 89ms
    for ms, gain in [(15, 0.55), (32, 0.42), (58, 0.30), (89, 0.22)]:
        idx = int(sr * ms / 1000.0)
        if idx < length:
            ir[idx] += gain
    ir += 0.35 * noise.astype(np.float32)
    ir /= np.sqrt(np.sum(ir**2) + 1e-8)
    return ir


def normalize_peak(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m < 1e-6:
        return x.astype(np.float32)
    return (x * (peak / m)).astype(np.float32)


def add_reverb(x: np.ndarray, seed: int = 0) -> np.ndarray:
    ir = make_room_ir(SR, rt60=0.80, seed=seed)
    wet = fftconvolve(x, ir, mode="full")[: len(x) + int(0.35 * SR)]
    dry_pad = np.pad(x, (0, len(wet) - len(x)))
    return normalize_peak(0.35 * dry_pad + 0.85 * wet)


def shift_pitch(x: np.ndarray, n_steps: float) -> np.ndarray:
    y = librosa.effects.pitch_shift(x.astype(np.float32), sr=SR, n_steps=n_steps)
    return normalize_peak(y)


def make_bursts(x: np.ndarray, n_bursts: int) -> np.ndarray:
    """Take a short (~0.9s) active speech burst and repeat it n_bursts times with clear 0.35s gaps."""
    # Trim leading/trailing silence and take ~0.9s
    trimmed, _ = librosa.effects.trim(x.astype(np.float32), top_db=25)
    burst = trimmed[: int(0.95 * SR)]
    if len(burst) < int(0.35 * SR):
        burst = x[: int(0.95 * SR)]
    # Soft fade edges (15ms)
    fade = min(int(0.015 * SR), len(burst) // 4)
    if fade > 0:
        burst = burst.copy()
        burst[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        burst[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    gap = np.zeros(int(0.35 * SR), dtype=np.float32)
    parts = []
    for i in range(n_bursts):
        parts.append(burst)
        if i + 1 < n_bursts:
            parts.append(gap)
    return normalize_peak(np.concatenate(parts))


def clean_text(t: str) -> str:
    t = " ".join(t.strip().split())
    if not t:
        return t
    return t[0].upper() + t[1:].lower() + ("." if t[-1] not in ".!?" else "")


def save_wav(path: Path, x: np.ndarray) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    sf.write(str(path), x, SR, subtype="PCM_16")
    return float(len(x) / SR)


def main() -> None:
    out_root = Path(__file__).resolve().parent.parent / "data" / "phase0_sub"
    out_root.mkdir(parents=True, exist_ok=True)

    print("Streaming openslr/librispeech_asr (clean, validation)...")
    ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    # Group by speaker so train/acoustic_train/acoustic_eval have DISJOINT speakers.
    by_spk: dict[int, list[dict]] = {}
    total_kept = 0
    for row in ds:
        raw_bytes = row["audio"]["bytes"]
        wav, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if orig_sr != SR:
            wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=SR)
        dur = len(wav) / SR
        if dur < 1.8 or dur > 8.5:
            continue
        spk = int(row["speaker_id"])
        txt = clean_text(row["text"])
        by_spk.setdefault(spk, []).append(
            {"utt_id": str(row["id"]), "speaker_id": spk, "text": txt, "wav": normalize_peak(wav), "dur": dur}
        )
        total_kept += 1
        if total_kept >= 850 and len(by_spk) >= 25:
            break

    speakers = sorted(by_spk.keys(), key=lambda s: len(by_spk[s]), reverse=True)
    print(f"Collected {total_kept} utterances across {len(speakers)} speakers.")

    # Partition speakers:
    # - Last 5 speakers -> acoustic_eval (25 base clips, completely unseen speakers)
    # - Previous 6 speakers -> acoustic_train (50 base clips)
    # - Remaining speakers -> speech_train (500 utterances)
    eval_spks = speakers[-5:]
    ac_train_spks = speakers[-11:-5]
    sp_train_spks = speakers[:-11]

    speech_train = []
    for spk in sp_train_spks:
        for item in by_spk[spk]:
            if len(speech_train) >= 500:
                break
            idx = len(speech_train)
            rel = f"speech_train/st_{idx:04d}.wav"
            dur = save_wav(out_root / rel, item["wav"])
            speech_train.append(
                {
                    "id": f"st_{idx:04d}",
                    "utt_id": item["utt_id"],
                    "speaker_id": spk,
                    "text": item["text"],
                    "wav": rel,
                    "dur": round(dur, 3),
                }
            )
        if len(speech_train) >= 500:
            break

    # If we didn't reach 500 from sp_train_spks, top up from remaining clips not used later
    ac_train_pool = [it for spk in ac_train_spks for it in by_spk[spk]]
    ac_eval_pool = [it for spk in eval_spks for it in by_spk[spk]]

    print(f"Split sizes: speech_train={len(speech_train)}, ac_train_pool={len(ac_train_pool)}, ac_eval_pool={len(ac_eval_pool)}")

    # Build acoustic_train: 50 base clips x 6 conditions = 300 clips
    acoustic_train = []
    for i, item in enumerate(ac_train_pool[:50]):
        base = item["wav"]
        txt = item["text"]
        variants = [
            ("dry", f"A dry studio recording with no echo: {txt}", base),
            ("reverb", f"An echoing indoor room recording with strong reverb: {txt}", add_reverb(base, seed=i)),
            ("pitch_low", f"A deep low-pitched voice speaking: {txt}", shift_pitch(base, -4.5)),
            ("pitch_high", f"A high-pitched voice speaking: {txt}", shift_pitch(base, +4.5)),
            ("burst_1", f"One single short speech burst spoken once: {txt}", make_bursts(base, 1)),
            ("burst_3", f"Three separate speech bursts repeated three times: {txt}", make_bursts(base, 3)),
        ]
        for cond, caption, wav_out in variants:
            cid = f"act_{i:03d}_{cond}"
            rel = f"acoustic_train/{cid}.wav"
            dur = save_wav(out_root / rel, wav_out)
            acoustic_train.append(
                {
                    "id": cid,
                    "base_idx": i,
                    "speaker_id": item["speaker_id"],
                    "cond": cond,
                    "caption": caption,
                    "text": txt,
                    "wav": rel,
                    "dur": round(dur, 3),
                }
            )

    # Build acoustic_eval: 25 held-out base clips x 3 minimal-pair tasks (dry/reverb, low/high, 1/3 bursts)
    acoustic_eval = []
    for i, item in enumerate(ac_eval_pool[:25]):
        base = item["wav"]
        txt = item["text"]
        variants = [
            ("reverb", "dry", base),
            ("reverb", "reverb", add_reverb(base, seed=1000 + i)),
            ("pitch", "low", shift_pitch(base, -4.5)),
            ("pitch", "high", shift_pitch(base, +4.5)),
            ("count", "one", make_bursts(base, 1)),
            ("count", "three", make_bursts(base, 3)),
        ]
        for task, label, wav_out in variants:
            cid = f"ace_{i:03d}_{task}_{label}"
            rel = f"acoustic_eval/{cid}.wav"
            dur = save_wav(out_root / rel, wav_out)
            acoustic_eval.append(
                {
                    "id": cid,
                    "pair_idx": i,
                    "speaker_id": item["speaker_id"],
                    "task": task,
                    "label": label,
                    "text": txt,
                    "wav": rel,
                    "dur": round(dur, 3),
                }
            )

    (out_root / "speech_train.json").write_text(json.dumps(speech_train, indent=2))
    (out_root / "acoustic_train.json").write_text(json.dumps(acoustic_train, indent=2))
    (out_root / "acoustic_eval.json").write_text(json.dumps(acoustic_eval, indent=2))
    print(
        f"Saved manifests to {out_root}: "
        f"speech_train={len(speech_train)}, acoustic_train={len(acoustic_train)}, acoustic_eval={len(acoustic_eval)}"
    )


if __name__ == "__main__":
    main()
