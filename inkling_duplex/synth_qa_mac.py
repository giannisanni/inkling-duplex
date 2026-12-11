"""Synthesize held-out Spoken QA and Temporal Order WAVs on macOS using `say` + `afconvert`."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .qa_bank import SPOKEN_QA_ITEMS, TEMPORAL_ORDER_PAIRS

PREFERRED_VOICES = [
    "Daniel",
    "Karen",
    "Samantha",
    "Moira",
    "Tessa",
    "Aman",
    "Fred",
    "Eddy (English (US))",
    "Flo (English (US))",
]


def available_voices() -> list[str]:
    out = subprocess.check_output(["say", "-v", "?"], text=True)
    installed = set()
    for line in out.splitlines():
        if not line.strip():
            continue
        # Format: "<Name>   <locale>   # ..."
        parts = line.split("#")[0].rstrip()
        tokens = parts.split()
        if len(tokens) >= 2:
            name = " ".join(tokens[:-1])
            installed.add(name)
    chosen = []
    for v in PREFERRED_VOICES:
        if v in installed:
            chosen.append(v)
        else:
            # Match prefix like "Daniel (English (UK))"
            for inst in sorted(installed):
                if inst.startswith(v + " ("):
                    chosen.append(inst)
                    break
    if not chosen:
        raise RuntimeError("No preferred English voices found via `say -v '?'`")
    return chosen


def synth_wav(text: str, voice: str, out_wav: Path) -> None:
    import wave

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_aiff = out_wav.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-o", str(tmp_aiff), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(tmp_aiff), str(out_wav)],
        check=True,
    )
    tmp_aiff.unlink(missing_ok=True)
    with wave.open(str(out_wav)) as wf:
        n = wf.getnframes()
    if n < 4000:
        raise RuntimeError(f"Synthesized WAV too short ({n} frames) for voice={voice!r} text={text!r}")


def _wav_valid(p: Path) -> bool:
    import wave

    if not p.exists():
        return False
    try:
        with wave.open(str(p)) as wf:
            return wf.getnframes() >= 4000
    except Exception:
        return False


def main() -> None:
    out_root = Path(__file__).resolve().parent.parent / "data" / "phase0_mac"
    qa_dir = out_root / "qa_wavs"
    ord_dir = out_root / "order_wavs"
    voices = available_voices()
    print(f"Using {len(voices)} voices: {voices}")

    qa_manifest = []
    for idx, (qid, question, answers) in enumerate(SPOKEN_QA_ITEMS):
        voice = voices[idx % len(voices)]
        wav_path = qa_dir / f"{qid}.wav"
        if not _wav_valid(wav_path):
            synth_wav(question, voice, wav_path)
        qa_manifest.append(
            {
                "id": qid,
                "text": question,
                "answers": answers,
                "voice": voice,
                "wav": f"qa_wavs/{qid}.wav",
            }
        )

    order_manifest = []
    for idx, (pid, text_a, label_a, text_b, label_b) in enumerate(TEMPORAL_ORDER_PAIRS):
        voice_a = voices[idx % len(voices)]
        voice_b = voices[(idx + 1) % len(voices)]
        wav_a = ord_dir / f"{pid}_a.wav"
        wav_b = ord_dir / f"{pid}_b.wav"
        if not _wav_valid(wav_a):
            synth_wav(text_a, voice_a, wav_a)
        if not _wav_valid(wav_b):
            synth_wav(text_b, voice_b, wav_b)
        order_manifest.append(
            {
                "id": pid,
                "text_a": text_a,
                "label_a": label_a,
                "wav_a": f"order_wavs/{pid}_a.wav",
                "voice_a": voice_a,
                "text_b": text_b,
                "label_b": label_b,
                "wav_b": f"order_wavs/{pid}_b.wav",
                "voice_b": voice_b,
            }
        )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "qa_manifest.json").write_text(json.dumps(qa_manifest, indent=2))
    (out_root / "order_manifest.json").write_text(json.dumps(order_manifest, indent=2))
    print(f"Wrote {len(qa_manifest)} QA items and {len(order_manifest)} temporal order pairs to {out_root}")


if __name__ == "__main__":
    main()
