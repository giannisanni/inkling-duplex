"""Head-to-head zero-text benchmark: Phase 3c vs Phase 3c+ Ears on unseen proper nouns & exact times."""

from __future__ import annotations

import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel, WhisperModel

from inkling_duplex.phase1_extract_audio import SR, WAVLM_ID, WHISPER_ID
from inkling_duplex.phase3b_extract_audio import downsample_4x
from inkling_duplex.phase3b_train_ears import LocalCausalL5Transducer125Hz

CARAMEL_CUDA_DIR = Path("/home/gianni/workspace/inkling-duplex/data/caramel2_cuda")
if CARAMEL_CUDA_DIR.exists() and str(CARAMEL_CUDA_DIR) not in sys.path:
    sys.path.insert(0, str(CARAMEL_CUDA_DIR))

PROBES = [
    ("name_gianni", "My name is Gianni. Repeat my name back to me.", ["gianni"]),
    ("city_paramaribo", "What country is Paramaribo the capital of?", ["suriname"]),
    ("country_suriname", "Where is Suriname located?", ["south america", "suriname"]),
    ("proj_aircrate", "I am building a logistics app called Aircrate. What is it called?", ["aircrate"]),
    ("rig_substrate", "My three GPU server is named Substrate. What is my server named?", ["substrate"]),
    ("model_inkling", "Which model are we running on Substrate? It is called Inkling.", ["inkling"]),
    ("math_procrustes", "We used Procrustes alignment for the bridge. Repeat that method name.", ["procrustes"]),
    ("arch_jepa", "Could we plug a JEPA encoder into the bus? What encoder did I say?", ["jepa"]),
    ("engine_pulsar", "My custom inference engine is called Pulsar. What is it called?", ["pulsar"]),
    ("time_145pm", "Set an alarm for 1:45 PM. Confirm the exact time.", ["1:45", "1 45"]),
    ("time_445pm", "Move my alarm to 4:45 PM. Confirm the exact time.", ["4:45", "4 45"]),
    ("time_730am", "Wake me up at 7:30 AM tomorrow. Confirm the exact time.", ["7:30", "7 30"]),
    ("time_1115pm", "Remind me at 11:15 PM tonight. Confirm the exact time.", ["11:15", "11 15"]),
    ("num_64ms", "Each audio patch is 64 milliseconds long. How many milliseconds?", ["64"]),
    ("num_23min", "Set a timer for 23 minutes. How many minutes?", ["23"]),
    ("short_ducks", "Write a one line poem about ducks.", ["duck"]),
]


def f16_b64(t: torch.Tensor) -> tuple[str, list[int]]:
    arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
    return base64.b64encode(arr.tobytes()).decode("ascii"), list(arr.shape)


def query_brain(l0: torch.Tensor, l5: torch.Tensor) -> str:
    l0_b64, l0_shape = f16_b64(l0)
    l5_b64, l5_shape = f16_b64(l5)
    payload = json.dumps({
        "l0_b64": l0_b64, "l0_shape": l0_shape,
        "l5_b64": l5_b64, "l5_shape": l5_shape,
        "input_mode": "chat",
        "tone_style": "default",
        "max_tokens": 48,
        "temperature": 0.0,
        "history": [],
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8781/turn",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["reply_text"]


def main() -> None:
    from inkling_duplex.caramel_engine import Caramel2DualEngine

    root = Path(__file__).resolve().parent.parent
    device = torch.device("cuda")
    caramel = Caramel2DualEngine(root / "data" / "caramel2", rosetta_ckpt=None, device="cuda", graphs=True)
    w_fe = AutoFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=torch.bfloat16).encoder.to(device).eval()
    wl_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
    wl_mod = AutoModel.from_pretrained(WAVLM_ID, dtype=torch.bfloat16).to(device).eval()

    # Pre-synthesize all 16 clips once with Caramel-2 so both ears hear the exact same audio
    clips = []
    for pid, text, keywords in PROBES:
        chunks = [ch for ch in caramel.stream_text(text, voice="caramel-2-male", tone_style="normal", steps=7, out_sr=SR)]
        wav16 = np.concatenate(chunks).astype(np.float32)
        wav16 = wav16 / max(1e-4, float(np.max(np.abs(wav16)))) * 0.90
        n_frames = min(1500, max(2, int(round(len(wav16) / float(SR) * 50.0))))
        with torch.inference_mode():
            w_in = w_fe(wav16, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype=torch.bfloat16)
            w_h = w_enc(w_in).last_hidden_state[0, :n_frames].float()
            wl_in = wl_fe(wav16, sampling_rate=SR, return_tensors="pt").input_values.to(device, dtype=torch.bfloat16)
            wl_out = wl_mod(wl_in, output_hidden_states=True).hidden_states
            wl_h = torch.stack([wl_out[i][0] for i in range(11, 19)], dim=0).mean(dim=0).float()
            L = min(w_h.shape[0], wl_h.shape[0])
            w125 = downsample_4x(w_h[:L]).to(device)
            v125 = downsample_4x(wl_h[:L]).to(device)
        clips.append((pid, text, keywords, w125, v125))
    del caramel, w_enc, wl_mod
    torch.cuda.empty_cache()

    results = {}
    for label, ckpt_rel in [
        ("phase3c", "data/phase3c/ckpts/best_ears_3c.pt"),
        ("phase3c_plus", "data/phase3c_plus/ckpts/best_ears_3c_plus.pt"),
    ]:
        ck = torch.load(str(root / ckpt_rel), map_location="cpu", weights_only=False)
        ears = LocalCausalL5Transducer125Hz(
            mu_l0=ck["mu_l0"], mu_l5=ck["mu_l5"], std_l0=ck["std_l0"], std_l5=ck["std_l5"], **ck["cfg"]
        ).to(device).eval()
        ears.load_state_dict(ck["model"])
        hits = 0
        rows = []
        print(f"\n=== {label} ({len(clips)} unseen proper-noun & exact-time probes) ===", flush=True)
        for pid, text, keywords, w125, v125 in clips:
            with torch.inference_mode():
                l0, l5 = ears(w125.unsqueeze(0), v125.unsqueeze(0))[:2]
            reply = query_brain(l0[0], l5[0])
            low = reply.lower()
            ok = any(kw in low for kw in keywords)
            hits += int(ok)
            mark = "OK" if ok else " X"
            print(f"  [{mark}] {pid:16s} | {reply[:85]}", flush=True)
            rows.append({"id": pid, "prompt": text, "keywords": keywords, "reply": reply, "ok": ok})
        acc = hits / len(clips)
        results[label] = {"hits": hits, "total": len(clips), "acc": round(acc, 4), "rows": rows}
        print(f"  => {label}: {hits}/{len(clips)} ({100*acc:.1f}%)", flush=True)

    out_p = root / "data" / "phase3c_plus" / "proper_noun_eval.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
