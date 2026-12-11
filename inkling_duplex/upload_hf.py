"""Upload Inkling-Duplex modular sensory checkpoints and model card to Hugging Face.

Usage on substrate:
  ~/audioin-venv/bin/python -m inkling_duplex.upload_hf --repo giannisan/inkling-duplex --private
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parent.parent

CHECKPOINTS = [
    ("data/phase3b/ckpts/best_ears_3b.pt", "checkpoints/best_ears_3b.pt"),
    ("data/phase4b/ckpts/best_p4b_jenny.pt", "checkpoints/best_p4b_jenny.pt"),
    ("data/phase4b/ckpts/best_p4b_ex04.pt", "checkpoints/best_p4b_ex04.pt"),
    ("data/phase4b/ckpts/best_p4b_stage1.pt", "checkpoints/best_p4b_stage1.pt"),
    ("data/phase3a/ckpts/best_ar_vibevoice_talker.pt", "checkpoints/best_ar_vibevoice_talker.pt"),
]

MODEL_CARD = """---
language:
- en
tags:
- speech-to-speech
- full-duplex
- flow-matching
- vocos
- frozen-llm
- latent-bus
pipeline_tag: audio-to-audio
---

# Inkling-Duplex: Modular Latent-Bus Ears & Voice Checkpoints

Modular streaming speech input (`L0+L5`) and output (`L0+L18+L23`) ports trained for a **100% frozen NVFP4-quantized `Inkling-2-Mini-Unbound-v3.1`** backbone with zero backbone weight updates and zero text passed across either sensory boundary.

- **Paper (PDF):** https://giannisan.com/papers/inkling-duplex.pdf

## Included Checkpoints

| File | Role | Architecture | Key Metric (100% Frozen NVFP4 Inkling) |
|---|---|---|---|
| `checkpoints/best_ears_3b.pt` | Streaming Input Ears (`L0+L5`) | `LocalCausalL5Transducer125Hz` (44.9M, 6.25 Hz) | **70.0%** unseen spoken QA (`1.7%` shuf), **100%** pitch, **94%** reverb |
| `checkpoints/best_p4b_jenny.pt` | Output Voice #1 (Studio Female) | `CausalARMelPatchTalkerV2` (157.7M, 64 ms Mel + Vocos-24k) | **9.4%** OOD WER (`19/30` exact verbatim), `54.5 ms` patch TTFA |
| `checkpoints/best_p4b_ex04.pt` | Output Voice #2 (Expressive Female) | `CausalARMelPatchTalkerV2` (157.7M, 64 ms Mel + Vocos-24k) | **10.1%** OOD WER (`17/30` exact verbatim), `54.6 ms` patch TTFA |
| `checkpoints/best_p4b_stage1.pt` | Multi-Speaker 174h Stage 1 Base | `CausalARMelPatchTalkerV2` (157.7M, 1,942 speakers) | `val_fm = 0.1639`, zero-shot promptable (`DailyTalk`, `Expresso`, `Emilia`) |
| `checkpoints/best_ar_vibevoice_talker.pt` | Output Voice Ablation (sigma-VAE) | `CausalARVibeVoiceTalker` (66M, 7.5 Hz VibeVoice) | **16.1%** OOD WER, **7.6%** held-out Expresso val |

## Notes
- The frozen NVFP4 `Inkling-2-Mini-Unbound-v3.1` backbone is not bundled here because zero backbone weights were modified.
- All checkpoints were trained and verified on 3x 16 GB consumer GPUs (`2x RTX 5060 Ti + 1x RTX 4060 Ti`).
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="giannisan/inkling-duplex")
    ap.add_argument("--public", action="store_true", help="Make HF repo public (default: private)")
    args = ap.parse_args()

    tok = get_token()
    if not tok:
        raise SystemExit("No Hugging Face token found. Run `~/audioin-venv/bin/hf auth login` first.")

    api = HfApi(token=tok)
    api.create_repo(repo_id=args.repo, repo_type="model", private=not args.public, exist_ok=True)
    print(f"Repo ready: https://huggingface.co/{args.repo} (private={not args.public})", flush=True)

    card_path = ROOT / "data" / "HF_README.md"
    card_path.write_text(MODEL_CARD, encoding="utf-8")
    api.upload_file(path_or_fileobj=str(card_path), path_in_repo="README.md", repo_id=args.repo, repo_type="model")
    print("Uploaded README.md", flush=True)

    for rel_src, repo_dst in CHECKPOINTS:
        src = ROOT / rel_src
        if not src.exists():
            print(f"SKIP missing: {src}", flush=True)
            continue
        size_mb = src.stat().st_size / (1024 * 1024)
        print(f"Uploading {repo_dst} ({size_mb:.1f} MB)...", flush=True)
        api.upload_file(path_or_fileobj=str(src), path_in_repo=repo_dst, repo_id=args.repo, repo_type="model")
        print(f"Done: {repo_dst}", flush=True)

    for rep in sorted((ROOT / "data").glob("*.json")):
        api.upload_file(path_or_fileobj=str(rep), path_in_repo=f"reports/{rep.name}", repo_id=args.repo, repo_type="model")
    print("All checkpoints and reports uploaded!", flush=True)


if __name__ == "__main__":
    main()
