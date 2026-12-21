"""One-command downloader for open-source Inkling-Duplex sensory checkpoints from Hugging Face.

Usage:
    python download_weights.py
    python download_weights.py --repo giannisan/inkling-duplex
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

CHECKPOINTS = [
    ("ears/best_ears_3c.pt", "data/phase3c/ckpts/best_ears_3c.pt"),
    ("ears/best_ears_3c_plus.pt", "data/phase3c_plus/ckpts/best_ears_3c_plus.pt"),
    ("rosetta/best_caramel_rosetta_v4.pt", "data/caramel2/rosetta_ckpts/best_caramel_rosetta_v4.pt"),
    ("rosetta/best_fish_rosetta_v2.pt", "data/fish15/rosetta_ckpts/best_fish_rosetta_v2.pt"),
    ("talker/best_p4b_jenny.pt", "data/phase4b/ckpts/best_p4b_jenny.pt"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Inkling-Duplex open-source sensory checkpoints.")
    ap.add_argument("--repo", default="giannisan/inkling-duplex", help="Hugging Face model repository ID")
    ap.add_argument("--skip-jenny", action="store_true", help="Skip the 674 MB native Jenny Log-Mel talker")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    for hf_path, local_rel in CHECKPOINTS:
        if args.skip_jenny and "jenny" in hf_path:
            continue
        dst = root / local_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {args.repo}/{hf_path} -> {local_rel} ...", flush=True)
        cached = hf_hub_download(repo_id=args.repo, filename=hf_path)
        shutil.copy2(cached, dst)
    print("\nAll Inkling-Duplex checkpoints ready!")


if __name__ == "__main__":
    main()
