"""Track 2b: Extract frozen NVFP4 Inkling 2 Mini coda states (L18 + L23) for all 6,000 LJSpeech clips + 30 eval replies.

Runs on GPU 0+1 (TP=2) via vLLM nightly using our dormant INKLING_CODA_QUEUE_FILE + INKLING_CODA_EXTRACT_DIR hooks.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

INK_MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")

PREFIX = (
    "<|message_system|><|content_text|>You are a helpful voice assistant.<|end_message|>"
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>Speak the following response clearly.<|end_message|>"
    "<|message_model|><|content_text|>"
)
SUFFIX = "<|content_model_end_sampling|>"


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "phase2b"
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}; run phase2b_prep_ljspeech first!"
    rows = json.loads(manifest_path.read_text())

    # Restrict train/val extraction to clips that passed CTC alignment
    mimi_path = out_dir / "mimi_dataset.pt"
    if mimi_path.exists():
        mimi_ids = set(torch.load(str(mimi_path), map_location="cpu", weights_only=False)["data"].keys())
        rows = [r for r in rows if r["split"] == "eval" or r["id"] in mimi_ids]

    tok = AutoTokenizer.from_pretrained(INK_MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

    jobs = []
    for r in rows:
        body_ids = tok.encode(r["text"], add_special_tokens=False)
        full_ids = pre_ids + body_ids + suf_ids
        jobs.append((r["id"], full_ids, len(pre_ids), len(pre_ids) + len(body_ids)))

    print(f"Extracting Inkling L18+L23 coda states for {len(jobs)} clips...", flush=True)

    tmp_dir = Path("/tmp/inkling_p2b_coda_dump")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_file = Path("/tmp/inkling_p2b_coda_queue.json")
    os.environ["INKLING_CODA_EXTRACT_DIR"] = str(tmp_dir)
    os.environ["INKLING_CODA_QUEUE_FILE"] = str(q_file)

    llm = LLM(
        model=INK_MODEL,
        tensor_parallel_size=2,
        max_model_len=1024,
        gpu_memory_utilization=0.94,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_batched_tokens=1024,
        kv_cache_memory_bytes=2_000_000_000,
        max_num_seqs=1,
        trust_remote_code=True,
    )
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)

    coda_data: dict[str, dict] = {}
    chunk_size = 500
    for c0 in range(0, len(jobs), chunk_size):
        chunk = jobs[c0 : c0 + chunk_size]
        for f in tmp_dir.glob("*.pt"):
            f.unlink()
        q_file.write_text(
            json.dumps([{"key": k, "start": s, "end": e, "prompt_len": len(ids)} for k, ids, s, e in chunk])
        )
        llm.generate([{"prompt_token_ids": ids} for _, ids, _, _ in chunk], sp1, use_tqdm=False)
        for k, _, _, _ in chunk:
            p = tmp_dir / f"{k}.pt"
            assert p.exists(), f"Missing coda extract for {k}"
            coda_data[k] = torch.load(str(p), map_location="cpu", weights_only=False)
        print(f"  Inkling coda extracted {len(coda_data)}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    q_file.unlink(missing_ok=True)

    dst = out_dir / "inkling_coda.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(coda_data, str(tmp))
    os.replace(tmp, dst)
    print(f"Saved {len(coda_data)} Inkling coda entries to {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
