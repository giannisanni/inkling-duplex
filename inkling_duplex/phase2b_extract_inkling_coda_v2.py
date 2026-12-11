"""Track 2b v2: Incrementally extract frozen NVFP4 Inkling 2 Mini coda states (L18 + L23) for remaining LJSpeech clips.

Reuses all 6,030 clips already extracted in `data/phase2b/inkling_coda.pt` and saves merged `data/phase2b/inkling_coda_v2.pt`.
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

from inkling_duplex.phase2b_extract_inkling_coda import INK_MODEL, PREFIX, SUFFIX


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "phase2b"
    rows = json.loads((out_dir / "manifest_v2.json").read_text())

    # Load existing v1 coda entries to avoid redundant extraction!
    v1_path = out_dir / "inkling_coda.pt"
    coda_data: dict[str, dict] = torch.load(str(v1_path), map_location="cpu", weights_only=False) if v1_path.exists() else {}

    mimi_path = out_dir / "mimi_dataset_v2.pt"
    if mimi_path.exists():
        mimi_ids = set(torch.load(str(mimi_path), map_location="cpu", weights_only=False)["data"].keys())
        rows = [r for r in rows if r["split"] == "eval" or r["id"] in mimi_ids]

    todo = [r for r in rows if r["id"] not in coda_data]
    print(f"Reusing {len(coda_data)} existing Inkling coda entries; extracting {len(todo)} new clips...", flush=True)

    if todo:
        tok = AutoTokenizer.from_pretrained(INK_MODEL)
        pre_ids = tok.encode(PREFIX, add_special_tokens=False)
        suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

        jobs = []
        for r in todo:
            body_ids = tok.encode(r["text"], add_special_tokens=False)
            full_ids = pre_ids + body_ids + suf_ids
            jobs.append((r["id"], full_ids, len(pre_ids), len(pre_ids) + len(body_ids)))

        tmp_dir = Path("/tmp/inkling_p2b_v2_coda_dump")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        q_file = Path("/tmp/inkling_p2b_v2_coda_queue.json")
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

        chunk_size = 500
        done_new = 0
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
            done_new += len(chunk)
            print(f"  New coda extracted {done_new}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

        shutil.rmtree(tmp_dir, ignore_errors=True)
        q_file.unlink(missing_ok=True)

    dst = out_dir / "inkling_coda_v2.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(coda_data, str(tmp))
    os.replace(tmp, dst)
    print(f"Saved {len(coda_data)} total Inkling coda entries to {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
