"""Phase 4b Step 2: Frozen NVFP4 Inkling 2 Mini Coda Extraction (L18 + L23) for new Phase 4b shards on GPU 0+1."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from inkling_duplex.phase2b_extract_inkling_coda import INK_MODEL, SUFFIX
from inkling_duplex.phase3a_extract_coda import build_tone_prefix


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    p4b = root / "data" / "phase4b"
    coda_dir = p4b / "coda_shards"
    coda_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p4b / "manifest_4b_new.json").read_text())
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in manifest:
        grp = r.get("mel_shard")
        if grp:
            by_group[grp].append(r)

    todo_groups = []
    for grp, rows in sorted(by_group.items()):
        out_name = f"coda_{grp}"
        if not (coda_dir / out_name).exists():
            todo_groups.append((grp, out_name, rows))

    print(f"Phase 4b Coda Extraction: {len(by_group)} total shards, {len(todo_groups)} pending.", flush=True)
    if not todo_groups:
        print("All Phase 4b coda shards already exist!", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(INK_MODEL)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)
    pre_default = tok.encode(build_tone_prefix("default"), add_special_tokens=False)

    tmp_dir = Path("/tmp/inkling_p4b_coda_dump")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_file = Path("/tmp/inkling_p4b_coda_queue.json")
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
    done_clips = 0
    for grp, out_name, rows in todo_groups:
        ms = torch.load(str(p4b / "mel_shards" / grp), map_location="cpu", weights_only=False)
        tok_map = {cid: d["token_ids"].tolist() for cid, d in ms.items()}
        del ms

        jobs: list[tuple[str, list[int], int, int]] = []
        for r in rows:
            cid = r["id"]
            body_ids = tok_map.get(cid) or tok.encode(r["text"], add_special_tokens=False)
            full_ids = pre_default + body_ids + suf_ids
            jobs.append((cid, full_ids, len(pre_default), len(pre_default) + len(body_ids)))

        coda_dict: dict[str, dict] = {}
        for cs in range(0, len(jobs), chunk_size):
            chunk = jobs[cs : cs + chunk_size]
            for f in tmp_dir.glob("*.pt"):
                f.unlink()
            q_payload = [{"key": k, "start": s, "end": e, "prompt_len": len(ids)} for k, ids, s, e in chunk]
            q_file.write_text(json.dumps(q_payload))
            llm.generate([{"prompt_token_ids": ids} for _, ids, _, _ in chunk], sp1, use_tqdm=False)

            missing = []
            for key, _, _, _ in chunk:
                p = tmp_dir / f"{key}.pt"
                if not p.exists():
                    missing.append(key)
                else:
                    coda_dict[key] = torch.load(str(p), map_location="cpu", weights_only=False)
            if missing:
                raise RuntimeError(f"Shard {grp} chunk {cs} missing {len(missing)} keys, e.g. {missing[:5]}")
            done_clips += len(chunk)

        dst = coda_dir / out_name
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(coda_dict, str(tmp))
        os.replace(tmp, dst)
        print(
            f"  Saved {out_name}: {len(coda_dict)} clips ({dst.stat().st_size/1e6:.1f} MB) | "
            f"cum={done_clips} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del coda_dict

    shutil.rmtree(tmp_dir, ignore_errors=True)
    q_file.unlink(missing_ok=True)
    print(f"DONE Phase 4b coda extraction ({done_clips} clips) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
